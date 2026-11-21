#pragma once

// Implements: include/ninfer/ops/loop_message_blend.h
// Match: R == 64, D % 384 == 0, D <= 2304.
//
// Canonical per-token arithmetic. Both routes evaluate exactly these steps, so a token's bits do
// not depend on the call width, the route, or the token's column:
//   rstd(v)  = rsqrt(fl(S/D) + eps), S = butterfly warp sum of per-lane sums over d = 4*lane +
//              128*i of (v0^2 + v1^2) + (v2^2 + v3^2), every operation explicitly rounded;
//   pair[k]  = bf16(src[k] * rstd);
//   P_ks     = one m16n8k16 accumulation chain from zero over the 24 k-steps of K-slice ks
//              (columns [384ks, 384ks+384) of [dest | message]);
//   h        = bf16(((0 + P_0) + P_1) + ... + P_{KS-1}), KS = D/192;
//   g, f     = one 4-step chain from zero each; x = (1 - tanh f) * dest + tanh g * message,
//              unfused;
//   sum x^2  = sum over 128-row slices ds (in order, from zero) of the sum over its 8 m-tiles
//              (in order, from zero) of the 8-lane butterfly of the per-lane (x_d^2 + x_{d+8}^2);
//   out      = bf16((x * rstd_x) * w).
// Fused route (T*S > 512): one CTA per stream and 8-token tile keeps the pair, the blend and every
// partial in shared memory. Split route (T*S <= 512): weight-parallel launches whose partials live
// in `out` (viewed as FP32: h partials at [0, D/3), slice sums at [D/3, D/3 + D/128) of each
// row) and whose blend overwrites `message`.

#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kLoopBlendRank           = 64;
inline constexpr int kLoopBlendTokens         = 8;
inline constexpr int kLoopBlendThreads        = 256;
inline constexpr int kLoopBlendKSlice         = 384;
inline constexpr int kLoopBlendSliceRows      = 128; // rows of one sum-of-squares slice
inline constexpr int kLoopBlendSplitMaxRows   = 512; // T*S at the measured crossover
inline constexpr int kLoopBlendPairPad        = 8; // bf16 elements; row stride = 4 words mod 32
inline constexpr int kLoopBlendXPad           = 4; // fp32 elements; row stride = 4 words mod 32
inline constexpr int kLoopBlendHStride        = kLoopBlendRank + 8;
inline constexpr int kLoopBlendMaxSlices      = 2304 / kLoopBlendSliceRows;

struct LoopBlendArgs {
    const float* dest;
    std::int64_t dest_stream_stride; // elements; 0 broadcasts
    float* message;
    const __nv_bfloat16* down;
    const __nv_bfloat16* gain;
    const __nv_bfloat16* forget;
    const __nv_bfloat16* norm_weight;
    std::int64_t norm_stream_stride; // elements; 0 broadcasts
    __nv_bfloat16* out;
    std::int32_t D;
    std::int32_t T;
    float pair_eps;
    float norm_eps;
};

// ---- canonical steps -------------------------------------------------------------------------

__device__ __forceinline__ float loop_blend_sq4(float4 v) {
    return __fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)),
                     __fadd_rn(__fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w)));
}

__device__ __forceinline__ float loop_blend_butterfly(float v, int first, int last) {
#pragma unroll
    for (int offset = first; offset <= last; offset <<= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffU, v, offset));
    }
    return v;
}

// Whole warp; every lane receives rstd of the D-row.
__device__ __forceinline__ float loop_blend_row_rstd(const float* row, int D, float eps) {
    const int lane = threadIdx.x & 31;
    float acc      = 0.0F;
    for (int d = lane * 4; d < D; d += 128) {
        acc = __fadd_rn(acc, loop_blend_sq4(__ldg(reinterpret_cast<const float4*>(row + d))));
    }
    acc = loop_blend_butterfly(acc, 1, 16);
    return rsqrtf(__fadd_rn(__fdiv_rn(acc, static_cast<float>(D)), eps));
}

__device__ __forceinline__ unsigned loop_blend_pack(float a, float b, float scale) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(__fmul_rn(a, scale), __fmul_rn(b, scale));
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ unsigned loop_blend_ld32(const __nv_bfloat16* p) {
    return __ldg(reinterpret_cast<const unsigned*>(p));
}

__device__ __forceinline__ unsigned loop_blend_lds32(const __nv_bfloat16* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

// One 24-step chain of K-slice columns for the 16 rank rows of `a_lo` (row r) / `a_hi` (r + 8).
// `b_at(k)` yields the B fragment pair for column offset k inside the slice.
template <class BAt>
__device__ __forceinline__ void loop_blend_down_chain(const __nv_bfloat16* a_lo,
                                                      const __nv_bfloat16* a_hi, BAt b_at,
                                                      float (&c)[4]) {
    const int quad = threadIdx.x & 3;
    c[0] = c[1] = c[2] = c[3] = 0.0F;
#pragma unroll 4
    for (int kk = 0; kk < kLoopBlendKSlice; kk += 16) {
        const int k = kk + quad * 2;
        unsigned b0, b1;
        b_at(k, b0, b1);
        mma_bf16(c[0], c[1], c[2], c[3], loop_blend_ld32(a_lo + k), loop_blend_ld32(a_hi + k),
                 loop_blend_ld32(a_lo + k + 8), loop_blend_ld32(a_hi + k + 8), b0, b1);
    }
}

// The h tile fragments of one warp: bh[kstep][0/1] for token `group`.
__device__ __forceinline__ void loop_blend_load_h(const __nv_bfloat16* h_tile, unsigned (&bh)[4][2]) {
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quad  = lane & 3;
#pragma unroll
    for (int kstep = 0; kstep < 4; ++kstep) {
        const __nv_bfloat16* b = h_tile + group * kLoopBlendHStride + kstep * 16 + quad * 2;
        bh[kstep][0]           = loop_blend_lds32(b);
        bh[kstep][1]           = loop_blend_lds32(b + 8);
    }
}

// Gain/forget chains and the blend of the m-tile whose first row is d0 (rows d0 + group and
// d0 + group + 8, tokens 2*quad and 2*quad + 1 of the tile). x[e]: e&1 selects the token, e>>1
// the row. Invalid tokens yield x = 0.
__device__ __forceinline__ void loop_blend_mtile(const LoopBlendArgs& a, int s, int d0,
                                                 const unsigned (&bh)[4][2], const float* dest,
                                                 const float* message, int tokens, float (&x)[4]) {
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quad  = lane & 3;
    const int d     = d0 + group;
    const std::int64_t row = (static_cast<std::int64_t>(s) * a.D + d) * kLoopBlendRank;
    const __nv_bfloat16* ga = a.gain + row;
    const __nv_bfloat16* fa = a.forget + row;
    float g[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float f[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int kstep = 0; kstep < 4; ++kstep) {
        const int k = kstep * 16 + quad * 2;
        mma_bf16(g[0], g[1], g[2], g[3], loop_blend_ld32(ga + k),
                 loop_blend_ld32(ga + 8 * kLoopBlendRank + k), loop_blend_ld32(ga + k + 8),
                 loop_blend_ld32(ga + 8 * kLoopBlendRank + k + 8), bh[kstep][0], bh[kstep][1]);
        mma_bf16(f[0], f[1], f[2], f[3], loop_blend_ld32(fa + k),
                 loop_blend_ld32(fa + 8 * kLoopBlendRank + k), loop_blend_ld32(fa + k + 8),
                 loop_blend_ld32(fa + 8 * kLoopBlendRank + k + 8), bh[kstep][0], bh[kstep][1]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = quad * 2 + (e & 1);
        x[e]        = 0.0F;
        if (n < tokens) {
            const std::int64_t at = static_cast<std::int64_t>(n) * a.D + d + (e >> 1) * 8;
            const float keep      = __fsub_rn(1.0F, tanhf(f[e]));
            x[e] = __fadd_rn(__fmul_rn(keep, __ldg(dest + at)), __fmul_rn(tanhf(g[e]), message[at]));
        }
    }
}

// Per-token m-tile sum of squares (token 2*quad + j in lanes with group == 0 after the butterfly).
__device__ __forceinline__ float loop_blend_mtile_sq(const float (&x)[4], int j) {
    const float q = __fadd_rn(__fmul_rn(x[j], x[j]), __fmul_rn(x[j + 2], x[j + 2]));
    return loop_blend_butterfly(q, 4, 16);
}

__device__ __forceinline__ __nv_bfloat162 loop_blend_norm2(float x0, float x1, float r, float2 w) {
    return __floats2bfloat162_rn(__fmul_rn(__fmul_rn(x0, r), w.x), __fmul_rn(__fmul_rn(x1, r), w.y));
}

// ---- fused route -----------------------------------------------------------------------------

__host__ __device__ constexpr std::size_t loop_blend_union_bytes(int D) {
    const std::size_t pair = static_cast<std::size_t>(kLoopBlendTokens) *
                             (2 * D + kLoopBlendPairPad) * sizeof(__nv_bfloat16);
    const std::size_t x =
        static_cast<std::size_t>(kLoopBlendTokens) * (D + kLoopBlendXPad) * sizeof(float);
    return pair > x ? pair : x;
}

inline constexpr std::size_t kLoopBlendPartBytes =
    2 * kLoopBlendRank * kLoopBlendTokens * sizeof(float);
inline constexpr std::size_t kLoopBlendHBytes =
    kLoopBlendTokens * kLoopBlendHStride * sizeof(__nv_bfloat16);
inline constexpr std::size_t kLoopBlendSqBytes =
    kLoopBlendMaxSlices * (kLoopBlendThreads / 32) * kLoopBlendTokens * sizeof(float);

__host__ __device__ constexpr std::size_t loop_blend_smem_bytes(int D) {
    return loop_blend_union_bytes(D) + kLoopBlendPartBytes + kLoopBlendHBytes + kLoopBlendSqBytes +
           2 * kLoopBlendTokens * sizeof(float);
}

__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_kernel(const LoopBlendArgs args) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int D           = args.D;
    const int pair_stride = 2 * D + kLoopBlendPairPad;
    const int x_stride    = D + kLoopBlendXPad;
    auto* pair   = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* xs     = reinterpret_cast<float*>(smem);
    auto* part   = reinterpret_cast<float*>(smem + loop_blend_union_bytes(D)); // [2][64*8]
    auto* h_tile = reinterpret_cast<__nv_bfloat16*>(part + 2 * kLoopBlendRank * kLoopBlendTokens);
    auto* sq     = reinterpret_cast<float*>(h_tile + kLoopBlendTokens * kLoopBlendHStride); // [ds][w][n]
    auto* rstd   = sq + kLoopBlendMaxSlices * (kLoopBlendThreads / 32) * kLoopBlendTokens;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int s      = blockIdx.y;
    const int t0     = blockIdx.x * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);

    const std::int64_t plane = static_cast<std::int64_t>(args.T) * D;
    const float* dest    = args.dest + s * args.dest_stream_stride + static_cast<std::int64_t>(t0) * D;
    const float* message = args.message + s * plane + static_cast<std::int64_t>(t0) * D;
    __nv_bfloat16* out   = args.out + s * plane + static_cast<std::int64_t>(t0) * D;

    // Pair rows: warp n normalizes token n's dest and message.
    {
        __nv_bfloat16* row = pair + warp * pair_stride;
        if (warp < tokens) {
            const float* src[2] = {dest + static_cast<std::int64_t>(warp) * D,
                                   message + static_cast<std::int64_t>(warp) * D};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float scale = loop_blend_row_rstd(src[half], D, args.pair_eps);
                for (int d = lane * 4; d < D; d += 128) {
                    const float4 v = __ldg(reinterpret_cast<const float4*>(src[half] + d));
                    auto* dst      = reinterpret_cast<unsigned*>(row + half * D + d);
                    dst[0]         = loop_blend_pack(v.x, v.y, scale);
                    dst[1]         = loop_blend_pack(v.z, v.w, scale);
                }
            }
        } else {
            for (int k = lane * 2; k < 2 * D; k += 64) {
                *reinterpret_cast<unsigned*>(row + k) = 0U;
            }
        }
    }
    __syncthreads();

    // h: warp (m_tile, parity) computes the chains of slices 2i + parity; the CTA adds them in
    // slice order. Thread-owned accumulators cover entries tid and tid + 256 of [r][n].
    {
        const int m_tile = warp & 3;
        const int parity = warp >> 2;
        const int r      = 16 * m_tile + group;
        const __nv_bfloat16* b_row = pair + group * pair_stride;
        float acc[2]               = {0.0F, 0.0F};
        const int slices           = 2 * D / kLoopBlendKSlice;
        for (int i = 0; i < slices; i += 2) {
            const int k0 = (i + parity) * kLoopBlendKSlice;
            const __nv_bfloat16* a_lo =
                args.down + (static_cast<std::int64_t>(s) * kLoopBlendRank + r) * 2 * D + k0;
            float c[4];
            loop_blend_down_chain(a_lo, a_lo + static_cast<std::int64_t>(8) * 2 * D,
                                  [&](int k, unsigned& b0, unsigned& b1) {
                                      b0 = loop_blend_lds32(b_row + k0 + k);
                                      b1 = loop_blend_lds32(b_row + k0 + k + 8);
                                  },
                                  c);
            float* p = part + parity * kLoopBlendRank * kLoopBlendTokens;
            p[r * kLoopBlendTokens + quad * 2]           = c[0];
            p[r * kLoopBlendTokens + quad * 2 + 1]       = c[1];
            p[(r + 8) * kLoopBlendTokens + quad * 2]     = c[2];
            p[(r + 8) * kLoopBlendTokens + quad * 2 + 1] = c[3];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e = threadIdx.x + j * kLoopBlendThreads;
                acc[j]      = __fadd_rn(__fadd_rn(acc[j], part[e]),
                                        part[kLoopBlendRank * kLoopBlendTokens + e]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = threadIdx.x + j * kLoopBlendThreads;
            h_tile[(e % kLoopBlendTokens) * kLoopBlendHStride + e / kLoopBlendTokens] =
                __float2bfloat16_rn(acc[j]);
        }
    }
    __syncthreads();

    // Gain/forget and blend: warp w owns m-tile w of every 128-row slice.
    {
        unsigned bh[4][2];
        loop_blend_load_h(h_tile, bh);
        for (int ds = 0; ds < D / kLoopBlendSliceRows; ++ds) {
            const int d0 = ds * kLoopBlendSliceRows + 16 * warp;
            float x[4];
            loop_blend_mtile(args, s, d0, bh, dest, message, tokens, x);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                xs[(quad * 2 + (e & 1)) * x_stride + d0 + group + (e >> 1) * 8] = x[e];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float v = loop_blend_mtile_sq(x, j);
                if (group == 0) {
                    sq[(ds * (kLoopBlendThreads / 32) + warp) * kLoopBlendTokens + quad * 2 + j] = v;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < kLoopBlendTokens) {
        float total = 0.0F;
        for (int ds = 0; ds < D / kLoopBlendSliceRows; ++ds) {
            float slice = 0.0F;
#pragma unroll
            for (int w = 0; w < kLoopBlendThreads / 32; ++w) {
                slice = __fadd_rn(slice, sq[(ds * (kLoopBlendThreads / 32) + w) * kLoopBlendTokens +
                                            threadIdx.x]);
            }
            total = __fadd_rn(total, slice);
        }
        rstd[threadIdx.x] = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(D)), args.norm_eps));
    }
    __syncthreads();

    const __nv_bfloat16* norm_w = args.norm_weight + s * args.norm_stream_stride;
    for (int n = 0; n < tokens; ++n) {
        const float r = rstd[n];
        for (int d = threadIdx.x * 2; d < D; d += 2 * kLoopBlendThreads) {
            const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + d));
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(n) * D + d) =
                loop_blend_norm2(xs[n * x_stride + d], xs[n * x_stride + d + 1], r, w);
        }
    }
}

// ---- split route -----------------------------------------------------------------------------

__device__ __forceinline__ float* loop_blend_scratch(__nv_bfloat16* out, int D, int T, int s,
                                                     int t) {
    return reinterpret_cast<float*>(out) + (static_cast<std::int64_t>(s) * T + t) * (D / 2);
}

inline constexpr int kLoopBlendDownThreads = 128; // one warp per m-tile

// grid (tiles, S, KS): the chain P_ks of 8 tokens, stored as FP32 partials.
__global__ void __launch_bounds__(kLoopBlendDownThreads)
    loop_message_blend_down_kernel(const LoopBlendArgs args) {
    __shared__ float rstd[kLoopBlendTokens];
    const int D      = args.D;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int s      = blockIdx.y;
    const int ks     = blockIdx.z;
    const int t0     = blockIdx.x * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);
    const int k0     = ks * kLoopBlendKSlice;
    const bool msg   = k0 >= D;
    const float* src = (msg ? args.message + static_cast<std::int64_t>(s) * args.T * D
                            : args.dest + s * args.dest_stream_stride) +
                       static_cast<std::int64_t>(t0) * D;

    for (int n = warp; n < tokens; n += kLoopBlendDownThreads / 32) {
        const float r = loop_blend_row_rstd(src + static_cast<std::int64_t>(n) * D, D,
                                            args.pair_eps);
        if (lane == 0) { rstd[n] = r; }
    }
    __syncthreads();

    const int r               = 16 * warp + group;
    const bool valid          = group < tokens;
    const float scale         = valid ? rstd[group] : 0.0F;
    const float* b_row        = src + static_cast<std::int64_t>(valid ? group : 0) * D +
                         (msg ? k0 - D : k0);
    const __nv_bfloat16* a_lo =
        args.down + (static_cast<std::int64_t>(s) * kLoopBlendRank + r) * 2 * D + k0;
    float c[4];
    loop_blend_down_chain(a_lo, a_lo + static_cast<std::int64_t>(8) * 2 * D,
                          [&](int k, unsigned& b0, unsigned& b1) {
                              b0 = b1 = 0U;
                              if (valid) {
                                  const float2 lo = __ldg(reinterpret_cast<const float2*>(b_row + k));
                                  const float2 hi = __ldg(reinterpret_cast<const float2*>(b_row + k + 8));
                                  b0 = loop_blend_pack(lo.x, lo.y, scale);
                                  b1 = loop_blend_pack(hi.x, hi.y, scale);
                              }
                          },
                          c);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = quad * 2 + (e & 1);
        if (n < tokens) {
            loop_blend_scratch(args.out, D, args.T, s, t0 + n)[ks * kLoopBlendRank + r + (e >> 1) * 8] =
                c[e];
        }
    }
}

// grid (D/128, S, tiles): h, gain/forget and blend of one 128-row slice; x over message.
__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_gate_kernel(const LoopBlendArgs args) {
    __shared__ __align__(16) __nv_bfloat16 h_tile[kLoopBlendTokens * kLoopBlendHStride];
    __shared__ float sq[kLoopBlendThreads / 32][kLoopBlendTokens];
    const int D      = args.D;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int ds     = blockIdx.x;
    const int s      = blockIdx.y;
    const int t0     = blockIdx.z * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);

    for (int e = threadIdx.x; e < kLoopBlendRank * kLoopBlendTokens; e += kLoopBlendThreads) {
        const int n = e % kLoopBlendTokens;
        const int r = e / kLoopBlendTokens;
        float h     = 0.0F;
        if (n < tokens) {
            const float* scratch = loop_blend_scratch(args.out, D, args.T, s, t0 + n);
            for (int ks = 0; ks < 2 * D / kLoopBlendKSlice; ++ks) {
                h = __fadd_rn(h, scratch[ks * kLoopBlendRank + r]);
            }
        }
        h_tile[n * kLoopBlendHStride + r] = __float2bfloat16_rn(h);
    }
    __syncthreads();

    unsigned bh[4][2];
    loop_blend_load_h(h_tile, bh);
    const int d0 = ds * kLoopBlendSliceRows + 16 * warp;
    const std::int64_t base = static_cast<std::int64_t>(t0) * D;
    const float* dest       = args.dest + s * args.dest_stream_stride + base;
    float* message          = args.message + static_cast<std::int64_t>(s) * args.T * D + base;
    float x[4];
    loop_blend_mtile(args, s, d0, bh, dest, message, tokens, x);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = quad * 2 + (e & 1);
        if (n < tokens) {
            message[static_cast<std::int64_t>(n) * D + d0 + group + (e >> 1) * 8] = x[e];
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float v = loop_blend_mtile_sq(x, j);
        if (group == 0) { sq[warp][quad * 2 + j] = v; }
    }
    __syncthreads();
    if (threadIdx.x < tokens) {
        float slice = 0.0F;
#pragma unroll
        for (int w = 0; w < kLoopBlendThreads / 32; ++w) { slice = __fadd_rn(slice, sq[w][threadIdx.x]); }
        loop_blend_scratch(args.out, D, args.T, s, t0 + threadIdx.x)[D / 3 + ds] = slice;
    }
}

// grid (T, S): the RMSNorm of one blended row (reads its slice sums before overwriting the row).
__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_norm_kernel(const LoopBlendArgs args) {
    __shared__ float rstd;
    const int D = args.D;
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    if (threadIdx.x == 0) {
        const float* scratch = loop_blend_scratch(args.out, D, args.T, s, t) + D / 3;
        float total          = 0.0F;
        for (int ds = 0; ds < D / kLoopBlendSliceRows; ++ds) { total = __fadd_rn(total, scratch[ds]); }
        rstd = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(D)), args.norm_eps));
    }
    __syncthreads();
    const float r = rstd;
    const std::int64_t row = (static_cast<std::int64_t>(s) * args.T + t) * D;
    const float* x         = args.message + row;
    __nv_bfloat16* out     = args.out + row;
    const __nv_bfloat16* norm_w = args.norm_weight + s * args.norm_stream_stride;
    for (int d = threadIdx.x * 2; d < D; d += 2 * kLoopBlendThreads) {
        const float2 w  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + d));
        const float2 xv = *reinterpret_cast<const float2*>(x + d);
        *reinterpret_cast<__nv_bfloat162*>(out + d) = loop_blend_norm2(xv.x, xv.y, r, w);
    }
}

} // namespace ninfer::ops
