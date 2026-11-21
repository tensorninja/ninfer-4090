#pragma once

// Implements: include/ninfer/ops/loop_message_blend.h
// Match: R == 64, D % 64 == 0, 256 threads, dynamic shared memory loop_blend_smem_bytes(D).
// One CTA owns one stream and a tile of 8 tokens. The tile's normalized [a,b] pairs stay in
// shared memory as the N = 8 operand of the m16n8k16 down projection (warp w: rank rows
// 16*(w%4), K half w/4, i.e. the dest half or the message half); the BF16 h tile is then the
// N operand of the gain/forget projections, whose FP32 accumulators blend in registers. The
// blended FP32 tile reuses the pair storage for the final RMSNorm.

#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kLoopBlendRank    = 64;
inline constexpr int kLoopBlendTokens  = 8;
inline constexpr int kLoopBlendThreads = 256;
inline constexpr int kLoopBlendPairPad = 8; // bf16 elements; row stride = 4 words mod 32
inline constexpr int kLoopBlendXPad    = 4; // fp32 elements; row stride = 4 words mod 32
inline constexpr int kLoopBlendHPad    = 8;

struct LoopBlendArgs {
    const float* dest;
    std::int64_t dest_stream_stride; // elements; 0 broadcasts
    const float* message;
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

__host__ __device__ constexpr std::size_t loop_blend_union_bytes(int D) {
    const std::size_t pair = static_cast<std::size_t>(kLoopBlendTokens) *
                             (2 * D + kLoopBlendPairPad) * sizeof(__nv_bfloat16);
    const std::size_t x =
        static_cast<std::size_t>(kLoopBlendTokens) * (D + kLoopBlendXPad) * sizeof(float);
    return pair > x ? pair : x;
}

__host__ __device__ constexpr std::size_t loop_blend_smem_bytes(int D) {
    return loop_blend_union_bytes(D) +
           2 * kLoopBlendRank * kLoopBlendTokens * sizeof(float) +                      // h partials
           kLoopBlendTokens * (kLoopBlendRank + kLoopBlendHPad) * sizeof(__nv_bfloat16) + // h
           (kLoopBlendThreads / 32) * kLoopBlendTokens * sizeof(float) +                 // sum sq
           kLoopBlendTokens * sizeof(float);                                             // rstd
}

__device__ __forceinline__ unsigned loop_blend_ld32(const __nv_bfloat16* p) {
    return __ldg(reinterpret_cast<const unsigned*>(p));
}

__device__ __forceinline__ unsigned loop_blend_lds32(const __nv_bfloat16* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_kernel(const LoopBlendArgs args) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int D           = args.D;
    const int pair_stride = 2 * D + kLoopBlendPairPad;
    const int x_stride    = D + kLoopBlendXPad;
    const int h_stride    = kLoopBlendRank + kLoopBlendHPad;
    auto* pair            = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* xs              = reinterpret_cast<float*>(smem);
    auto* h_part          = reinterpret_cast<float*>(smem + loop_blend_union_bytes(D));
    auto* h_tile          = reinterpret_cast<__nv_bfloat16*>(h_part + 2 * kLoopBlendRank *
                                                                         kLoopBlendTokens);
    auto* sum_sq          = reinterpret_cast<float*>(h_tile + kLoopBlendTokens * h_stride);
    auto* rstd            = sum_sq + (kLoopBlendThreads / 32) * kLoopBlendTokens;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int s      = blockIdx.y;
    const int t0     = blockIdx.x * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);

    const std::int64_t row_elems = static_cast<std::int64_t>(args.T) * D;
    const float* dest    = args.dest + s * args.dest_stream_stride + static_cast<std::int64_t>(t0) * D;
    const float* message = args.message + s * row_elems + static_cast<std::int64_t>(t0) * D;
    const __nv_bfloat16* down   = args.down + static_cast<std::int64_t>(s) * kLoopBlendRank * 2 * D;
    const __nv_bfloat16* gain   = args.gain + static_cast<std::int64_t>(s) * D * kLoopBlendRank;
    const __nv_bfloat16* forget = args.forget + static_cast<std::int64_t>(s) * D * kLoopBlendRank;
    const __nv_bfloat16* norm_w = args.norm_weight + s * args.norm_stream_stride;
    __nv_bfloat16* out = args.out + s * row_elems + static_cast<std::int64_t>(t0) * D;

    // Phase 1: warp n normalizes token n's dest and message into BF16 pair rows.
    {
        const int n = warp;
        __nv_bfloat16* row = pair + n * pair_stride;
        if (n < tokens) {
            const float* src[2] = {dest + static_cast<std::int64_t>(n) * D,
                                   message + static_cast<std::int64_t>(n) * D};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float acc = 0.0F;
                for (int d = lane * 4; d < D; d += 128) {
                    const float4 v = __ldg(reinterpret_cast<const float4*>(src[half] + d));
                    acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
                const float scale = rsqrtf(warp_sum(acc) / static_cast<float>(D) + args.pair_eps);
                for (int d = lane * 4; d < D; d += 128) {
                    const float4 v = __ldg(reinterpret_cast<const float4*>(src[half] + d));
                    auto* dst = reinterpret_cast<__nv_bfloat162*>(row + half * D + d);
                    dst[0]    = __floats2bfloat162_rn(v.x * scale, v.y * scale);
                    dst[1]    = __floats2bfloat162_rn(v.z * scale, v.w * scale);
                }
            }
        } else {
            for (int k = lane * 2; k < 2 * D; k += 64) {
                *reinterpret_cast<__nv_bfloat162*>(row + k) = __floats2bfloat162_rn(0.0F, 0.0F);
            }
        }
    }
    __syncthreads();

    // Phase 2: h partial[k_half][r][n] = down[r, k_half*D + (0..D)] . pair[n, ...].
    {
        const int m_tile = warp & 3;
        const int k_half = warp >> 2;
        const int r      = 16 * m_tile + group;
        const __nv_bfloat16* a_lo = down + static_cast<std::int64_t>(r) * 2 * D + k_half * D;
        const __nv_bfloat16* a_hi = a_lo + static_cast<std::int64_t>(8) * 2 * D;
        const __nv_bfloat16* b    = pair + group * pair_stride + k_half * D;
        float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
#pragma unroll 4
        for (int k0 = 0; k0 < D; k0 += 16) {
            const int k = k0 + quad * 2;
            mma_bf16(c0, c1, c2, c3, loop_blend_ld32(a_lo + k), loop_blend_ld32(a_hi + k),
                     loop_blend_ld32(a_lo + k + 8), loop_blend_ld32(a_hi + k + 8),
                     loop_blend_lds32(b + k), loop_blend_lds32(b + k + 8));
        }
        float* part = h_part + k_half * kLoopBlendRank * kLoopBlendTokens;
        part[r * kLoopBlendTokens + quad * 2]           = c0;
        part[r * kLoopBlendTokens + quad * 2 + 1]       = c1;
        part[(r + 8) * kLoopBlendTokens + quad * 2]     = c2;
        part[(r + 8) * kLoopBlendTokens + quad * 2 + 1] = c3;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kLoopBlendRank * kLoopBlendTokens; i += kLoopBlendThreads) {
        const int r = i / kLoopBlendTokens;
        const int n = i % kLoopBlendTokens;
        h_tile[n * h_stride + r] =
            __float2bfloat16_rn(h_part[i] + h_part[kLoopBlendRank * kLoopBlendTokens + i]);
    }
    __syncthreads();

    // Phase 3: gain/forget rows d of this warp's m-tiles, blended in registers into xs[n][d].
    {
        unsigned bh[4][2];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* b = h_tile + group * h_stride + ks * 16 + quad * 2;
            bh[ks][0]              = loop_blend_lds32(b);
            bh[ks][1]              = loop_blend_lds32(b + 8);
        }
        float sq[2] = {0.0F, 0.0F};
        const int n0 = quad * 2;
        for (int m_tile = warp; m_tile < D / 16; m_tile += kLoopBlendThreads / 32) {
            const int d = 16 * m_tile + group;
            float g[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float f[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            const __nv_bfloat16* ga = gain + static_cast<std::int64_t>(d) * kLoopBlendRank;
            const __nv_bfloat16* fa = forget + static_cast<std::int64_t>(d) * kLoopBlendRank;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k = ks * 16 + quad * 2;
                mma_bf16(g[0], g[1], g[2], g[3], loop_blend_ld32(ga + k),
                         loop_blend_ld32(ga + 8 * kLoopBlendRank + k), loop_blend_ld32(ga + k + 8),
                         loop_blend_ld32(ga + 8 * kLoopBlendRank + k + 8), bh[ks][0], bh[ks][1]);
                mma_bf16(f[0], f[1], f[2], f[3], loop_blend_ld32(fa + k),
                         loop_blend_ld32(fa + 8 * kLoopBlendRank + k), loop_blend_ld32(fa + k + 8),
                         loop_blend_ld32(fa + 8 * kLoopBlendRank + k + 8), bh[ks][0], bh[ks][1]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n  = n0 + (e & 1);
                const int dd = d + (e >> 1) * 8;
                float x      = 0.0F;
                if (n < tokens) {
                    const std::int64_t at = static_cast<std::int64_t>(n) * D + dd;
                    const float keep = __fsub_rn(1.0F, tanhf(f[e]));
                    x = __fadd_rn(__fmul_rn(keep, __ldg(dest + at)),
                                  __fmul_rn(tanhf(g[e]), __ldg(message + at)));
                }
                xs[n * x_stride + dd] = x;
                sq[e & 1] += x * x;
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v = sq[j];
            v += __shfl_xor_sync(0xffffffffU, v, 4);
            v += __shfl_xor_sync(0xffffffffU, v, 8);
            v += __shfl_xor_sync(0xffffffffU, v, 16);
            if (group == 0) { sum_sq[warp * kLoopBlendTokens + n0 + j] = v; }
        }
    }
    __syncthreads();
    if (threadIdx.x < kLoopBlendTokens) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < kLoopBlendThreads / 32; ++w) {
            total += sum_sq[w * kLoopBlendTokens + threadIdx.x];
        }
        rstd[threadIdx.x] = rsqrtf(total / static_cast<float>(D) + args.norm_eps);
    }
    __syncthreads();

    // Phase 4: weighted RMSNorm of the blended tile.
    for (int n = 0; n < tokens; ++n) {
        const float r = rstd[n];
        for (int d = threadIdx.x * 2; d < D; d += 2 * kLoopBlendThreads) {
            const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + d));
            const float x0 = xs[n * x_stride + d] * r;
            const float x1 = xs[n * x_stride + d + 1] * r;
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(n) * D + d) =
                __floats2bfloat162_rn(x0 * w.x, x1 * w.y);
        }
    }
}

// ---- Split route (T <= kLoopBlendSplitMaxTokens): weight-parallel decode / verify ----------
//
// Three launches spread the 1.2 MB of controller weights per stream over many CTAs:
//   down: grid (tiles, S, KS) - CTA (tile, s, ks) computes the K-slice ks (384 wide, inside the
//         dest half or the message half) of h for 8 tokens and stores FP32 partials;
//   gate: grid (D/128, S, tiles) - CTA (ds, s, tile) reduces the KS partials in fixed order to
//         BF16 h, projects gain/forget rows [128ds,128ds+128), blends, stores x over `message`
//         and one sum-of-squares partial per token;
//   norm: grid (T, S) - reduces the D/128 partials in fixed order and writes the RMSNorm.
// Scratch lives in `out` itself: the BF16 row (s,t) is viewed as D/2 floats holding the h
// partials at [0, D/3) and the sum-of-squares partials at [D/3, D/3 + D/128). The norm kernel
// reads its row's partials before overwriting the row.

inline constexpr int kLoopBlendSplitMaxTokens = 64;
inline constexpr int kLoopBlendKSlice         = 384;
inline constexpr int kLoopBlendGateRows       = 128;

__device__ __forceinline__ float* loop_blend_scratch(__nv_bfloat16* out, int D, int T, int s,
                                                     int t) {
    return reinterpret_cast<float*>(out) + (static_cast<std::int64_t>(s) * T + t) * (D / 2);
}

__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_down_kernel(const LoopBlendArgs args) {
    __shared__ float rstd[kLoopBlendTokens];
    __shared__ float part[2][kLoopBlendRank][kLoopBlendTokens + 1];
    const int D      = args.D;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int s      = blockIdx.y;
    const int ks     = blockIdx.z;
    const int t0     = blockIdx.x * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);
    const int k0     = ks * kLoopBlendKSlice;      // column in [0, 2D)
    const bool msg   = k0 >= D;
    const float* src = msg ? args.message + static_cast<std::int64_t>(s) * args.T * D
                           : args.dest + s * args.dest_stream_stride;
    src += static_cast<std::int64_t>(t0) * D;
    const int kh = msg ? k0 - D : k0; // column inside the half

    if (warp < tokens) {
        const float* row = src + static_cast<std::int64_t>(warp) * D;
        float acc = 0.0F;
        for (int d = lane * 4; d < D; d += 128) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(row + d));
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) { rstd[warp] = rsqrtf(acc / static_cast<float>(D) + args.pair_eps); }
    }
    __syncthreads();

    const int m_tile = warp & 3;
    const int sub    = warp >> 2;
    const int r      = 16 * m_tile + group;
    const int kbase  = sub * (kLoopBlendKSlice / 2);
    const __nv_bfloat16* a_lo =
        args.down + (static_cast<std::int64_t>(s) * kLoopBlendRank + r) * 2 * D + k0 + kbase;
    const __nv_bfloat16* a_hi = a_lo + static_cast<std::int64_t>(8) * 2 * D;
    const bool valid          = group < tokens;
    const float* b_row        = src + static_cast<std::int64_t>(valid ? group : 0) * D + kh + kbase;
    const float scale         = valid ? rstd[group] : 0.0F;
    float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
#pragma unroll 4
    for (int kk = 0; kk < kLoopBlendKSlice / 2; kk += 16) {
        const int k = kk + quad * 2;
        unsigned b0 = 0U, b1 = 0U;
        if (valid) {
            const float2 lo = __ldg(reinterpret_cast<const float2*>(b_row + k));
            const float2 hi = __ldg(reinterpret_cast<const float2*>(b_row + k + 8));
            const __nv_bfloat162 plo = __floats2bfloat162_rn(lo.x * scale, lo.y * scale);
            const __nv_bfloat162 phi = __floats2bfloat162_rn(hi.x * scale, hi.y * scale);
            b0 = *reinterpret_cast<const unsigned*>(&plo);
            b1 = *reinterpret_cast<const unsigned*>(&phi);
        }
        mma_bf16(c0, c1, c2, c3, loop_blend_ld32(a_lo + k), loop_blend_ld32(a_hi + k),
                 loop_blend_ld32(a_lo + k + 8), loop_blend_ld32(a_hi + k + 8), b0, b1);
    }
    part[sub][r][quad * 2]         = c0;
    part[sub][r][quad * 2 + 1]     = c1;
    part[sub][r + 8][quad * 2]     = c2;
    part[sub][r + 8][quad * 2 + 1] = c3;
    __syncthreads();
    for (int i = threadIdx.x; i < kLoopBlendRank * kLoopBlendTokens; i += kLoopBlendThreads) {
        const int n  = i / kLoopBlendRank;
        const int rr = i % kLoopBlendRank;
        if (n < tokens) {
            loop_blend_scratch(args.out, D, args.T, s, t0 + n)[ks * kLoopBlendRank + rr] =
                part[0][rr][n] + part[1][rr][n];
        }
    }
}

__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_gate_kernel(const LoopBlendArgs args, float* message_out) {
    constexpr int kHStride = kLoopBlendRank + kLoopBlendHPad;
    __shared__ __align__(16) __nv_bfloat16 h_tile[kLoopBlendTokens * kHStride];
    __shared__ float sum_sq[kLoopBlendThreads / 32][kLoopBlendTokens];
    const int D      = args.D;
    const int KS     = 2 * D / kLoopBlendKSlice;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int ds     = blockIdx.x;
    const int s      = blockIdx.y;
    const int t0     = blockIdx.z * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);

    for (int i = threadIdx.x; i < kLoopBlendRank * kLoopBlendTokens; i += kLoopBlendThreads) {
        const int n = i / kLoopBlendRank;
        const int r = i % kLoopBlendRank;
        float h     = 0.0F;
        if (n < tokens) {
            const float* scratch = loop_blend_scratch(args.out, D, args.T, s, t0 + n);
            for (int k = 0; k < KS; ++k) { h += scratch[k * kLoopBlendRank + r]; }
        }
        h_tile[n * kHStride + r] = __float2bfloat16_rn(h);
    }
    __syncthreads();

    unsigned bh[4][2];
#pragma unroll
    for (int kstep = 0; kstep < 4; ++kstep) {
        const __nv_bfloat16* b = h_tile + group * kHStride + kstep * 16 + quad * 2;
        bh[kstep][0]           = loop_blend_lds32(b);
        bh[kstep][1]           = loop_blend_lds32(b + 8);
    }
    const int d = ds * kLoopBlendGateRows + 16 * warp + group;
    const __nv_bfloat16* ga =
        args.gain + (static_cast<std::int64_t>(s) * D + d) * kLoopBlendRank;
    const __nv_bfloat16* fa =
        args.forget + (static_cast<std::int64_t>(s) * D + d) * kLoopBlendRank;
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
    const float* dest = args.dest + s * args.dest_stream_stride + static_cast<std::int64_t>(t0) * D;
    float* message    = message_out + (static_cast<std::int64_t>(s) * args.T + t0) * D;
    float sq[2]       = {0.0F, 0.0F};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n  = quad * 2 + (e & 1);
        const int dd = d + (e >> 1) * 8;
        if (n < tokens) {
            const std::int64_t at = static_cast<std::int64_t>(n) * D + dd;
            const float keep      = __fsub_rn(1.0F, tanhf(f[e]));
            const float x         = __fadd_rn(__fmul_rn(keep, __ldg(dest + at)),
                                              __fmul_rn(tanhf(g[e]), message[at]));
            message[at] = x;
            sq[e & 1] += x * x;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float v = sq[j];
        v += __shfl_xor_sync(0xffffffffU, v, 4);
        v += __shfl_xor_sync(0xffffffffU, v, 8);
        v += __shfl_xor_sync(0xffffffffU, v, 16);
        if (group == 0) { sum_sq[warp][quad * 2 + j] = v; }
    }
    __syncthreads();
    if (threadIdx.x < tokens) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < kLoopBlendThreads / 32; ++w) { total += sum_sq[w][threadIdx.x]; }
        loop_blend_scratch(args.out, D, args.T, s, t0 + threadIdx.x)[D / 3 + ds] = total;
    }
}

__global__ void __launch_bounds__(kLoopBlendThreads)
    loop_message_blend_norm_kernel(const LoopBlendArgs args, const float* blended) {
    __shared__ float rstd;
    const int D = args.D;
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    __nv_bfloat16* out = args.out + (static_cast<std::int64_t>(s) * args.T + t) * D;
    if (threadIdx.x == 0) {
        const float* scratch = loop_blend_scratch(args.out, D, args.T, s, t) + D / 3;
        float total          = 0.0F;
        for (int ds = 0; ds < D / kLoopBlendGateRows; ++ds) { total += scratch[ds]; }
        rstd = rsqrtf(total / static_cast<float>(D) + args.norm_eps);
    }
    __syncthreads();
    const float r = rstd;
    const float* x = blended + (static_cast<std::int64_t>(s) * args.T + t) * D;
    const __nv_bfloat16* norm_w = args.norm_weight + s * args.norm_stream_stride;
    for (int d = threadIdx.x * 2; d < D; d += 2 * kLoopBlendThreads) {
        const float2 w  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + d));
        const float2 xv = *reinterpret_cast<const float2*>(x + d);
        *reinterpret_cast<__nv_bfloat162*>(out + d) =
            __floats2bfloat162_rn((xv.x * r) * w.x, (xv.y * r) * w.y);
    }
}

} // namespace ninfer::ops
