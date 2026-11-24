#pragma once

// Implements: include/ninfer/ops/loop_message_blend.h
// Match: R == 64, D % 384 == 0, D <= 2304.
//
// Canonical per-token arithmetic. Both routes evaluate exactly these steps, so a token's bits do
// not depend on the call width, the route, or the token's column:
//   rstd(v)  = rsqrt(fl(S/D) + eps), S = butterfly warp sum of per-lane sums over d = 4*lane +
//              128*i (i ascending) of (v0^2 + v1^2) + (v2^2 + v3^2), every operation rounded;
//   pair[k]  = bf16(src[k] * rstd);
//   chunk    = two m16n8k16 steps over 32 columns [kc, kc+32): lane (g, q) feeds columns
//              kc+8q+{0,1,2,3} to the first step and kc+8q+{4,5,6,7} to the second, so one
//              16-byte load per row covers a lane's operands (a K permutation shared by A and B);
//   P_ks     = one chain from zero over the 12 chunks of K-slice ks (columns [384ks, 384ks+384)
//              of [dest | message]), in order;
//   h        = bf16(((0 + P_0) + P_1) + ... + P_{KS-1}), KS = D/192;
//   g, f     = one 2-chunk chain from zero each; x = (1 - tanh f) * dest + tanh g * message,
//              unfused;
//   sum x^2  = sum over 128-row slices ds (in order, from zero) of the sum over its 8 m-tiles
//              (in order, from zero) of the 8-lane butterfly of the per-lane (x_d^2 + x_{d+8}^2);
//   out      = bf16((x * rstd_x) * w).
// Fused route (T*S > 512): one CTA per stream and 8-token tile keeps the pair, the blend and every
// partial in shared memory. Split route (T*S <= 512): one weight-parallel launch whose down and
// gate CTAs hand over through per-(tile, stream) counters; partials live in `out` (viewed as
// FP32: h partials at [0, D/3), m-tile sums of squares at [D/3, D/3 + D/16) of each row) and the
// blend overwrites `message`.

#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kLoopBlendRank         = 64;
inline constexpr int kLoopBlendTokens       = 8;
inline constexpr int kLoopBlendThreads      = 256;
inline constexpr int kLoopBlendKSlice       = 384;
inline constexpr int kLoopBlendChunk        = 32;  // columns of one two-step chunk
inline constexpr int kLoopBlendSliceRows    = 128; // rows of one sum-of-squares slice
inline constexpr int kLoopBlendSplitMaxRows = 512; // T*S at the measured crossover
// Shared-memory row strides chosen so a quarter-warp's 16-byte operand reads (two token rows x
// four lanes) hit all 32 banks: 16 words mod 32 for BF16 rows, 4 words mod 32 for FP32 rows.
inline constexpr int kLoopBlendPairPad   = 32; // bf16 elements
inline constexpr int kLoopBlendXPad      = 4;  // fp32 elements
inline constexpr int kLoopBlendHStride   = kLoopBlendRank + 32;
inline constexpr int kLoopBlendRawStride = kLoopBlendKSlice + 4;
inline constexpr int kLoopBlendMaxSlices = 2304 / kLoopBlendSliceRows;

inline constexpr int kLoopBlendMaxStreams = 4;

// Per-stream base pointers, indexed by the stream coordinate of the grid.
struct LoopBlendArgs {
    const float* dest[kLoopBlendMaxStreams];         // [D,T]
    float* message[kLoopBlendMaxStreams];            // [D,T]
    const __nv_bfloat16* down[kLoopBlendMaxStreams]; // [2D,R]: row r at r*2D
    const __nv_bfloat16* gain[kLoopBlendMaxStreams]; // [R,D]: row d at d*R
    const __nv_bfloat16* forget[kLoopBlendMaxStreams];
    const __nv_bfloat16* norm_weight[kLoopBlendMaxStreams]; // [D]
    __nv_bfloat16* out[kLoopBlendMaxStreams];               // [D,T]
    std::int32_t D;
    std::int32_t T;
    float pair_eps;
    float norm_eps;
    // Split route: S streams, ceil(T/8) token tiles and two counters per (tile, stream) pair.
    std::int32_t S;
    std::int32_t tiles;
    int* sync;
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

// Whole warp; every lane receives rstd of the D-row. Every load of the lane is issued before the
// in-order accumulation. `Coherent` reads through L2 (the row may be written later in the same
// launch by another CTA).
template <bool Coherent>
__device__ __forceinline__ float loop_blend_row_rstd(const float* row, int D, float eps) {
    constexpr int kMax = 2304 / 128;
    const int lane     = threadIdx.x & 31;
    float4 v[kMax];
#pragma unroll
    for (int i = 0; i < kMax; ++i) {
        const int d   = lane * 4 + 128 * i;
        const auto* p = reinterpret_cast<const float4*>(row + d);
        v[i] = d >= D ? make_float4(0.0F, 0.0F, 0.0F, 0.0F) : Coherent ? __ldcg(p) : __ldg(p);
    }
    float acc = 0.0F;
#pragma unroll
    for (int i = 0; i < kMax; ++i) {
        if (lane * 4 + 128 * i < D) { acc = __fadd_rn(acc, loop_blend_sq4(v[i])); }
    }
    acc = loop_blend_butterfly(acc, 1, 16);
    return rsqrtf(__fadd_rn(__fdiv_rn(acc, static_cast<float>(D)), eps));
}

__device__ __forceinline__ unsigned loop_blend_pack(float a, float b, float scale) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(__fmul_rn(a, scale), __fmul_rn(b, scale));
    return *reinterpret_cast<const unsigned*>(&v);
}

// A volatile read-only 16-byte load: it stays ahead of the (volatile) mma chain in program order,
// so a prefetched fragment set is in flight at once instead of being sunk next to its use.
__device__ __forceinline__ uint4 loop_blend_prefetch128(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// One canonical chunk: lo/hi are the 16-byte column runs kc+8q..kc+8q+7 of rows g and g+8, b the
// matching four B words (columns kc+8q+{0,1}, {2,3}, {4,5}, {6,7} of token g).
__device__ __forceinline__ void loop_blend_chunk(float (&c)[4], const uint4& lo, const uint4& hi,
                                                 const uint4& b) {
    mma_bf16(c[0], c[1], c[2], c[3], lo.x, hi.x, lo.y, hi.y, b.x, b.y);
    mma_bf16(c[0], c[1], c[2], c[3], lo.z, hi.z, lo.w, hi.w, b.z, b.w);
}

// The h fragments of one warp: bh[chunk] for token `group`.
__device__ __forceinline__ void loop_blend_load_h(const __nv_bfloat16* h_tile, uint4 (&bh)[2]) {
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int quad  = lane & 3;
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        bh[chunk] = *reinterpret_cast<const uint4*>(h_tile + group * kLoopBlendHStride +
                                                    chunk * kLoopBlendChunk + quad * 8);
    }
}

// The gain/forget fragments of the m-tile whose first row is d0: chunk c of rows d0 + group
// ([c][0]) and d0 + group + 8 ([c][1]).
struct LoopBlendGateFragments {
    uint4 gain[2][2];
    uint4 forget[2][2];
};

template <bool Prefetch>
__device__ __forceinline__ LoopBlendGateFragments loop_blend_gate_fragments(const LoopBlendArgs& a,
                                                                            int s, int d0) {
    const int lane          = threadIdx.x & 31;
    const int group         = lane >> 2;
    const int quad          = lane & 3;
    const std::int64_t row  = static_cast<std::int64_t>(d0 + group) * kLoopBlendRank;
    const __nv_bfloat16* ga = a.gain[s] + row + quad * 8;
    const __nv_bfloat16* fa = a.forget[s] + row + quad * 8;
    const auto load         = [](const __nv_bfloat16* p) {
        return Prefetch ? loop_blend_prefetch128(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };
    LoopBlendGateFragments f;
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int k        = chunk * kLoopBlendChunk;
        f.gain[chunk][0]   = load(ga + k);
        f.gain[chunk][1]   = load(ga + 8 * kLoopBlendRank + k);
        f.forget[chunk][0] = load(fa + k);
        f.forget[chunk][1] = load(fa + 8 * kLoopBlendRank + k);
    }
    return f;
}

// Gain/forget chains and the blend of one m-tile (rows d0 + group and d0 + group + 8, tokens
// 2*quad and 2*quad + 1 of the tile). dv/mv/x[e]: e&1 selects the token, e>>1 the row. Invalid
// tokens yield x = 0.
__device__ __forceinline__ void loop_blend_mtile(const LoopBlendGateFragments& w,
                                                 const uint4 (&bh)[2], const float (&dv)[4],
                                                 const float (&mv)[4], int tokens, float (&x)[4]) {
    const int quad = threadIdx.x & 3;
    float g[4]     = {0.0F, 0.0F, 0.0F, 0.0F};
    float f[4]     = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        loop_blend_chunk(g, w.gain[chunk][0], w.gain[chunk][1], bh[chunk]);
        loop_blend_chunk(f, w.forget[chunk][0], w.forget[chunk][1], bh[chunk]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        x[e] = 0.0F;
        if (quad * 2 + (e & 1) < tokens) {
            const float keep = __fsub_rn(1.0F, tanhf(f[e]));
            x[e]             = __fadd_rn(__fmul_rn(keep, dv[e]), __fmul_rn(tanhf(g[e]), mv[e]));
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

inline constexpr int kLoopBlendHParts = 2 * kLoopBlendRank * kLoopBlendTokens;

__host__ __device__ constexpr std::size_t loop_blend_union_bytes(int D) {
    const std::size_t pair = static_cast<std::size_t>(kLoopBlendTokens) *
                             (2 * D + kLoopBlendPairPad) * sizeof(__nv_bfloat16);
    const std::size_t x =
        static_cast<std::size_t>(kLoopBlendTokens) * (D + kLoopBlendXPad) * sizeof(float);
    return pair > x ? pair : x;
}

inline constexpr std::size_t kLoopBlendPartBytes = kLoopBlendHParts * sizeof(float);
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
    auto* h_tile          = reinterpret_cast<__nv_bfloat16*>(part + kLoopBlendHParts);
    auto* sq              = reinterpret_cast<float*>(h_tile + kLoopBlendTokens * kLoopBlendHStride);
    auto* rstd   = sq + kLoopBlendMaxSlices * (kLoopBlendThreads / 32) * kLoopBlendTokens;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int s      = blockIdx.y;
    const int t0     = blockIdx.x * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, args.T - t0);

    const std::int64_t base = static_cast<std::int64_t>(t0) * D;
    const float* dest       = args.dest[s] + base;
    const float* message    = args.message[s] + base;
    __nv_bfloat16* out      = args.out[s] + base;

    // Pair rows: warp n normalizes token n's dest and message.
    {
        __nv_bfloat16* row = pair + warp * pair_stride;
        if (warp < tokens) {
            const float* src[2] = {dest + static_cast<std::int64_t>(warp) * D,
                                   message + static_cast<std::int64_t>(warp) * D};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float scale = loop_blend_row_rstd<false>(src[half], D, args.pair_eps);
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
        const int m_tile           = warp & 3;
        const int parity           = warp >> 2;
        const int r                = 16 * m_tile + group;
        const __nv_bfloat16* b_row = pair + group * pair_stride + quad * 8;
        float acc[2]               = {0.0F, 0.0F};
        const int slices           = 2 * D / kLoopBlendKSlice;
        for (int i = 0; i < slices; i += 2) {
            const int k0 = (i + parity) * kLoopBlendKSlice;
            const __nv_bfloat16* a_lo =
                args.down[s] + static_cast<std::int64_t>(r) * 2 * D + k0 + quad * 8;
            const __nv_bfloat16* a_hi = a_lo + static_cast<std::int64_t>(8) * 2 * D;
            float c[4]                = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 4
            for (int kc = 0; kc < kLoopBlendKSlice; kc += kLoopBlendChunk) {
                loop_blend_chunk(c, __ldg(reinterpret_cast<const uint4*>(a_lo + kc)),
                                 __ldg(reinterpret_cast<const uint4*>(a_hi + kc)),
                                 *reinterpret_cast<const uint4*>(b_row + k0 + kc));
            }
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
        uint4 bh[2];
        loop_blend_load_h(h_tile, bh);
        for (int ds = 0; ds < D / kLoopBlendSliceRows; ++ds) {
            const int d0                   = ds * kLoopBlendSliceRows + 16 * warp;
            const LoopBlendGateFragments w = loop_blend_gate_fragments<false>(args, s, d0);
            float dv[4];
            float mv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = quad * 2 + (e & 1);
                const std::int64_t at =
                    static_cast<std::int64_t>(n) * D + d0 + group + (e >> 1) * 8;
                dv[e] = n < tokens ? __ldg(dest + at) : 0.0F;
                mv[e] = n < tokens ? __ldg(message + at) : 0.0F;
            }
            float x[4];
            loop_blend_mtile(w, bh, dv, mv, tokens, x);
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

    const __nv_bfloat16* norm_w = args.norm_weight[s];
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
//
// One launch of 128-thread CTAs. The first tiles*S*4*KS CTAs are down CTAs: CTA (tile, s, ks, m)
// stages its token slice, and its warp 0 runs the m-tile-m chain of P_ks and publishes it. The
// remaining tiles*S*(D/64) CTAs
// are gate CTAs: each prefetches its 64 gain/forget rows and its dest/message values, waits until
// every K-slice of its (s, tile) is published, forms h, blends its rows over `message` and
// publishes its four m-tile sums of squares. The last gate CTA of (s, tile) normalizes the tile's
// rows and clears the two counters. Gate CTAs wait only on down CTAs, whose block indices are
// lower and which are therefore dispatched first, so every wait makes progress.

inline constexpr int kLoopBlendSplitThreads = 128; // four warps
inline constexpr int kLoopBlendChunks       = kLoopBlendKSlice / kLoopBlendChunk;
inline constexpr int kLoopBlendGateRows     = 64; // rows of one gate CTA
inline constexpr int kLoopBlendSplitSmem    = kLoopBlendTokens * kLoopBlendRawStride + 16; // floats

// Token t's FP32 scratch row inside its BF16 output row of stream s: the h partials at [0, D/3),
// the m-tile sums of squares at [D/3, D/3 + D/16).
__device__ __forceinline__ float* loop_blend_scratch(const LoopBlendArgs& a, int s, int t) {
    return reinterpret_cast<float*>(a.out[s]) + static_cast<std::int64_t>(t) * (a.D / 2);
}

// Release/acquire fence at GPU scope; paired with the relaxed counter atomics it orders the
// hand-over (lighter than the sequentially consistent __threadfence).
__device__ __forceinline__ void loop_blend_fence() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ int loop_blend_load_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void loop_blend_split_down(const LoopBlendArgs& a, int s, int tile,
                                                      int ks, int m_tile, int* counter,
                                                      float* smem) {
    float* raw       = smem; // [8][kLoopBlendRawStride] FP32 source slice
    float* rstd      = smem + kLoopBlendTokens * kLoopBlendRawStride;
    const int D      = a.D;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int t0     = tile * kLoopBlendTokens;
    const int tokens = min(kLoopBlendTokens, a.T - t0);
    const int k0     = ks * kLoopBlendKSlice;
    const bool msg   = k0 >= D;
    const float* src = (msg ? a.message[s] : a.dest[s]) + static_cast<std::int64_t>(t0) * D;
    const int col0   = msg ? k0 - D : k0;
    const int r      = 16 * m_tile + group;

    // Warp 0 runs the chain: every A fragment of it is in flight before anything else.
    uint4 lo[kLoopBlendChunks];
    uint4 hi[kLoopBlendChunks];
    if (warp == 0) {
        const __nv_bfloat16* a_lo =
            a.down[s] + static_cast<std::int64_t>(r) * 2 * D + k0 + quad * 8;
        const __nv_bfloat16* a_hi = a_lo + static_cast<std::int64_t>(8) * 2 * D;
#pragma unroll
        for (int chunk = 0; chunk < kLoopBlendChunks; ++chunk) {
            lo[chunk] = loop_blend_prefetch128(a_lo + chunk * kLoopBlendChunk);
            hi[chunk] = loop_blend_prefetch128(a_hi + chunk * kLoopBlendChunk);
        }
    }
#pragma unroll
    for (int i = 0; i < kLoopBlendTokens * kLoopBlendKSlice / 4 / kLoopBlendSplitThreads; ++i) {
        const int e = threadIdx.x + i * kLoopBlendSplitThreads;
        const int n = e / (kLoopBlendKSlice / 4);
        const int c = 4 * (e % (kLoopBlendKSlice / 4));
        if (n < tokens) {
            *reinterpret_cast<float4*>(raw + n * kLoopBlendRawStride + c) = __ldcg(
                reinterpret_cast<const float4*>(src + static_cast<std::int64_t>(n) * D + col0 + c));
        }
    }
    for (int n = warp; n < tokens; n += kLoopBlendSplitThreads / 32) {
        const float v =
            loop_blend_row_rstd<true>(src + static_cast<std::int64_t>(n) * D, D, a.pair_eps);
        if (lane == 0) { rstd[n] = v; }
    }
    __syncthreads();
    if (warp != 0) { return; }

    const bool valid   = group < tokens;
    const float scale  = valid ? rstd[group] : 0.0F;
    const float* b_row = raw + (valid ? group : 0) * kLoopBlendRawStride + quad * 8;
    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int chunk = 0; chunk < kLoopBlendChunks; ++chunk) {
        uint4 b = make_uint4(0U, 0U, 0U, 0U);
        if (valid) {
            const float4 v0 = *reinterpret_cast<const float4*>(b_row + chunk * kLoopBlendChunk);
            const float4 v1 = *reinterpret_cast<const float4*>(b_row + chunk * kLoopBlendChunk + 4);
            b = make_uint4(loop_blend_pack(v0.x, v0.y, scale), loop_blend_pack(v0.z, v0.w, scale),
                           loop_blend_pack(v1.x, v1.y, scale), loop_blend_pack(v1.z, v1.w, scale));
        }
        loop_blend_chunk(c, lo[chunk], hi[chunk], b);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = quad * 2 + (e & 1);
        if (n < tokens) {
            __stcg(loop_blend_scratch(a, s, t0 + n) + ks * kLoopBlendRank + r + (e >> 1) * 8, c[e]);
        }
    }
    loop_blend_fence();
    __syncwarp();
    if (lane == 0) { atomicAdd(counter, 1); }
}

__device__ __forceinline__ void loop_blend_split_gate(const LoopBlendArgs& a, int s, int tile,
                                                      int block, int* counter, float* smem) {
    auto* h_tile            = reinterpret_cast<__nv_bfloat16*>(smem); // [8][kLoopBlendHStride]
    int* last               = reinterpret_cast<int*>(smem + kLoopBlendTokens * kLoopBlendRawStride);
    const int D             = a.D;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int group  = lane >> 2;
    const int quad   = lane & 3;
    const int t0            = tile * kLoopBlendTokens;
    const int tokens        = min(kLoopBlendTokens, a.T - t0);
    const int d0            = block * kLoopBlendGateRows + 16 * warp;
    const std::int64_t base = static_cast<std::int64_t>(t0) * D;
    float* message          = a.message[s] + base;

    // Prefetch the warp's gain/forget fragments and its dest/message values.
    const LoopBlendGateFragments w = loop_blend_gate_fragments<true>(a, s, d0);
    float dv[4];
    float mv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n           = quad * 2 + (e & 1);
        const std::int64_t at = static_cast<std::int64_t>(n) * D + d0 + group + (e >> 1) * 8;
        dv[e]                 = n < tokens ? __ldg(a.dest[s] + base + at) : 0.0F;
        mv[e]                 = n < tokens ? __ldcg(message + at) : 0.0F;
    }

    const int slices = 2 * D / kLoopBlendKSlice;
    if (threadIdx.x == 0) {
        while (loop_blend_load_acquire(counter) < 4 * slices) {}
    }
    __syncthreads();
    loop_blend_fence();

    {
        // Thread (n, r4) sums ranks 4*r4..4*r4+3 of token n over the slices, every load first.
        static_assert(kLoopBlendTokens * kLoopBlendRank / 4 == kLoopBlendSplitThreads);
        constexpr int kMaxSlices = 2 * 2304 / kLoopBlendKSlice;
        const int n              = threadIdx.x / (kLoopBlendRank / 4);
        const int r              = 4 * (threadIdx.x % (kLoopBlendRank / 4));
        float4 h                 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        if (n < tokens) {
            const float* scratch = loop_blend_scratch(a, s, t0 + n) + r;
            float4 p[kMaxSlices];
#pragma unroll
            for (int ks = 0; ks < kMaxSlices; ++ks) {
                if (ks < slices) {
                    p[ks] = __ldcg(reinterpret_cast<const float4*>(scratch + ks * kLoopBlendRank));
                }
            }
#pragma unroll
            for (int ks = 0; ks < kMaxSlices; ++ks) {
                if (ks < slices) {
                    h.x = __fadd_rn(h.x, p[ks].x);
                    h.y = __fadd_rn(h.y, p[ks].y);
                    h.z = __fadd_rn(h.z, p[ks].z);
                    h.w = __fadd_rn(h.w, p[ks].w);
                }
            }
        }
        auto* dst = reinterpret_cast<__nv_bfloat162*>(h_tile + n * kLoopBlendHStride + r);
        dst[0]    = __floats2bfloat162_rn(h.x, h.y);
        dst[1]    = __floats2bfloat162_rn(h.z, h.w);
    }
    __syncthreads();

    uint4 bh[2];
    loop_blend_load_h(h_tile, bh);
    float x[4];
    loop_blend_mtile(w, bh, dv, mv, tokens, x);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = quad * 2 + (e & 1);
        if (n < tokens) {
            __stcg(message + static_cast<std::int64_t>(n) * D + d0 + group + (e >> 1) * 8, x[e]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float v = loop_blend_mtile_sq(x, j);
        const int n   = quad * 2 + j;
        if (group == 0 && n < tokens) {
            __stcg(loop_blend_scratch(a, s, t0 + n) + D / 3 + d0 / 16, v);
        }
    }
    loop_blend_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        *last = atomicAdd(counter + 1, 1) == D / kLoopBlendGateRows - 1 ? 1 : 0;
    }
    __syncthreads();
    if (*last == 0) { return; }
    loop_blend_fence();

    // Last gate CTA of (s, tile): sum the m-tile sums in slice order and normalize the rows.
    float* slice_sums  = smem; // [8][D/128], over the dead h tile
    float* rstd        = smem + kLoopBlendTokens * kLoopBlendMaxSlices;
    const int ds_count = D / kLoopBlendSliceRows;
    for (int e = threadIdx.x; e < tokens * ds_count; e += kLoopBlendSplitThreads) {
        const float* m = loop_blend_scratch(a, s, t0 + e / ds_count) + D / 3 +
                         (e % ds_count) * (kLoopBlendSliceRows / 16);
        const float4 m0 = __ldcg(reinterpret_cast<const float4*>(m));
        const float4 m1 = __ldcg(reinterpret_cast<const float4*>(m + 4));
        float slice     = 0.0F;
        for (const float v : {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w}) {
            slice = __fadd_rn(slice, v);
        }
        slice_sums[e] = slice;
    }
    __syncthreads();
    if (threadIdx.x < tokens) {
        float total = 0.0F;
        for (int ds = 0; ds < ds_count; ++ds) {
            total = __fadd_rn(total, slice_sums[threadIdx.x * ds_count + ds]);
        }
        rstd[threadIdx.x] = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(D)), a.norm_eps));
    }
    __syncthreads();
    const __nv_bfloat16* norm_w = a.norm_weight[s];
    __nv_bfloat16* out          = a.out[s] + base;
    constexpr int kPairs        = 2304 / (2 * kLoopBlendSplitThreads);
    for (int n = 0; n < tokens; ++n) {
        const float r = rstd[n];
        float2 xv[kPairs];
        float2 wv[kPairs];
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            const int c = 2 * (threadIdx.x + i * kLoopBlendSplitThreads);
            if (c < D) {
                xv[i] = __ldcg(reinterpret_cast<const float2*>(
                    message + static_cast<std::int64_t>(n) * D + c));
                wv[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + c));
            }
        }
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            const int c = 2 * (threadIdx.x + i * kLoopBlendSplitThreads);
            if (c < D) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(n) * D + c) =
                    loop_blend_norm2(xv[i].x, xv[i].y, r, wv[i]);
            }
        }
    }
    if (threadIdx.x == 0) {
        counter[0] = 0;
        counter[1] = 0;
    }
}

// grid (tiles*S*(4*KS + D/64)): down CTAs (one m-tile of one K-slice each) first, then gate CTAs.
__global__ void __launch_bounds__(kLoopBlendSplitThreads)
    loop_message_blend_split_kernel(const LoopBlendArgs args) {
    __shared__ __align__(16) float smem[kLoopBlendSplitSmem];
    const int chains = 4 * 2 * args.D / kLoopBlendKSlice; // (K-slice, m-tile) pairs
    const int down   = args.tiles * args.S * chains;
    const int index  = static_cast<int>(blockIdx.x);
    if (index < down) {
        const int st    = index / chains;
        const int chain = index % chains;
        loop_blend_split_down(args, st % args.S, st / args.S, chain / 4, chain % 4,
                              args.sync + 2 * st, smem);
    } else {
        const int blocks = args.D / kLoopBlendGateRows;
        const int st     = (index - down) / blocks;
        loop_blend_split_gate(args, st % args.S, st / args.S, (index - down) % blocks,
                              args.sync + 2 * st, smem);
    }
}

} // namespace ninfer::ops
