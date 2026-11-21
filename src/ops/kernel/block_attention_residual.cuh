#pragma once

// Implements: include/ninfer/ops/block_attention_residual.h
// Match: D = 8 * blockDim.x with blockDim.x a multiple of 32, every source row 16-byte aligned.
// One CTA owns one (token, read) and every query of that read: each thread holds one 8-channel
// slice of every source in registers, so the sources are read from memory exactly once per read.
// The source count is a runtime value up to the MaxSources template bound. Every CTA reduction
// runs on fixed 8-value chunks (sources of one query, or queries) with one butterfly order, so a
// read's evaluation order depends only on its own S and Q: its bits are independent of the bound,
// of the other reads of the launch, of T and of the token's column.

#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kAttnResMaxQueries = 4;
inline constexpr int kAttnResMaxReads   = 3;
// D <= 3072: at most 12 warps, so every SM sub-partition holds 3 warps of up to 168 registers.
inline constexpr int kAttnResMaxThreads = 384;
inline constexpr int kAttnResMaxWarps   = kAttnResMaxThreads / 32;
inline constexpr int kAttnResChunk      = 8; // values per reduction chunk; S <= 8 and Q <= 4

struct AttnResRead {
    const __nv_bfloat16* blocks;
    std::int64_t block_stride; // elements between block slabs
    const __nv_bfloat16* last;
    const __nv_bfloat16* addend;                          // nullable
    const float* queries;                                 // [D,Q]
    const __nv_bfloat16* norm_weight[kAttnResMaxQueries]; // [D] per query; null without norm
    void* out;                                            // [D,T,Q] BF16 (norm) or FP32
    std::int64_t out_stride;                              // elements between query slabs of out
    std::int32_t S;                                       // sources: blocks + last
    std::int32_t Q;
};

struct AttnResArgs {
    AttnResRead read[kAttnResMaxReads];
    std::int32_t D;
    float eps;
    float norm_eps;
    float inv_sqrt_d;
};

// Exact BF16 -> FP32 widening of the 8 values of one 16-byte row slice, element 2i in the low
// half of word i.
__device__ __forceinline__ void attn_res_unpack8(const uint4& raw, float* v) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i]     = __uint_as_float(words[i] << 16);
        v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000U);
    }
}

__device__ __forceinline__ unsigned attn_res_pack2(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return static_cast<unsigned>(__bfloat16_as_ushort(h.x)) |
           (static_cast<unsigned>(__bfloat16_as_ushort(h.y)) << 16);
}

// Butterfly reduce-scatter of one chunk over the warp: lane l returns the warp total of value
// l % 8 (lanes l, l^8, l^16 and l^24 return the same bits). Lane pairs are combined over lane bits
// 4, 2, 1, 8, 16 in that order for every value.
__device__ __forceinline__ float attn_res_warp_scatter(float (&v)[kAttnResChunk]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int h = kAttnResChunk / 2; h >= 1; h >>= 1) {
        const bool upper = (lane & h) != 0;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const float send = upper ? v[i] : v[i + h];
            const float keep = upper ? v[i + h] : v[i];
            v[i]             = keep + __shfl_xor_sync(0xffffffffU, send, h);
        }
    }
    float s = v[0];
    s += __shfl_xor_sync(0xffffffffU, s, 8);
    s += __shfl_xor_sync(0xffffffffU, s, 16);
    return s;
}

// Sums the first `chunks` chunks of per-thread values over the CTA: the warp totals of value k are
// added in warp order by one thread. Every thread receives every total of the active chunks.
template <int Chunks>
__device__ __forceinline__ void attn_res_block_sum(float (&v)[Chunks][kAttnResChunk], int chunks,
                                                   float* scratch, float* totals) {
    constexpr int kValues = Chunks * kAttnResChunk;
    const int lane        = threadIdx.x & 31;
    const int warp        = threadIdx.x >> 5;
    const int warps       = blockDim.x >> 5;
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        if (c < chunks) {
            const float s = attn_res_warp_scatter(v[c]);
            if (lane < kAttnResChunk) { scratch[warp * kValues + c * kAttnResChunk + lane] = s; }
        }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < chunks * kAttnResChunk; k += blockDim.x) {
        float s = 0.0f;
#pragma unroll 4
        for (int w = 0; w < warps; ++w) { s += scratch[w * kValues + k]; }
        totals[k] = s;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        if (c < chunks) {
            const float4 lo = *reinterpret_cast<const float4*>(totals + c * kAttnResChunk);
            const float4 hi = *reinterpret_cast<const float4*>(totals + c * kAttnResChunk + 4);
            v[c][0] = lo.x, v[c][1] = lo.y, v[c][2] = lo.z, v[c][3] = lo.w;
            v[c][4] = hi.x, v[c][5] = hi.y, v[c][6] = hi.z, v[c][7] = hi.w;
        }
    }
}

template <int MaxSources>
__global__ void __launch_bounds__(kAttnResMaxThreads)
    block_attention_residual_kernel(const __grid_constant__ AttnResArgs args) {
    static_assert(MaxSources <= kAttnResChunk && kAttnResMaxQueries <= kAttnResChunk);
    // Chunk 0: per-source sums of squares; chunk 1 + j: query j's dot with every source.
    constexpr int kChunks = 1 + kAttnResMaxQueries;
    __shared__ float scratch[kAttnResMaxWarps * kChunks * kAttnResChunk];
    __shared__ __align__(16) float totals[kChunks * kAttnResChunk];

    const AttnResRead& r = args.read[blockIdx.y];
    const std::int64_t t = blockIdx.x;
    const int d0         = threadIdx.x * 8;
    const std::int64_t D = args.D;
    const int S          = r.S;
    const int Q          = r.Q;
    const bool normed    = r.norm_weight[0] != nullptr;

    // Issue every independent load up front: sources, addend, queries and norm weights. Per-source
    // selects (not a branch on n == S - 1) keep every array in registers.
    uint4 raw[MaxSources];
#pragma unroll
    for (int n = 0; n < MaxSources; ++n) {
        const __nv_bfloat16* src = n < S - 1 ? r.blocks + n * r.block_stride : r.last;
        if (n < S) { raw[n] = load_vec<uint4>(src + t * D + d0); }
    }
    // -0 is the exact additive identity, so an absent addend leaves the last source unchanged.
    uint4 raw_addend = make_uint4(0x80008000U, 0x80008000U, 0x80008000U, 0x80008000U);
    if (r.addend != nullptr) { raw_addend = load_vec<uint4>(r.addend + t * D + d0); }
    float q[kAttnResMaxQueries][8];
#pragma unroll
    for (int j = 0; j < kAttnResMaxQueries; ++j) {
        if (j < Q) {
            const float4 lo = load_vec<float4>(r.queries + j * D + d0);
            const float4 hi = load_vec<float4>(r.queries + j * D + d0 + 4);
            q[j][0] = lo.x, q[j][1] = lo.y, q[j][2] = lo.z, q[j][3] = lo.w;
            q[j][4] = hi.x, q[j][5] = hi.y, q[j][6] = hi.z, q[j][7] = hi.w;
        }
    }
    uint4 raw_weight[kAttnResMaxQueries];
#pragma unroll
    for (int j = 0; j < kAttnResMaxQueries; ++j) {
        if (normed && j < Q) { raw_weight[j] = load_vec<uint4>(r.norm_weight[j] + d0); }
    }

    float x[MaxSources][8];
    float a[8];
    attn_res_unpack8(raw_addend, a);
#pragma unroll
    for (int n = 0; n < MaxSources; ++n) {
        if (n < S) {
            attn_res_unpack8(raw[n], x[n]);
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[n][i] += n == S - 1 ? a[i] : -0.0f; }
        }
    }

    // Phase 1: per-source sum of squares and raw query dot products.
    float red[kChunks][kAttnResChunk];
#pragma unroll
    for (int n = 0; n < kAttnResChunk; ++n) {
        float ss = 0.0f;
        if (n < MaxSources && n < S) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { ss = fmaf(x[n][i], x[n][i], ss); }
        }
        red[0][n] = ss;
#pragma unroll
        for (int j = 0; j < kAttnResMaxQueries; ++j) {
            float dot = 0.0f;
            if (n < MaxSources && n < S && j < Q) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { dot = fmaf(q[j][i], x[n][i], dot); }
            }
            red[1 + j][n] = dot;
        }
    }
    attn_res_block_sum<kChunks>(red, 1 + Q, scratch, totals);

    float rstd[MaxSources];
#pragma unroll
    for (int n = 0; n < MaxSources; ++n) {
        rstd[n] = n < S ? rsqrtf(red[0][n] / static_cast<float>(D) + args.eps) : 0.0f;
    }

    float mix[kAttnResMaxQueries][8];
    float mix_ss[1][kAttnResChunk];
#pragma unroll
    for (int j = 0; j < kAttnResChunk; ++j) { mix_ss[0][j] = 0.0f; }
#pragma unroll
    for (int j = 0; j < kAttnResMaxQueries; ++j) {
        if (j >= Q) { continue; }
        float logit[MaxSources];
        float m = -INFINITY;
#pragma unroll
        for (int n = 0; n < MaxSources; ++n) {
            if (n < S) {
                logit[n] = red[1 + j][n] * rstd[n] * args.inv_sqrt_d;
                m        = fmaxf(m, logit[n]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int n = 0; n < MaxSources; ++n) {
            if (n < S) {
                logit[n] = expf(logit[n] - m);
                sum += logit[n];
            }
        }
        const float inv_sum = 1.0f / sum;
#pragma unroll
        for (int i = 0; i < 8; ++i) { mix[j][i] = 0.0f; }
#pragma unroll
        for (int n = 0; n < MaxSources; ++n) {
            if (n < S) {
                const float w = logit[n] * inv_sum * rstd[n];
#pragma unroll
                for (int i = 0; i < 8; ++i) { mix[j][i] = fmaf(w, x[n][i], mix[j][i]); }
            }
        }
        if (normed) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { mix_ss[0][j] = fmaf(mix[j][i], mix[j][i], mix_ss[0][j]); }
        }
    }

    if (normed) {
        attn_res_block_sum<1>(mix_ss, 1, scratch, totals);
        auto* out = static_cast<__nv_bfloat16*>(r.out);
#pragma unroll
        for (int j = 0; j < kAttnResMaxQueries; ++j) {
            if (j >= Q) { continue; }
            const float rn = rsqrtf(mix_ss[0][j] / static_cast<float>(D) + args.norm_eps);
            float w[8];
            attn_res_unpack8(raw_weight[j], w);
            const auto y       = [&](int i) { return w[i] * (mix[j][i] * rn); };
            const uint4 packed = make_uint4(attn_res_pack2(y(0), y(1)), attn_res_pack2(y(2), y(3)),
                                            attn_res_pack2(y(4), y(5)), attn_res_pack2(y(6), y(7)));
            store_vec(out + j * r.out_stride + t * D + d0, packed);
        }
    } else {
        auto* out = static_cast<float*>(r.out);
#pragma unroll
        for (int j = 0; j < kAttnResMaxQueries; ++j) {
            if (j >= Q) { continue; }
            float* dst = out + j * r.out_stride + t * D + d0;
            store_vec(dst, make_float4(mix[j][0], mix[j][1], mix[j][2], mix[j][3]));
            store_vec(dst + 4, make_float4(mix[j][4], mix[j][5], mix[j][6], mix[j][7]));
        }
    }
}

} // namespace ninfer::ops
