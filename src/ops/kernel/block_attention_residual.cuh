#pragma once

// Implements: include/ninfer/ops/block_attention_residual.h
// Match: D = 8 * blockDim.x with blockDim.x a multiple of 32, every source row 16-byte aligned.
// One CTA owns one token and every query: each thread holds one 8-channel slice of every source
// in registers, so the sources are read from memory exactly once.

#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kAttnResMaxQueries = 4;
inline constexpr int kAttnResMaxWarps   = 32;

struct AttnResArgs {
    const __nv_bfloat16* blocks;
    std::int64_t block_stride; // elements between block slabs
    const __nv_bfloat16* last;
    const __nv_bfloat16* addend; // nullable
    const float* queries;        // [D,Q]
    const __nv_bfloat16* norm_weight[kAttnResMaxQueries]; // [D] per query; null without norm
    void* out;                        // [D,T,Q] BF16 (norm) or FP32
    std::int64_t out_stride;          // elements between query slabs of out
    std::int32_t D;
    std::int32_t T;
    std::int32_t Q;
    float eps;
    float norm_eps;
    float inv_sqrt_d;
};

__device__ __forceinline__ void attn_res_load8(const __nv_bfloat16* src, float* v) {
    const uint4 raw = load_vec<uint4>(src);
    const auto* p   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
    }
}

// Sums `count` per-thread values over the CTA. Every thread receives every total.
template <int MaxCount>
__device__ __forceinline__ void attn_res_block_sum(float* values, int count, float* scratch) {
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < MaxCount; ++k) {
        if (k < count) {
            const float s = warp_sum(values[k]);
            if (lane == 0) { scratch[k * kAttnResMaxWarps + warp] = s; }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < MaxCount; ++k) {
        if (k < count) {
            float s = 0.0f;
            for (int w = 0; w < warps; ++w) { s += scratch[k * kAttnResMaxWarps + w]; }
            values[k] = s;
        }
    }
    __syncthreads();
}

template <int S, bool ApplyNorm>
__global__ void block_attention_residual_kernel(AttnResArgs args) {
    constexpr int kPhase1 = S + S * kAttnResMaxQueries;
    __shared__ float scratch[kPhase1 * kAttnResMaxWarps];

    const std::int64_t t = blockIdx.x;
    const int d0         = threadIdx.x * 8;
    const std::int64_t D = args.D;

    float x[S][8];
#pragma unroll
    for (int n = 0; n < S - 1; ++n) {
        attn_res_load8(args.blocks + n * args.block_stride + t * D + d0, x[n]);
    }
    attn_res_load8(args.last + t * D + d0, x[S - 1]);
    if (args.addend != nullptr) {
        float a[8];
        attn_res_load8(args.addend + t * D + d0, a);
#pragma unroll
        for (int i = 0; i < 8; ++i) { x[S - 1][i] += a[i]; }
    }

    float q[kAttnResMaxQueries][8];
#pragma unroll
    for (int j = 0; j < kAttnResMaxQueries; ++j) {
        if (j < args.Q) {
            const float4 lo = load_vec<float4>(args.queries + j * D + d0);
            const float4 hi = load_vec<float4>(args.queries + j * D + d0 + 4);
            q[j][0] = lo.x, q[j][1] = lo.y, q[j][2] = lo.z, q[j][3] = lo.w;
            q[j][4] = hi.x, q[j][5] = hi.y, q[j][6] = hi.z, q[j][7] = hi.w;
        }
    }

    // Phase 1: per-source sum of squares and raw query dot products.
    float red[kPhase1];
#pragma unroll
    for (int n = 0; n < S; ++n) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { ss = fmaf(x[n][i], x[n][i], ss); }
        red[n] = ss;
#pragma unroll
        for (int j = 0; j < kAttnResMaxQueries; ++j) {
            float dot = 0.0f;
            if (j < args.Q) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { dot = fmaf(q[j][i], x[n][i], dot); }
            }
            red[S + j * S + n] = dot;
        }
    }
    attn_res_block_sum<kPhase1>(red, S + args.Q * S, scratch);

    float rstd[S];
#pragma unroll
    for (int n = 0; n < S; ++n) { rstd[n] = rsqrtf(red[n] / static_cast<float>(D) + args.eps); }

    float mix[kAttnResMaxQueries][8];
    float mix_ss[kAttnResMaxQueries];
#pragma unroll
    for (int j = 0; j < kAttnResMaxQueries; ++j) {
        mix_ss[j] = 0.0f;
        if (j >= args.Q) { continue; }
        float logit[S];
        float m = -INFINITY;
#pragma unroll
        for (int n = 0; n < S; ++n) {
            logit[n] = red[S + j * S + n] * rstd[n] * args.inv_sqrt_d;
            m        = fmaxf(m, logit[n]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int n = 0; n < S; ++n) {
            logit[n] = expf(logit[n] - m);
            sum += logit[n];
        }
        const float inv_sum = 1.0f / sum;
#pragma unroll
        for (int i = 0; i < 8; ++i) { mix[j][i] = 0.0f; }
#pragma unroll
        for (int n = 0; n < S; ++n) {
            const float w = logit[n] * inv_sum * rstd[n];
#pragma unroll
            for (int i = 0; i < 8; ++i) { mix[j][i] = fmaf(w, x[n][i], mix[j][i]); }
        }
        if constexpr (ApplyNorm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { mix_ss[j] = fmaf(mix[j][i], mix[j][i], mix_ss[j]); }
        }
    }

    if constexpr (ApplyNorm) {
        attn_res_block_sum<kAttnResMaxQueries>(mix_ss, args.Q, scratch);
        auto* out = static_cast<__nv_bfloat16*>(args.out);
#pragma unroll
        for (int j = 0; j < kAttnResMaxQueries; ++j) {
            if (j >= args.Q) { continue; }
            const float r = rsqrtf(mix_ss[j] / static_cast<float>(D) + args.norm_eps);
            float w[8];
            attn_res_load8(args.norm_weight[j] + d0, w);
            uint4 packed;
            auto* p = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = __floats2bfloat162_rn(w[2 * i] * (mix[j][2 * i] * r),
                                             w[2 * i + 1] * (mix[j][2 * i + 1] * r));
            }
            store_vec(out + j * args.out_stride + static_cast<std::int64_t>(t) * D + d0, packed);
        }
    } else {
        auto* out = static_cast<float*>(args.out);
#pragma unroll
        for (int j = 0; j < kAttnResMaxQueries; ++j) {
            if (j >= args.Q) { continue; }
            float* dst = out + j * args.out_stride + static_cast<std::int64_t>(t) * D + d0;
            store_vec(dst, make_float4(mix[j][0], mix[j][1], mix[j][2], mix[j][3]));
            store_vec(dst + 4, make_float4(mix[j][4], mix[j][5], mix[j][6], mix[j][7]));
        }
    }
}

} // namespace ninfer::ops
