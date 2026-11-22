#pragma once

#include "ninfer/ops/lora.h"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

namespace ninfer::ops::detail {

struct LoraSiteParams {
    const __nv_bfloat16* x;
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    __nv_bfloat16* dest;
    std::int64_t a_stride, b_stride;
    int n, k;
};

struct LoraLaunchParams {
    LoraSiteParams sites[kMaximumLoraSites];
    const int* adapters;
    float* temp; // [token, site, rank], complete FP32 A*x
    int site_count, adapter_stride;
    bool single_bank;
};

__device__ __forceinline__ int adapter_of(const LoraLaunchParams& p, int token) {
    return p.adapters[p.adapter_stride == 0 ? 0 : token / p.adapter_stride];
}

inline constexpr int kShrinkThreads = 256;
inline constexpr int kExpandThreads = 128;

// Each CTA owns a full dot product. In particular neither its K partition nor its
// reduction tree depends on how many other tokens/sites are in the call.
template <int Rank, bool Packed>
__global__ void lora_shrink(const __grid_constant__ LoraLaunchParams p, int first) {
    const int site = blockIdx.z, token = first + blockIdx.y, rank_row = blockIdx.x;
    const auto& s = p.sites[site];
    if (!s.a || !s.b) return;
    const int slot = p.single_bank ? 0 : adapter_of(p, token);
    if (slot < 0) return;
    const auto* a = s.a + slot * s.a_stride + static_cast<std::int64_t>(rank_row) * s.k;
    const auto* x = s.x + static_cast<std::int64_t>(token) * s.k;
    float sum     = 0.0F;
    for (std::int64_t col = 8 * threadIdx.x; col < s.k; col += 8 * kShrinkThreads) {
        if constexpr (Packed) {
            const auto av = load_vec<Bf16x8Pack>(a + col);
            const auto xv = load_vec<Bf16x8Pack>(x + col);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 w = __bfloat1622float2(av.pair[j]), v = __bfloat1622float2(xv.pair[j]);
                sum = fmaf(w.x, v.x, sum);
                sum = fmaf(w.y, v.y, sum);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (col + j < s.k) sum = fmaf(float(a[col + j]), float(x[col + j]), sum);
            }
        }
    }
    __shared__ float warps[kShrinkThreads / 32];
    sum = block_reduce_sum<kShrinkThreads>(sum, warps);
    if (threadIdx.x == 0) {
        p.temp[(static_cast<std::int64_t>(token) * p.site_count + site) * Rank + rank_row] = sum;
    }
}

// Four adjacent coefficients per lane. A subgroup owns one output, with no
// shared-memory staging or inter-warp barrier. Rank and T do not affect routing.
template <int Rank, bool Packed>
__global__ void lora_expand(const __grid_constant__ LoraLaunchParams p, int first) {
    constexpr int lanes = Rank / 4;
    const int site = blockIdx.z, token = first + blockIdx.y;
    const auto& s = p.sites[site];
    const int row = blockIdx.x * (kExpandThreads / lanes) + threadIdx.x / lanes;
    if (!s.a || !s.b || row >= s.n) return;
    const int slot = adapter_of(p, token);
    if (slot < 0) return;
    const int j   = (threadIdx.x % lanes) * 4;
    const auto* b = s.b + slot * s.b_stride + static_cast<std::int64_t>(row) * Rank + j;
    const auto t  = load_vec<float4>(
        p.temp + (static_cast<std::int64_t>(token) * p.site_count + site) * Rank + j);
    float v[4];
    if constexpr (Packed) {
        const auto pack = load_vec<Bf16x4Pack>(b);
        const auto lo = __bfloat1622float2(pack.pair[0]), hi = __bfloat1622float2(pack.pair[1]);
        v[0] = lo.x;
        v[1] = lo.y;
        v[2] = hi.x;
        v[3] = hi.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = float(b[i]);
    }
    float sum = fmaf(v[3], t.w, fmaf(v[2], t.z, fmaf(v[1], t.y, v[0] * t.x)));
    sum       = warp_reduce_sum<lanes>(sum, __activemask());
    if (j == 0) {
        auto& y = s.dest[static_cast<std::int64_t>(token) * s.n + row];
        y       = __float2bfloat16_rn(float(y) + sum);
    }
}

} // namespace ninfer::ops::detail
