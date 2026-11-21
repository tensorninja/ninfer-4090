#pragma once

// Implements: include/ninfer/ops/embedding_rmsnorm.h
// Match: D = 8 * blockDim.x, 16-byte aligned rows. One CTA per token; each thread loads one
// 16-byte slice of the selected row (from device memory or a mapped host table) exactly once.

#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void embedding_rmsnorm_kernel(const std::int32_t* __restrict__ ids,
                                         const __nv_bfloat16* table,
                                         const __nv_bfloat16* __restrict__ weight, float eps,
                                         __nv_bfloat16* __restrict__ out, std::int32_t D) {
    __shared__ float warp_sums[32];
    const std::int64_t t  = blockIdx.x;
    const std::int64_t id = ids[t];
    const int d0          = threadIdx.x * 8;

    const uint4 raw = load_vec<uint4>(table + id * D + d0);
    const auto* p   = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float ss = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        ss             = fmaf(f.x, f.x, ss);
        ss             = fmaf(f.y, f.y, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) { warp_sums[threadIdx.x >> 5] = ss; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) { total += warp_sums[w]; }
    const float r = rsqrtf(total / static_cast<float>(D) + eps);

    const uint4 wraw = load_vec<uint4>(weight + d0);
    const auto* wp   = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    uint4 packed;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 w = __bfloat1622float2(wp[i]);
        o[i]           = __floats2bfloat162_rn(w.x * (v[2 * i] * r), w.y * (v[2 * i + 1] * r));
    }
    store_vec(out + t * D + d0, packed);
}

} // namespace ninfer::ops
