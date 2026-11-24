#pragma once

// Implements: include/ninfer/ops/block_dynamic_conv.h
// One CTA per column; each thread owns 8-channel vectors, which never straddle a 16-channel group.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void block_dynamic_conv_kernel(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ coefficients,
                                          std::int64_t coefficient_stride,
                                          const __nv_bfloat16* __restrict__ base, int hidden,
                                          int block, bool accumulate,
                                          __nv_bfloat16* __restrict__ out) {
    const int column        = static_cast<int>(blockIdx.x);
    const bool first        = column % block == 0;
    const int groups        = hidden / 16;
    const auto* row         = x + static_cast<std::int64_t>(column) * hidden;
    const auto* prior       = row - hidden;
    const auto* coefficient = coefficients + coefficient_stride * column;
    auto* target            = out + static_cast<std::int64_t>(column) * hidden;
    for (int vector = static_cast<int>(threadIdx.x); vector < hidden / 8;
         vector += static_cast<int>(blockDim.x)) {
        const int channel        = vector * 8;
        const int group          = channel / 16;
        const float d0           = __bfloat162float(coefficient[group]);
        const float d1           = __bfloat162float(coefficient[groups + group]);
        const uint4 current_bits = *reinterpret_cast<const uint4*>(row + channel);
        const uint4 base0_bits   = *reinterpret_cast<const uint4*>(base + channel);
        const uint4 base1_bits   = *reinterpret_cast<const uint4*>(base + hidden + channel);
        uint4 previous_bits      = make_uint4(0U, 0U, 0U, 0U);
        if (!first) { previous_bits = *reinterpret_cast<const uint4*>(prior + channel); }
        uint4 out_bits = make_uint4(0U, 0U, 0U, 0U);
        if (accumulate) { out_bits = *reinterpret_cast<const uint4*>(target + channel); }
        const auto* current  = reinterpret_cast<const __nv_bfloat16*>(&current_bits);
        const auto* previous = reinterpret_cast<const __nv_bfloat16*>(&previous_bits);
        const auto* base0    = reinterpret_cast<const __nv_bfloat16*>(&base0_bits);
        const auto* base1    = reinterpret_cast<const __nv_bfloat16*>(&base1_bits);
        auto* result         = reinterpret_cast<__nv_bfloat16*>(&out_bits);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float value = (__bfloat162float(base0[i]) + d0) * __bfloat162float(current[i]) +
                          (__bfloat162float(base1[i]) + d1) * __bfloat162float(previous[i]);
            if (accumulate) { value += __bfloat162float(result[i]); }
            result[i] = __float2bfloat16(value);
        }
        *reinterpret_cast<uint4*>(target + channel) = out_bits;
    }
}

} // namespace ninfer::ops
