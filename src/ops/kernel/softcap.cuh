#pragma once

// Implements: include/ninfer/ops/softcap.h
// Grid-stride over every (row, column) element; columns may be strided views.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void tanh_softcap_kernel(const float* x, std::int64_t x_stride, float* out,
                                    std::int64_t out_stride, std::int32_t rows,
                                    std::int32_t cols, float cap) {
    const float inv_cap     = 1.0F / cap;
    const std::int64_t n    = static_cast<std::int64_t>(rows) * cols;
    const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        const std::int64_t col = i / rows;
        const std::int64_t row = i - col * rows;
        const float v          = x[col * x_stride + row];
        out[col * out_stride + row] = cap * tanhf(v * inv_cap);
    }
}

__global__ void scaled_tanh_softcap_kernel(const __nv_bfloat162* x, float2* out, std::int64_t pairs,
                                           float scale, float cap) {
    const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < pairs; i += step) {
        const float2 v = __bfloat1622float2(x[i]);
        out[i]         = make_float2(cap * tanhf(v.x * scale), cap * tanhf(v.y * scale));
    }
}

__global__ void scaled_tanh_softcap_tail_kernel(const __nv_bfloat16* x, float* out,
                                                std::int64_t index, float scale, float cap) {
    out[index] = cap * tanhf(__bfloat162float(x[index]) * scale);
}

} // namespace ninfer::ops
