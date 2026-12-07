#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail {
void launch_block_quant(const __nv_bfloat16* x, uint8_t* q, uint8_t* s, float* a, int t, int k,
                        cudaStream_t stream);
void launch_sigmoid_router(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* b, int* ids,
                           float* weights, uint8_t* q, uint8_t* s, float* a, float* scores, int t,
                           uint32_t* route_counts, cudaStream_t stream);
} // namespace ninfer::ops::detail
