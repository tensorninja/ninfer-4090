#pragma once

// ninfer::ops::detail - private launch prototype for rope. Included by the wrapper
// and defined by the CUDA launcher.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void rope_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
                 cudaStream_t stream);

void rope_single_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& x,
                        cudaStream_t stream);

// Text MRoPE D256/R64/theta 1e7 with reciprocal-power frequencies: q and k as 16/2 heads, or q
// alone (k null) as 16 or 2 heads.
void rope_reciprocal_launch(const Tensor& positions, Tensor* q, Tensor* k, cudaStream_t stream);

} // namespace ninfer::ops::detail
