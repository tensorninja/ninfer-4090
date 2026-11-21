#pragma once

// ninfer::ops::detail - private launch prototype for block_attention_residual.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops::detail {

void block_attention_residual_launch(const Tensor& blocks, const Tensor& last, const Tensor& addend,
                                     const Tensor& queries, std::span<const Tensor> norm_weights,
                                     float eps, float norm_eps, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
