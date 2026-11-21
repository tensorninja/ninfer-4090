#pragma once

// ninfer::ops::detail - private launch prototype for loop_message_blend.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void loop_message_blend_launch(const Tensor& dest, Tensor& message, const Tensor& down,
                               const Tensor& gain, const Tensor& forget,
                               const Tensor& norm_weight, float pair_eps, float norm_eps,
                               Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
