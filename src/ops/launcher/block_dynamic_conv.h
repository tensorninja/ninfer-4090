#pragma once

// ninfer::ops::detail - private launch prototype for block_dynamic_conv.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void block_dynamic_conv_launch(const Tensor& x, const Tensor& coefficients, const Tensor& base,
                               std::int32_t block, bool accumulate, Tensor& out,
                               cudaStream_t stream);

} // namespace ninfer::ops::detail
