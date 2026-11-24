#pragma once

// ninfer::ops::detail - private launch prototype for embedding_rmsnorm.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void embedding_rmsnorm_launch(const Tensor& ids, const Tensor& table, const Tensor& weight,
                              float eps, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
