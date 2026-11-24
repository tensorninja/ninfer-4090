#pragma once

// ninfer::ops::detail - private launch prototypes for candidate_path.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void top_k_logits_launch(const Tensor& logits, std::int32_t domain, Tensor& partial_value,
                         Tensor& partial_index, Tensor& values, Tensor& indices,
                         cudaStream_t stream);
void candidate_path_select_launch(const Tensor& hidden, const Tensor& weight, const Tensor& values,
                                  const Tensor& indices, const Tensor& anchors,
                                  const Tensor& predecessor, const Tensor& successor,
                                  Tensor& projected, Tensor& path, cudaStream_t stream);

} // namespace ninfer::ops::detail
