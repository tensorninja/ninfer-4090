#pragma once

#include "ninfer/ops/lora.h"

namespace ninfer::ops::detail {
void lora_delta_add_launch(std::span<const Tensor> inputs, const LoraGroup& group,
                           const Tensor& adapter_index, std::span<Tensor* const> destinations,
                           float* temp, cudaStream_t stream);
} // namespace ninfer::ops::detail
