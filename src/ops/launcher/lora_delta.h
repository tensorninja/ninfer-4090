#pragma once

#include "ninfer/ops/lora.h"

namespace ninfer::ops::detail {
void lora_delta_add_launch(std::span<const Tensor> inputs, const LoraGroup& group,
                           const Tensor& adapter_index, std::span<Tensor* const> destinations,
                           float* temp, cudaStream_t stream);

// The shrink half of lora_delta_add alone. For every active site s and every column t whose
// adapter index a is non-negative, writes the FP32 temp[t][s][0..group.rank) = A_s[a][:rank, :]
// x[:, t]. Entries of an inactive site or an unselected column are not written. `temp` holds
// T * group.site_count * group.rank floats. A column's values do not depend on T or on the other
// columns of the call.
void lora_shrink_launch(std::span<const Tensor> inputs, const LoraGroup& group,
                        const Tensor& adapter_index, float* temp, cudaStream_t stream);
} // namespace ninfer::ops::detail
