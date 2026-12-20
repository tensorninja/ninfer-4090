#pragma once

// ninfer::ops::detail - private launch prototype for sample() on SamplerCandidates::Top64.

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void sample_top64_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream);

[[nodiscard]] std::size_t sampling_top64_workspace_bytes(std::int32_t token_domain,
                                                         std::int32_t columns);

} // namespace ninfer::ops::detail
