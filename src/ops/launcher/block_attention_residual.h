#pragma once

// ninfer::ops::detail - private launch prototype for block_attention_residual.

#include "ninfer/ops/block_attention_residual.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops::detail {

void block_attention_residual_launch(std::span<const BlockAttentionResidualRead> reads, float eps,
                                     float norm_eps, cudaStream_t stream);

} // namespace ninfer::ops::detail
