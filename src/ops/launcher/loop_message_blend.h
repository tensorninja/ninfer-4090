#pragma once

// ninfer::ops::detail - private launch prototype for loop_message_blend.

#include "ninfer/ops/loop_message_blend.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops::detail {

void loop_message_blend_launch(std::span<const LoopMessageBlendStream> streams, float pair_eps,
                               float norm_eps, Tensor& sync, cudaStream_t stream);

} // namespace ninfer::ops::detail
