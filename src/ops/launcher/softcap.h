#pragma once

// ninfer::ops::detail - private launch prototype for tanh_softcap.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void tanh_softcap_launch(const Tensor& x, float cap, Tensor& out, cudaStream_t stream);
void scaled_tanh_softcap_launch(const Tensor& x, float multiplier, float cap, Tensor& out,
                                cudaStream_t stream);

} // namespace ninfer::ops::detail
