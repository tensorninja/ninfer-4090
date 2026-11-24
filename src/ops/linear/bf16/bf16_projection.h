#pragma once

#include "core/tensor.h"
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

struct Bf16ProjectionJob {
    const void* x;
    const void* w;
    void* out;
    int rows;
    const void* bias = nullptr;
};

struct Bf16ProjectionGroup {
    Bf16ProjectionJob jobs[8];
};

void launch_bf16_projections(Bf16ProjectionGroup group, int count, int tokens, int k, bool fp32,
                             cudaStream_t stream);
void bf16_direct_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
