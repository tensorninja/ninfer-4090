#pragma once

// ninfer::ops::detail - private launch prototypes for the short_conv family.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct ShortConvLaunch {
    const Tensor* x;
    const Tensor* weight;
    const Tensor* taps; // dynamic only
    std::int32_t head_dim;
    const Tensor* residual;
    const Tensor* addend;
    Tensor* out;
    std::int32_t tokens; // T (sequence) or W (snapshot)
    std::int32_t rows;   // 1 (sequence) or B (snapshot)
    const Tensor* state_in;
    Tensor* state_out;
    Tensor* states;
    const Tensor* valid_columns;
    const Tensor* initial_slots;
    const Tensor* base_slots;
};

void short_conv_sequence_launch(const ShortConvLaunch& launch, bool dynamic, cudaStream_t stream);
void short_conv_snapshot_launch(const ShortConvLaunch& launch, bool dynamic, cudaStream_t stream);

} // namespace ninfer::ops::detail
