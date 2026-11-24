#pragma once

// ninfer::ops::detail - private launch prototypes for the short_conv family.

#include "ninfer/ops/short_conv.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

// Sequence forms: one stream.
struct ShortConvLaunch {
    const Tensor* x;
    const Tensor* weight;
    const Tensor* taps; // dynamic only
    std::int32_t head_dim;
    const Tensor* residual;
    const Tensor* addend;
    Tensor* out;
    const Tensor* state_in;
    Tensor* state_out;
};

void short_conv_sequence_launch(const ShortConvLaunch& launch, bool dynamic, cudaStream_t stream);
void short_conv_snapshot_launch(std::span<const ShortConvSnapshotStream> streams,
                                std::int32_t head_dim, const Tensor& valid_columns,
                                const Tensor& initial_slots, const Tensor& base_slots, bool dynamic,
                                cudaStream_t stream);

void short_conv_segmented_launch(std::span<const ShortConvSnapshotStream> streams,
                                 std::int32_t head_dim, const Tensor& segments, bool dynamic,
                                 cudaStream_t stream);

} // namespace ninfer::ops::detail
