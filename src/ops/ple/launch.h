#pragma once

#include "ninfer/ops/ple.h"

namespace ninfer::ops::detail {
void launch_hash(const Tensor&, const Tensor&, Tensor&, const NgramHashParameters&, Tensor&,
                 cudaStream_t);
void launch_hash_segmented(const Tensor&, const Tensor&, const Tensor&, const NgramHashParameters&,
                           Tensor&, cudaStream_t);
void launch_lookup(const PleRowTable&, const Tensor&, Tensor&, cudaStream_t);
void launch_mix(Tensor&, const Tensor&, const Tensor&, const PleMixWeights&, const Tensor&,
                const Tensor&, void* normalized, float* gates, bool update, cudaStream_t);
void launch_commit(const Tensor& normalized, const Tensor& commits, Tensor& history, cudaStream_t);
} // namespace ninfer::ops::detail
