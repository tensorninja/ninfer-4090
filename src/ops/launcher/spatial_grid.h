#pragma once
#include "ninfer/ops/spatial_grid.h"

namespace ninfer::ops::detail {
void position_launch(const Tensor&, const Tensor&, const Tensor&, int, int, Tensor&, cudaStream_t);
void raster_rope_launch(Tensor&, Tensor&, int, int, cudaStream_t);
void merge_launch(const Tensor&, int, int, Tensor&, cudaStream_t);
void layer_scale_launch(const Tensor&, const Tensor&, Tensor&, cudaStream_t);
} // namespace ninfer::ops::detail
