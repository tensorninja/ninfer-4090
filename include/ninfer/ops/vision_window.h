#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// Raster U8 [1176,P] -> window BF16 [1176,P]. Each column i reads raster
// column order[i] and maps byte v to (v/255 - .5)/.5, rounded once to BF16.
// order is a contiguous I32 [P] permutation. All buffers are disjoint and contiguous.
void vision_window_gather(const Tensor& patches, const Tensor& order, Tensor& out,
                          cudaStream_t stream);

// Inverse window permutation and 2x2 channel-major shuffle. The caller supplies
// I32 [4,R] indices mapping (2*dy+dx, merged raster row) to window column.
// For BF16 x[1536,4*R], out[4*d+i,r] = x[d,indices[i,r]] bit-for-bit.
// All buffers are disjoint and contiguous, x and out aligned to 8 bytes.
void vision_window_shuffle(const Tensor& x, const Tensor& indices, Tensor& out,
                           cudaStream_t stream);

} // namespace ninfer::ops
