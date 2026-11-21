#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: tanh soft cap
 *
 * Math:
 *   out[i,j] = cap * tanh(x[i,j] / cap).
 *
 * Logical shapes:
 *   x and out FP32 [N,B]. Each of the B columns is contiguous; the column stride nb[1] is
 *   arbitrary (a multiple of 4 bytes, >= 4N), so a caller can cap only the first N rows of a padded
 *   [physical_rows,B] logit matrix (for example the real-token domain of an unembedding).
 *
 * Supported domain:
 *   FP32, cap > 0, N >= 1, B >= 1. x and out are the same storage (in place) or disjoint.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64; FP32 output storage rounding and the FP32 tanh
 *   implementation belong to the numerical criterion. Rows outside [0,N) are not touched.
 *
 * Effects: writes out[0:N, 0:B] only.
 * Workspace: none.
 * Execution: one launch on `stream`; capturable.
 */
void tanh_softcap(const Tensor& x, float cap, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
