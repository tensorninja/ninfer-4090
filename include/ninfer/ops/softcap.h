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

/**
 * Op: scaled tanh soft cap of a BF16 logit head (Muse Glimmer's output multiplier and cap)
 *
 * Math:
 *   out[i,j] = cap * tanh(float(x[i,j]) * multiplier / cap).
 *
 * Logical shapes:
 *   x contiguous BF16 [N,B] and out contiguous FP32 [N,B].
 *
 * Supported domain:
 *   cap > 0, finite multiplier, N >= 1, B >= 1, x and out disjoint.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the stored BF16 values; FP32 output rounding and
 *   the FP32 tanh belong to the criterion. The FP32 output is the sampler's and log-probability
 *   Op's input, so it carries no further BF16 rounding.
 *
 * Effects: writes all of out. Workspace: none. Execution: one launch on `stream`; capturable.
 */
void scaled_tanh_softcap(const Tensor& x, float multiplier, float cap, Tensor& out,
                         cudaStream_t stream);

} // namespace ninfer::ops
