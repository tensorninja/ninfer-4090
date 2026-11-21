#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: embedding gather followed by a weighted RMSNorm
 *
 * Math:
 *   e[d,t]   = table[d, ids[t]],
 *   out[d,t] = weight[d] * e[d,t] / sqrt(mean_d(e[d,t]^2) + eps).
 *
 * Logical shapes:
 *   ids I32 [T] (T any positive value), table BF16 [D,V] (row ids[t] is the contiguous D values of
 *   token ids[t]), weight BF16 [D], out BF16 [D,T].
 *
 * Supported domain:
 *   D a multiple of 256 with D <= 8192, every id in [0,V). `table.data` is either device memory or
 *   mapped pinned host memory addressable from the device (a zero-copy table); the Op reads only
 *   the selected rows and does not distinguish the two. All tensors contiguous and 16-byte aligned.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the BF16 table and weight values; output storage
 *   rounding belongs to the numerical criterion. Reduction order and precision are private.
 *
 * Effects:
 *   Writes all of out; ids, table and weight are read-only; out overlaps none of them.
 *
 * Workspace: none.
 * Execution: one launch on `stream`; capturable (a mapped host table stays mapped while captured
 *   graphs that read it exist).
 */
void embedding_rmsnorm(const Tensor& ids, const Tensor& table, const Tensor& weight, float eps,
                       Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
