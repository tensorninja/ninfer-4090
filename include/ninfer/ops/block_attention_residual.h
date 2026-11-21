#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: block attention-residual read (softmax mix of RMS-normalized sources by learned queries)
 *
 * Math:
 *   For every token t, the S=N+1 sources are
 *     x_n[:,t] = blocks[:,t,n]                       for n in [0,N),
 *     x_N[:,t] = last[:,t] (+ addend[:,t] when given),
 *   r_n[t] = 1 / sqrt(mean_d(x_n[d,t]^2) + eps) and x^_n = x_n * r_n (unweighted RMSNorm).
 *   For every query q in [0,Q):
 *     logit[q,n,t] = (sum_d queries[d,q] * x^_n[d,t]) / sqrt(D),
 *     p[q,:,t]     = softmax_n(logit[q,:,t]),
 *     mix[:,t,q]   = sum_n p[q,n,t] * x^_n[:,t].
 *   Without a norm weight the Op returns mix. With norm_weight it returns the following RMSNorm,
 *     out[:,t,q] = norm_weight[:,q] * mix[:,t,q] / sqrt(mean_d(mix[d,t,q]^2) + norm_eps).
 *
 * Logical shapes:
 *   D hidden size, T tokens (any positive value), N completed blocks, Q queries.
 *   blocks [D,T,N] (each block slab is a contiguous [D,T]; the slab stride nb[2] may exceed
 *   D*T*2 bytes so the caller can view a stack buffer of larger token capacity), last and addend
 *   [D,T], queries [D,Q], norm_weight [D,Q], out [D,T,Q].
 *
 * Supported domain:
 *   D a multiple of 256 with D <= 8192; 0 <= N <= 7; 1 <= Q <= 4. blocks, last, addend and
 *   norm_weight are BF16; queries are FP32 (raw values, the 1/sqrt(D) scale is applied by the Op).
 *   out is BF16 with norm_weight and FP32 without. An absent addend or norm_weight is an empty
 *   Tensor (data == nullptr). N == 0 is legal (a single source). eps >= 0 and norm_eps >= 0: the
 *   model's sublayer reads use eps = rms_norm_eps, its loop message and prelude-dest reads use
 *   eps = 0 (a source row of all zeros is then outside the domain). Sources are always
 *   RMS-normalized (the registered configuration has attn_res_normalize_values = true).
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the represented inputs; last+addend is the exact
 *   sum of the two BF16 values. Softmax has no sink and no mask. The output storage rounding (BF16
 *   or FP32) belongs to the numerical criterion. Accumulation precision, association and the
 *   exponential implementation are private.
 *
 * Effects:
 *   Writes all of out. Inputs are read-only and may alias each other (last may be a slab of the
 *   same stack buffer as blocks); out must not overlap any input.
 *
 * Workspace: none.
 * Execution: one launch on `stream`; capturable.
 */
void block_attention_residual(const Tensor& blocks, const Tensor& last, const Tensor& addend,
                              const Tensor& queries, const Tensor& norm_weight, float eps,
                              float norm_eps, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
