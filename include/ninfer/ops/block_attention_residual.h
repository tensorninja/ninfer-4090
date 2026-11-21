#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>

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
 *   Without norm weights the Op returns mix. With norm_weights it returns the following RMSNorm,
 *     out[:,t,q] = norm_weights[q] * mix[:,t,q] / sqrt(mean_d(mix[d,t,q]^2) + norm_eps).
 *
 * Logical shapes:
 *   D hidden size, T tokens (any positive value), N completed blocks, Q queries.
 *   blocks [D,T,N] (each block slab is a contiguous [D,T]; the slab stride nb[2] may exceed
 *   D*T*2 bytes so the caller can view a stack buffer of larger token capacity), last and addend
 *   [D,T], queries [D,Q], norm_weights empty or Q tensors [D] (separate checkpoint tensors, for
 *   example a global layer's q/k/v_input_norm; entries may repeat one tensor), out [D,T,Q] (each
 *   query slab is a contiguous [D,T]; the slab stride nb[2] may exceed one slab so out can be a
 *   view of a buffer of larger token capacity).
 *
 * Supported domain:
 *   D a multiple of 256 with D <= 8192; 0 <= N <= 7; 1 <= Q <= 4. blocks, last, addend and
 *   norm_weights are BF16; queries are FP32 (raw values, the 1/sqrt(D) scale is applied by the
 *   Op). out is BF16 with norm weights and FP32 without. An absent addend is an empty Tensor
 *   (data == nullptr). N == 0 is legal (a single source). eps > 0 and norm_eps >= 0; norm_eps is
 *   read only with norm weights. Every model read uses eps = rms_norm_eps = 1e-6, including the
 *   loop message and prelude-destination reads (they have no norm weight; the 0.0 vLLM passes
 *   there is its unread norm_eps). Every tensor is 16-byte aligned. Sources are always
 *   RMS-normalized (the registered configuration has attn_res_normalize_values = true).
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the represented inputs; last+addend is the exact
 *   sum of the two BF16 values. Softmax has no sink and no mask. The output storage rounding (BF16
 *   or FP32) belongs to the numerical criterion. Accumulation precision, association and the
 *   exponential implementation are private; one fixed per-token evaluation makes a token's output
 *   bits independent of T and of its column.
 *
 * Grouped form:
 *   One call evaluates 1 to kBlockAttentionResidualMaxReads independent reads, each with its own
 *   blocks, last, addend, queries, norm_weights and out, and the shared D, T, eps and norm_eps.
 *   Every read is exactly the single read above: its output bits do not depend on the other reads
 *   of the call. The decode loop uses it to issue the attention and message reads of a controlled
 *   visit together.
 *
 * Effects:
 *   Writes the Q [D,T] slabs of every read's out (nothing between them). Inputs are read-only and
 *   may alias each other within and across reads (last may be a slab of the same stack buffer as
 *   blocks); an out must not overlap any input or another read's out.
 *
 * Workspace: none.
 * Execution: one launch on `stream` for the whole group; capturable.
 */
inline constexpr int kBlockAttentionResidualMaxReads = 3;

struct BlockAttentionResidualRead {
    Tensor blocks;                        // [D,T,N], or empty for N = 0
    Tensor last;                          // [D,T]
    Tensor addend;                        // [D,T], or empty
    Tensor queries;                       // [D,Q]
    std::span<const Tensor> norm_weights; // empty or Q tensors [D]
    Tensor out;                           // [D,T,Q]
};

void block_attention_residual(std::span<const BlockAttentionResidualRead> reads, float eps,
                              float norm_eps, cudaStream_t stream);

// One read.
void block_attention_residual(const Tensor& blocks, const Tensor& last, const Tensor& addend,
                              const Tensor& queries, std::span<const Tensor> norm_weights,
                              float eps, float norm_eps, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
