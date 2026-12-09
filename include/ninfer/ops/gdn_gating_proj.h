#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// The geometry is the fixed implementation profile. Each query covers every T in the inclusive
// interval; invalid profiles or intervals throw.
[[nodiscard]] std::size_t gdn_gating_proj_workspace_capacity_bytes(std::int32_t heads,
                                                                   std::int32_t input_rows,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

// Transient capacity for the corresponding pre-normalized control Op. The query follows the same
// interval rules and does not make the optimized route part of the semantic API.
[[nodiscard]] std::size_t gdn_norm_gating_proj_workspace_capacity_bytes(std::int32_t heads,
                                                                        std::int32_t input_rows,
                                                                        std::int32_t min_tokens,
                                                                        std::int32_t max_tokens);

/**
 * Fuses two BF16 projections with Gated DeltaNet gate preparation. For each h,t:
 *
 *   a[h,t]    = sum_k a_weight[h,k] * x[k,t]
 *   b[h,t]    = sum_k b_weight[h,k] * x[k,t]
 *   g[h,t]    = -exp(A_log[h]) * softplus(a[h,t] + dt_bias[h])
 *   beta[h,t] = sigmoid(b[h,t]).
 *
 * `x` is contiguous BF16 [5120,T]; both weights are contiguous BF16_CTRL [48,5120]; A_log and
 * dt_bias are contiguous FP32 [48]; g and beta are distinct contiguous FP32 [48,T]. The numerical
 * contract accepts every positive T. The oracle evaluates the logical formula naively in FP64
 * from the represented inputs. Projection staging, accumulator precision, and any private
 * materialization are implementation choices. The FP32 outputs are promoted and compared directly
 * with that oracle under the Op's named criterion. All inputs and outputs are non-overlapping.
 * `ws` provides the transient capacity reported above and is scoped to the call; there is no
 * persistent state side effect.
 */
void gdn_gating_proj(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                     const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g,
                     Tensor& beta, cudaStream_t stream);

/**
 * Qwen3.6-35B-A3B exact storage domain. `ab_weight` is one contiguous BF16_CTRL [64,2048]
 * parent whose rows [0,32) and [32,64) are A and B. The implementation consumes those halves
 * as zero-copy views and produces FP32 g/beta [32,T] under the same logical formula and oracle.
 * All other effects and non-overlap requirements match the two-weight form.
 */
void gdn_gating_proj(const Tensor& x, const Weight& ab_weight, const Tensor& A_log,
                     const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g, Tensor& beta,
                     cudaStream_t stream);

/**
 * Applies the Qwen3.6 GDN input RMSNorm and control projection as one semantic Op:
 *
 *   n[k,t]    = x[k,t] * rsqrt(mean_j(x[j,t]^2) + eps) * (1 + norm_weight[k])
 *   h_ideal[k,t] = n[k,t]
 *   a[r,t]    = sum_k a_weight[r,k] * n[k,t]
 *   b[r,t]    = sum_k b_weight[r,k] * n[k,t]
 *   g[r,t]    = -exp(A_log[r]) * softplus(a[r,t] + dt_bias[r])
 *   beta[r,t] = sigmoid(b[r,t]).
 *
 * `h` is the explicit BF16 output consumed by the other GDN projections. Its BF16 values are
 * promoted and compared directly with `h_ideal`; final storage rounding is not reproduced inside
 * the oracle. The control branch is evaluated directly from `n` and is not required to round
 * through h. Private tensor-core operand staging remains an implementation choice. The tensor and
 * weight domains otherwise match the two-weight gdn_gating_proj form. The implementation may fuse
 * or compose its internal kernels for any positive T; that route is not observable at this
 * boundary.
 */
void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& a_weight, const Weight& b_weight, const Tensor& A_log,
                          const Tensor& dt_bias, WorkspaceArena& ws, Tensor& h, Tensor& g,
                          Tensor& beta, cudaStream_t stream);

/** Qwen3.6-35B-A3B contiguous-parent storage form of gdn_norm_gating_proj. */
void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& ab_weight, const Tensor& A_log, const Tensor& dt_bias,
                          WorkspaceArena& ws, Tensor& h, Tensor& g, Tensor& beta,
                          cudaStream_t stream);

/**
 * Banked low-rank correction of the two control projections, for the LoRA forms below.
 *
 * `group` carries exactly two sites over the Op's input with N equal to its head count (K=5120,
 * N=48 for the Qwen3.8-27B norm form; K=2048, N=32 for the contiguous-parent form): sites[0]
 * corrects `a` and sites[1] corrects `b`; each reads its own A plane, and either may be inactive.
 * `adapter_index` routes the T columns as ops::lora_delta_add does: one entry for the whole call,
 * or one per equal run of columns, and a negative entry leaves its columns uncorrected.
 */
struct GdnGatingLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Returns the transient capacity of the contiguous-parent LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 * Only the 32-head, 2048-row geometry has this form.
 */
[[nodiscard]] std::size_t gdn_gating_proj_lora_workspace_capacity_bytes(std::int32_t heads,
                                                                        std::int32_t input_rows,
                                                                        std::int32_t lora_rank,
                                                                        std::int32_t min_tokens,
                                                                        std::int32_t max_tokens);

/**
 * Op: gdn_gating_proj, contiguous-parent LoRA form (Qwen4-35B-A3B)
 *
 * Math / indexing:
 *   a and b as in the contiguous-parent form, read from x; R = group.rank;
 *   s = adapter_index[t / (T / adapter_index.ne[0])];
 *   a'[j,t]   = a[j,t] + B_0[s][j,:R] * (A_0[s][:R,:] * x[:,t])
 *   b'[j,t]   = b[j,t] + B_1[s][j,:R] * (A_1[s][:R,:] * x[:,t])
 *   g[j,t]    = -exp(A_log[j]) * softplus(a'[j,t] + dt_bias[j])
 *   beta[j,t] = sigmoid(b'[j,t])
 *   when s >= 0, and the uncorrected values otherwise.
 *
 * Logical shapes / supported domain:
 *   The contiguous-parent form (x BF16 [2048,T], ab_weight BF16_CTRL [64,2048], FP32 [32] A_log
 *   and dt_bias, FP32 [32,T] g and beta), any positive T, with the same route catalog. Factors are
 *   the banked BF16 planes of ops::LoraGroup with K=2048, N=32 and a registered rank.
 *
 * Numeric:
 *   The oracle evaluates the formula naively in FP64 from the represented inputs and the exact
 *   BF16 factors. Every route adds the correction - an FP32 dot of the stored BF16 B row with a
 *   private FP32 shrink A x - to the FP32 projection after its split-K fold and before the
 *   activations. A column whose adapter index is negative, an output whose site is inactive, every
 *   column of a call with no active site, and an element whose computed correction is exactly zero
 *   are bit-identical to the uncorrected form.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup).
 *
 * Effects:
 *   Writes g and beta. x, g, beta, the factors, the selectors and live workspace must not overlap.
 *
 * Workspace:
 *   Caller-owned transient storage reported by gdn_gating_proj_lora_workspace_capacity_bytes(),
 *   scoped to the call. The Op holds no persistent state.
 */
void gdn_gating_proj(const Tensor& x, const Weight& ab_weight, const GdnGatingLora& lora,
                     const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g,
                     Tensor& beta, cudaStream_t stream);

/**
 * Returns the transient capacity of the norm LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 * Only the Qwen3.8-27B geometry (48 heads, 5120 input rows) has this form.
 */
[[nodiscard]] std::size_t
gdn_norm_gating_proj_lora_workspace_capacity_bytes(std::int32_t heads, std::int32_t input_rows,
                                                   std::int32_t lora_rank, std::int32_t min_tokens,
                                                   std::int32_t max_tokens);

/**
 * Op: gdn_norm_gating_proj, LoRA form
 *
 * Math / indexing:
 *   n, h_ideal, a and b as in the uncorrected two-weight form; R = group.rank;
 *   s = adapter_index[t / (T / adapter_index.ne[0])];
 *   a'[j,t]   = a[j,t] + B_0[s][j,:R] * (A_0[s][:R,:] * n[:,t])
 *   b'[j,t]   = b[j,t] + B_1[s][j,:R] * (A_1[s][:R,:] * n[:,t])
 *   g[j,t]    = -exp(A_log[j]) * softplus(a'[j,t] + dt_bias[j])
 *   beta[j,t] = sigmoid(b'[j,t])
 *   when s >= 0, and the uncorrected values otherwise.
 *
 * Logical shapes / supported domain:
 *   The Qwen3.8-27B two-weight form of gdn_norm_gating_proj, any positive T, with the same route
 *   catalog. Factors are the banked BF16 planes of ops::LoraGroup with K=5120 and N=48 and a
 *   registered rank. The 27B norm route is the composed RMSNorm plus control projection at every
 *   T, so the correction adds only the shrink between them. The contiguous-parent norm overload
 *   has no LoRA form because its only caller, the Qwen3.6-35B-A3B package, serves no adapters.
 *
 * Numeric:
 *   The oracle evaluates the formula naively in FP64 from the represented inputs and the exact
 *   BF16 factors, with the correction read from the ideal normalized n. Every route evaluates the
 *   control projection and the correction from the BF16 h it stores; the correction is an FP32
 *   dot of the stored BF16 B row with an FP32 shrink A h, added to the FP32 projection (after the
 *   split-K fold where there is one) before the activations. The shrink is a private FP32
 *   intermediate. h is the uncorrected form's h. A column whose adapter index is negative, an
 *   output whose site is inactive, every column of a call with no active site, and an element
 *   whose computed correction is exactly zero are bit-identical to the uncorrected form.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup).
 *
 * Effects:
 *   Writes h, g and beta. x, h, g, beta, the factors, the selectors and live workspace must not
 *   overlap.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   gdn_norm_gating_proj_lora_workspace_capacity_bytes(), scoped to the call. The Op holds no
 *   persistent state.
 */
void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& a_weight, const Weight& b_weight, const GdnGatingLora& lora,
                          const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws, Tensor& h,
                          Tensor& g, Tensor& beta, cudaStream_t stream);

} // namespace ninfer::ops
