#pragma once

// ninfer::ops - fused residual += W @ x.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Returns the A16-only transient capacity required by LinearAdd for every T in the inclusive
 * [min_tokens,max_tokens] interval. The QType and dimensions are the fixed implementation profile.
 * Invalid profiles or intervals throw; a legal static-zero route returns zero.
 */
[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * Op: linear_add
 *
 * Math / indexing:
 *   ideal[:,t] = residual[:,t] + Linear(x,w)[:,t].
 *
 * Logical shapes:
 *   Contiguous BF16 x [K,T] and residual [N,T]. Registered weights are Q5G64_F16S RowSplit
 *   [5120,17408] or [5120,6144], W8G32_F16S RowSplit [2048,4096] or [2048,6144], and NVFP4
 *   BlockScaleK16M128x4 [5120,6144] or [5120,17408], or BF16_CTRL Contiguous [5120,6144].
 *   T may be any positive value.
 *
 * Numeric:
 *   The oracle reads a registered BF16 weight directly or exact-decodes a registered packed
 *   weight, then evaluates `ideal` naively in FP64 from the represented inputs. The updated BF16
 *   residual is promoted and compared directly with that result; output storage rounding belongs
 *   to LinearAdd's selected A16 or A4 criterion, not the oracle. Production routes may fuse or
 *   materialize the projection and may choose their natural accumulator, activation quantization,
 *   staging, and workspace precision; those private choices are not semantic rounding boundaries.
 *
 * Compute policy:
 *   Q5, W8, and BF16_CTRL admit only A16Only. NVFP4 admits A16Only and AllowA4; AllowA4 permits
 *   the private resolver to select a qualified A16 or A4 route at every positive T.
 *
 * Effects:
 *   Updates the full residual tensor in place; x/weight must not alias residual.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_add_workspace_capacity_bytes(), scoped to
 *   the call. There is no persistent state side effect.
 */
void linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& ws,
                cudaStream_t stream);

void linear_add(const Tensor& x, const Weight& w, Tensor& residual, LinearPolicy policy,
                WorkspaceArena& ws, cudaStream_t stream);

/**
 * Banked low-rank correction of the projection, for the LoRA form below.
 *
 * `group` carries exactly one site over the input rows with N equal to the residual rows; it may
 * be inactive. `adapter_index` routes the T columns as ops::lora_delta_add does: one entry for
 * the whole call, one per column, or one per equal run of columns, and a negative entry leaves
 * its columns uncorrected.
 */
struct LinearAddLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Returns the transient capacity of the LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 * Only the Q5 profiles have a LoRA form; its policies and routes are those of the uncorrected form.
 */
[[nodiscard]] std::size_t linear_add_lora_workspace_capacity_bytes(
    QType qtype, std::int32_t output_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t lora_rank, std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Op: linear_add, LoRA form
 *
 * Math / indexing:
 *   r = group.rank; a = adapter_index[t / (T / adapter_index.ne[0])];
 *   ideal[:,t] = residual[:,t] + Linear(x,w)[:,t] + B[a][:,:r] * (A[a][:r,:] * x[:,t])
 *   when a >= 0, and the uncorrected value otherwise.
 *
 * Logical shapes / supported domain:
 *   The Q5G64_F16S RowSplit [5120,6144] and [5120,17408] profiles of the uncorrected form, any
 *   positive T, under A16Only or AllowA8 with the same route catalog. Factors are the banked
 *   BF16 planes of ops::LoraGroup with K equal to the input rows and N=5120. W8, BF16_CTRL and
 *   NVFP4 have no LoRA form.
 *
 * Numeric:
 *   The oracle exact-decodes the weight and the factors and evaluates `ideal` naively in FP64 from
 *   the represented BF16 x and residual. The correction always reads that BF16 x: under AllowA8
 *   only the base projection sees the group-64 quantized activation, and the A8 criterion covers
 *   the call. Every route adds the correction to its FP32 projection before the residual add and
 *   the BF16 store; A x is a private FP32 intermediate. The expansion is route-dependent: the
 *   decode GEMV adds an FP32 dot, the tensor-core routes a BF16 MMA over the shrink split into
 *   BF16 hi and lo halves, either seeded before the K loop or added after the split-K fold. That
 *   is accepted reassociation; every route is held to the oracle criterion. A column whose adapter
 *   index is negative, and every column of a call whose site is inactive, is bit-identical to the
 *   uncorrected form; so is an element whose computed correction is exactly zero.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup).
 *
 * Effects:
 *   Updates the full residual in place. x, residual, the factors, the selectors and live workspace
 *   must not overlap.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_add_lora_workspace_capacity_bytes(), scoped
 *   to the call. The Op holds no persistent state.
 */
void linear_add(const Tensor& x, const Weight& w, const LinearAddLora& lora, Tensor& residual,
                LinearPolicy policy, WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops
