#pragma once

// ninfer::ops - fused gate/up projection followed by SwiGLU.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Returns the transient capacity required by LinearSwiGLU for every T in the inclusive
 * [min_tokens,max_tokens] interval. The QType and dimensions are the fixed implementation profile.
 * Invalid profiles or intervals throw; a legal static-zero route returns zero.
 */
[[nodiscard]] std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype,
                                                                 std::int32_t gate_up_rows,
                                                                 std::int32_t input_rows,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens);

/**
 * Policy-bearing capacity query. Q4/W8 admit A16Only. NVFP4 admits A16Only through T=16 and
 * AllowA4 for every positive T. AllowA4 covers whichever qualified A16 or A4 route the private
 * resolver selects across the requested interval.
 */
[[nodiscard]] std::size_t
linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                       std::int32_t input_rows, LinearPolicy policy,
                                       std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Op: linear_swiglu
 *
 * Math / indexing:
 *   gate_up = Linear(x, gate_up_weight); M=gate_up_rows/2;
 *   ideal[i,t] = SiLU(gate_up[i,t]) * gate_up[M+i,t].
 *
 * Logical shapes / supported domain:
 *   T may be any positive value. The registered RowSplit profiles are:
 *   - Q4G64_F16S weight [34816,5120], x [5120,T], out [17408,T];
 *   - W8G32_F16S weight [12288,2048], x [2048,T], out [6144,T];
 *   - NVFP4 BlockScaleK16M128x4 weight [34816,5120], x [5120,T], out [17408,T].
 *   Inputs and output are contiguous BF16. Q4/W8 scales are FP16; NVFP4 scales are E4M3FN.
 *
 * Numeric:
 *   The oracle exact-decodes the registered weight and evaluates `ideal` naively in FP64 from the
 *   represented inputs. The BF16 output is promoted and compared directly with that result; output
 *   storage rounding belongs to LinearSwiGLU's named activation-compute criterion, not the oracle.
 *   Production routes may fuse or materialize gate/up and may choose their natural accumulator,
 *   staging, and workspace precision; those private choices are not semantic rounding boundaries.
 *
 * Effects:
 *   Writes the full output; x/weight and output must not alias.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_swiglu_workspace_capacity_bytes(),
 *   scoped to the call. W8 and fused NVFP4 A16 require zero bytes; W4A4 routes use caller-owned
 *   activation and, where selected, private projection storage. There is no persistent state side
 *   effect.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream);

/**
 * A16-only convenience form. Q4/W8 retain their complete positive-T domain. NVFP4 is admitted
 * only through T=16; larger NVFP4 extents require the policy-bearing AllowA4 form.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, WorkspaceArena& ws,
                   cudaStream_t stream);

/**
 * Banked low-rank correction of the gate and up projections, for the LoRA form below.
 *
 * `group` carries exactly two sites over the input rows: sites[0] corrects the gate rows and
 * sites[1] the up rows, each with N equal to the output rows. Either may be inactive.
 * `adapter_index` routes the T columns as ops::lora_delta_add does: one entry for the whole call,
 * one per column, or one per equal run of columns, and a negative entry leaves its columns
 * uncorrected.
 */
struct LinearSwiGluLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Returns the transient capacity of the LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 * Only the Q4 profile has a LoRA form; its policies and routes are those of the uncorrected form.
 */
[[nodiscard]] std::size_t linear_swiglu_lora_workspace_capacity_bytes(
    QType qtype, std::int32_t gate_up_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t lora_rank, std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Op: linear_swiglu, LoRA form
 *
 * Math / indexing:
 *   gate_up = Linear(x, gate_up_weight); M = gate_up_rows/2; r = group.rank;
 *   a = adapter_index[t / (T / adapter_index.ne[0])];
 *   g[i,t] = gate_up[i,t]   + B_0[a][i,:r] * (A_0[a][:r,:] * x[:,t])   when a >= 0;
 *   u[i,t] = gate_up[M+i,t] + B_1[a][i,:r] * (A_1[a][:r,:] * x[:,t])   when a >= 0;
 *   ideal[i,t] = SiLU(g[i,t]) * u[i,t].
 *
 * Logical shapes / supported domain:
 *   The Q4G64_F16S RowSplit [34816,5120] profile of the uncorrected form, any positive T, under
 *   A16Only or AllowA8 with the same route catalog. Factors are the banked BF16 planes of
 *   ops::LoraGroup with K=5120 and N=17408. W8 and NVFP4 have no LoRA form.
 *
 * Numeric:
 *   The oracle exact-decodes the weight and the factors and evaluates `ideal` naively in FP64 from
 *   the represented BF16 x. The correction always reads that BF16 x: under AllowA8 only the base
 *   projection sees the group-64 quantized activation, and the A8 criterion covers the call.
 *   Production routes add the correction to their FP32 gate and up before the product; A x is a
 *   private FP32 intermediate. The expansion is route-dependent: the decode GEMV adds an FP32 dot,
 *   the tensor-core routes a BF16 MMA over the shrink split into BF16 hi and lo halves, either
 *   seeded before the K loop or added after the split-K fold. That is accepted reassociation;
 *   every route is held to the oracle criterion, and routes need not agree bit for bit.
 *   A column whose adapter index is negative, and every column of a call whose two sites are
 *   inactive, is bit-identical to the uncorrected form; so is an element whose computed correction
 *   is exactly zero, as zero factors give. A correction that is zero only mathematically, with
 *   nonzero factors whose products cancel, may round to a small nonzero value and is held to the
 *   criterion, not to bit-identity.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup); admission rejects any
 *   other. A warp tile whose columns route to different adapters evaluates each adapter's B over
 *   the whole tile with the other columns' shrink operands zeroed, so a non-finite B entry would
 *   reach base-only columns as 0 * Inf = NaN.
 *
 * Effects:
 *   Writes the full output. x, out, the factors, the selectors and live workspace must not overlap.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_swiglu_lora_workspace_capacity_bytes(),
 *   scoped to the call. The Op holds no persistent state.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, const LinearSwiGluLora& lora,
                   Tensor& out, LinearPolicy policy, WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops
