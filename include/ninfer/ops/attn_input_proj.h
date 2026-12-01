#pragma once

#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

struct AttnProjection {
    const Weight& weight;
    Tensor& out;
};

/** Direct contiguous BF16_CTRL projections, with no concatenation or padding. For each
 * positive T, q/r/gate/sink = W * qx, k = Wk * kx, v = Wv * vx. The three contiguous
 * BF16 [2304,T] inputs may coincide. Each result is independently contiguous BF16 [N,T],
 * N = 3072/1024/1024/384/3072/24 in argument order. Each weight is row-major [N,2304].
 * Outputs must not overlap one another or an input/weight. All pointers are 16-byte aligned.
 * No workspace, state, norm, gate activation or convolution. Linear A16 numerical criterion.
 */
void attn_input_proj(const Tensor& qx, const Tensor& kx, const Tensor& vx, AttnProjection q,
                     AttnProjection k, AttnProjection v, AttnProjection r, AttnProjection gate,
                     AttnProjection sink, cudaStream_t stream);

/** As above, also produces contiguous BF16 [32,T] ktaps = Wkt * kx and vtaps = Wvt * vx. */
void attn_input_proj(const Tensor& qx, const Tensor& kx, const Tensor& vx, AttnProjection q,
                     AttnProjection k, AttnProjection v, AttnProjection r, AttnProjection gate,
                     AttnProjection sink, AttnProjection ktaps, AttnProjection vtaps,
                     cudaStream_t stream);

/**
 * Computes four independent linear projections for each token:
 *
 *   q[:,t]    = linear(x[:,t], query_key_weight[0:6144,:])
 *   k[:,t]    = linear(x[:,t], query_key_weight[6144:7168,:])
 *   gate[:,t] = linear(x[:,t], gate_value_weight[0:6144,:])
 *   v[:,t]    = linear(x[:,t], gate_value_weight[6144:7168,:]).
 *
 * All tensors are contiguous BF16. Shapes are x [5120,T], q/gate [6144,T], and k/v [1024,T].
 * T may be any positive value.
 * The two parent weights are RowSplit [7168,5120] with FP16 scales and group size 64:
 * query_key is Q4G64_F16S and gate_value is Q5G64_F16S. The oracle exact-decodes each row and
 * evaluates every projection naively in FP64 from the represented inputs. The BF16 outputs are
 * promoted and compared directly with those ideal values; final output storage rounding belongs
 * to AttnInputProj's named A16 criterion, not the oracle. Production routes choose their private
 * accumulator and staging precision. Inputs and the four outputs must be mutually non-overlapping.
 * Current registered routes require no transient allocation. The Op has no persistent state side
 * effect.
 */
void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     cudaStream_t stream);

/**
 * Returns the caller-owned transient capacity the split Q4/Q5 parents require for every T in the
 * inclusive `[min_tokens,max_tokens]` interval under `policy`. A16Only requires none; AllowA8
 * admits the INT8 prefill route, which stages the group-64 quantized activation once per call and
 * shares it across the four projections.
 */
[[nodiscard]] std::size_t attn_input_proj_workspace_capacity_bytes(std::int32_t input_rows,
                                                                   LinearPolicy policy,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Banked low-rank correction of the four projections, for the split-parent LoRA form below.
 *
 * `group` carries exactly four sites over the 5120 input rows: sites[0] corrects q (N=6144),
 * sites[1] gate (N=6144), sites[2] k (N=1024) and sites[3] v (N=1024). Any may be inactive. The
 * active query and gate sites read one A plane (the checkpoint's shared q_proj lora_a), so the
 * form computes their shrink once; two different A planes there are rejected. `adapter_index`
 * routes the T columns as ops::lora_delta_add does, a negative entry leaving its columns
 * uncorrected.
 */
struct AttnInputLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Returns the transient capacity of the split-parent LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 */
[[nodiscard]] std::size_t attn_input_proj_lora_workspace_capacity_bytes(std::int32_t input_rows,
                                                                        LinearPolicy policy,
                                                                        std::int32_t lora_rank,
                                                                        std::int32_t min_tokens,
                                                                        std::int32_t max_tokens);

/**
 * Op: attn_input_proj, split-parent LoRA form
 *
 * Math / indexing:
 *   r = group.rank; a = adapter_index[t / (T / adapter_index.ne[0])];
 *   each output o of q, gate, k, v with site s:
 *   ideal_o[:,t] = linear(x[:,t], parent rows of o) + B_s[a][:,:r] * (A_s[a][:r,:] * x[:,t])
 *   when a >= 0 and s is active, and the uncorrected projection otherwise.
 *
 * Domain:
 *   The Q4/Q5 split parents and tensors of the uncorrected split form, any positive T, under
 *   A16Only or AllowA8 with the same route catalog. Single-parent forms have no LoRA form.
 *
 * Numeric:
 *   The oracle exact-decodes both parents and the factors and evaluates `ideal` naively in FP64
 *   from the represented BF16 x. The correction always reads that BF16 x: under AllowA8 only the
 *   base projection sees the group-64 quantized activation, and the A8 criterion covers the call.
 *   Every route adds the correction to its FP32 projection before the BF16 store, as a BF16 MMA
 *   over the FP32 shrink split into BF16 hi and lo halves, seeded before the K loop or added after
 *   the phase fold. That is accepted reassociation; every route is held to the oracle criterion.
 *   A column whose adapter index is negative, an output whose site is inactive, and every column
 *   of a call with no active site are bit-identical to the uncorrected form; so is an element
 *   whose computed correction is exactly zero.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup).
 *
 * Effects and workspace:
 *   As the uncorrected split form, with the transient capacity reported by
 *   attn_input_proj_lora_workspace_capacity_bytes(). The factors, the selectors and live workspace
 *   must not overlap any output.
 */
void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, const AttnInputLora& lora, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Computes the single-parent Q/K/output-gate/V projection.
 *
 * The parent stores rows in physical order query, key, output gate, value while the public output
 * argument order is q, gate, k, v. Every route writes the four independently contiguous final
 * allocations directly; no packed parent output is materialized. The NVFP4 A4 profile may use
 * caller-owned transient storage for its private quantized activation.
 *
 * Registered parent forms are:
 *
 * - W8G32_F16S RowSplit `[9216,2048]`, with row counts `[4096,512,4096,512]`. `x` is
 *   BF16 `[2048,T]`, q/gate are BF16 `[4096,T]`, and k/v are BF16 `[512,T]`.
 * - BF16_CTRL Contiguous `[14336,5120]`, with row counts `[6144,1024,6144,1024]`. `x` is
 *   BF16 `[5120,T]`, q/gate are BF16 `[6144,T]`, and k/v are BF16 `[1024,T]`.
 * - NVFP4 BlockScaleK16M128x4 `[14336,5120]`, with the same logical row and tensor shapes as
 *   BF16_CTRL.
 *
 * `T` is the positive token extent of the Op contract. BF16_CTRL and W8G32_F16S admit only
 * LinearPolicy::A16Only. NVFP4 admits A16Only and AllowA4; AllowA4 permits the private resolver to
 * select either a qualified A16 route or activation quantization to NVFP4 at every positive T.
 *
 * The oracle evaluates every projection independently with naive FP64 accumulation from the
 * logical values represented by the persistent weight and BF16 activation. The final four BF16
 * stores belong to the Op's criterion for the selected activation-compute path.
 *
 * `workspace` is caller-owned call-scoped transient storage sized by
 * attn_input_proj_workspace_capacity_bytes(). It must not overlap the input, parent weight, or any
 * output. The Op does not allocate device memory internally.
 */
[[nodiscard]] std::size_t
attn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                         std::int32_t input_rows, LinearPolicy policy,
                                         std::int32_t min_tokens, std::int32_t max_tokens);

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Applies the A16-only single-parent Q/K/output-gate/V projection without transient workspace.
 */
void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream);

/**
 * Qwen3.8 companion W8 specialization. The W8G32_F16S RowSplit parent has shape [6144,2048]
 * and stored row order [query 4096, key 1024, value 1024]. `x` is contiguous BF16 [2048,T],
 * q is contiguous BF16 [4096,T], and k/v are contiguous BF16 [1024,T]. Every route writes
 * the three independent final allocations directly; no parent output or transient workspace
 * is materialized. T may be any positive value. Q and K remain raw projection outputs: this
 * Op does not normalize or rotate either tensor.
 */
void attn_input_proj(const Tensor& x, const Weight& query_key_value_weight, Tensor& q, Tensor& k,
                     Tensor& v, cudaStream_t stream);

} // namespace ninfer::ops
