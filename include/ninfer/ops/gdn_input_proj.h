#pragma once

// ninfer::ops - fused GDN Q/K/V/Z input projections.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Op: gdn_input_proj
 *
 * Math / indexing:
 *   qkv[:,t] = concat(qk_weight * x[:,t], value_z_weight[0:6144,:] * x[:,t])
 *   z[:,t]   = value_z_weight[6144:12288,:] * x[:,t]
 *
 * Logical shapes:
 *   x [5120,T], qk weight/output rows 4096, value/z rows 6144 each, qkv [10240,T],
 *   z [6144,T]. T may be any positive value. x, qkv, and z are contiguous BF16.
 *   qk_weight is Q4G64_F16S RowSplit [4096,5120] and value_z_weight is one
 *   Q5G64_F16S RowSplit parent [12288,5120] in [value,z] row order, both with FP16 scales.
 *
 * Numeric:
 *   The oracle exact-decodes both weight parents and evaluates all four logical projections
 *   naively in FP64 from the represented input. The BF16 qkv and z outputs are promoted and
 *   compared directly with those ideal values; final output storage rounding belongs to
 *   GdnInputProj's named A16 criterion, not the oracle. Production routes may choose their
 *   private precision independently; every registered route writes both final allocations.
 *
 * Effects:
 *   Writes the full qkv and z outputs; inputs and outputs must not alias.
 *
 * Workspace:
 *   No transient bytes are required.
 */
void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, cudaStream_t stream);

/**
 * Returns the caller-owned transient capacity the split Q4/Q5 parents require for every T in the
 * inclusive `[min_tokens,max_tokens]` interval under `policy`. A16Only requires none; AllowA8
 * admits the INT8 prefill route, which stages the group-64 quantized activation once per call and
 * shares it across the three projections.
 */
[[nodiscard]] std::size_t gdn_input_proj_workspace_capacity_bytes(std::int32_t input_rows,
                                                                  LinearPolicy policy,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens);

void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, LinearPolicy policy, WorkspaceArena& workspace,
                    cudaStream_t stream);

/**
 * Single-parent GDN projection. Registered parent forms are:
 *
 * - W8G32_F16S RowSplit [12288,2048], with stored row counts [2048,2048,4096,4096];
 * - NVFP4 BlockScaleK16M128x4 [16384,5120], with stored row counts [2048,2048,6144,6144].
 *
 * The first three ranges are written contiguously to qkv and the final range is written to z.
 * W8 admits A16 only. NVFP4 admits A16Only and AllowA4; AllowA4 permits private activation
 * quantization at every positive T. Every route writes the two
 * independent final allocations directly. The complete projection is evaluated against the same
 * exact-decode/naive-FP64 oracle; activation quantization and the production reduction profile are
 * private effects covered by the selected criterion. x, qkv, and z must be pairwise
 * non-overlapping.
 *
 * The policy-bearing form uses caller-owned call-scoped transient storage sized by
 * gdn_input_proj_workspace_capacity_bytes(). A16 requires zero bytes. The convenience overload
 * selects A16Only and requires no transient workspace.
 */
[[nodiscard]] std::size_t
gdn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                        std::int32_t input_rows, LinearPolicy policy,
                                        std::int32_t min_tokens, std::int32_t max_tokens);

void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Applies the A16-only single-parent GDN projection without transient workspace.
 */
void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    cudaStream_t stream);

/**
 * Returns the transient capacity required by the registered two-parent Q4/Q5 or single-parent W8
 * snapshot profile. `batch_size` is exact and the query covers every W in the inclusive width
 * interval. B=1 Q4/Q5 always composes the projection with the shared conv kernel through one BF16
 * [C,W] projected plane; B=1 W8 fuses the projection epilogue up to W=16 and composes above.
 * B=2..8 uses aggregate projection plus one BF16 [C,B*W] projected plane. The query throws for an
 * unregistered row profile or unsupported B/W domain.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Returns the transient capacity for the [16384,5120] NVFP4 snapshot profile. `batch_size` is exact
 * and the query covers every W in the inclusive width interval. B=1 preserves the existing fused
 * snapshot resolver. B=2..8 covers aggregate gdn_input_proj workspace plus one projected BF16
 * plane.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Op: gdn_input_proj_conv_snapshot
 *
 * Math / indexing:
 *   For each row b, let p[:,j,b] be the concatenated q/k/value projection of x[:,j,b], while
 *   z[:,j,b] is the independent z projection. Starting from the BF16 width-three history selected
 *   by initial_state_slots[b], evaluate the width-four depthwise convolution over p, apply SiLU,
 *   and publish its channel ranges to query, key, and value. After valid column j, write the new
 *   width-three history to snapshot_base_slots[b]+j. Z bypasses convolution.
 *
 * Logical shapes:
 *   The 27B registered form has x [5120,W,B], Q4 q/k weight [4096,5120], one Q5 value/z parent
 *   [12288,5120], conv_weight [10240,4], conv_states [10240,3,Slots], query/key [2048,W,B],
 *   value/z [6144,W,B], and I32 selectors [B]. B=1 accepts every positive W; B=2..8 accepts
 *   W=1..16. `valid_columns` is empty for a dense invocation or I32 [B] for a mixed-width batch.
 *   A mixed-width invocation has B>=1 and every valid extent lies in [1,W].
 *
 * Numeric:
 *   The oracle exact-decodes packed weights and evaluates projection, convolution, SiLU, z, and
 *   every snapshot value naively in FP64 from represented inputs. BF16 query/key/value/z and
 *   snapshots are promoted and compared directly with those ideal values; their final storage
 *   rounding belongs to the Op's named A16 criterion, not the oracle. Former unfused projection
 *   tensors are not observable cast boundaries; production routes use their natural private
 *   accumulator and staging precision. This two-parent Q4/Q5 form does not quantize activation;
 *   the single-parent policy-bearing form below defines its own permitted compute profiles.
 *
 * Effects:
 *   Each row writes query/key/value through its valid prefix and exact zero to its invalid tail;
 *   z is projected for all B*W safe input columns. A row writes only its valid destination state
 *   prefix. The caller reserves disjoint complete [base,base+W) intervals, prevents one row from
 *   overwriting another row's initial slot, and may overlap a row's own initial slot with its
 *   destination after that initial history has been loaded. Other slots are unchanged. Newly
 *   projected convolution channels remain private to the call while published snapshots are BF16.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& qk_weight,
                                  const Weight& value_z_weight, const Tensor& conv_weight,
                                  Tensor& conv_states, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Banked low-rank correction of the two-parent Q4/Q5 projections, for the projection, snapshot
 * and record forms that take it.
 *
 * `group` carries exactly two sites over the [5120] input: sites[0] corrects the [10240]
 * concatenated q/k/value channels (qkv, or the projected convolution channels) and sites[1] the
 * [6144] z rows. Either may be inactive. `adapter_index` routes over the T (or B*W aggregate,
 * batch-major) columns: one entry for the whole call, or one per equal run of columns, and a
 * negative entry leaves its columns uncorrected. The math is
 *
 *   qkv[:,t] += B_0[a][:,:r] * (A_0[a][:r,:] * x[:,t])
 *   z[:,t]   += B_1[a][:,:r] * (A_1[a][:r,:] * x[:,t])
 *
 * with r = group.rank. In the snapshot and record forms the correction applies to the projection
 * before the convolution reads it, so the convolution, SiLU, published snapshots or conv_record,
 * and z all carry the corrected values.
 *
 * Numeric:
 *   The oracle exact-decodes both parents and the factors and adds the delta, evaluated naively in
 *   FP64 from the represented BF16 x, to the FP64 projection. The correction always reads that
 *   BF16 x: under AllowA8 only the base projection sees the group-64 quantized activation, and
 *   the A8 criterion covers the call. Every route adds the correction to its FP32 projection
 *   before the BF16 store, as a BF16 MMA over the FP32 shrink split into BF16 hi and lo halves,
 *   seeded before the K loop or added after the phase fold; that is accepted reassociation. A
 *   column whose adapter index is negative, an output whose site is inactive, and every column of
 *   a call with no active site are bit-identical to the uncorrected form; so is an element whose
 *   computed correction is exactly zero.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup).
 */
struct GdnInputLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Returns the transient capacity of the corrected two-parent projection for every T in the
 * inclusive [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call
 * evaluates.
 */
[[nodiscard]] std::size_t gdn_input_proj_lora_workspace_capacity_bytes(std::int32_t input_rows,
                                                                       LinearPolicy policy,
                                                                       std::int32_t lora_rank,
                                                                       std::int32_t min_tokens,
                                                                       std::int32_t max_tokens);

/**
 * gdn_input_proj over the two Q4/Q5 parents with a banked LoRA correction of qkv and z (see
 * GdnInputLora). Shapes, policies and routes are those of the uncorrected policy-bearing form;
 * the transient capacity is gdn_input_proj_lora_workspace_capacity_bytes(). The factors, the
 * selectors and live workspace must not overlap any output.
 */
void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    const GdnInputLora& lora, Tensor& qkv, Tensor& z, LinearPolicy policy,
                    WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Returns the complete transient capacity of the corrected Q4/Q5 snapshot form for an exact
 * `batch_size` and every W in the inclusive width interval, with `lora_rank` the largest leading
 * rank any call evaluates. The domain is that of the uncorrected Q4/Q5 snapshot.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_snapshot_lora_workspace_capacity_bytes(
    std::int32_t lora_rank, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width);

/**
 * gdn_input_proj_conv_snapshot over the two-parent Q4/Q5 projection with a banked LoRA correction
 * of the projected q/k/value channels and z (see GdnInputLora). Shapes, domain, effects and the
 * snapshot contract are those of the uncorrected form; the correction's live workspace must not
 * overlap any operand.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& qk_weight,
                                  const Weight& value_z_weight, const GdnInputLora& lora,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Single-parent form of gdn_input_proj_conv_snapshot. Registered parents are W8G32_F16S RowSplit
 * [12288,2048] and NVFP4 BlockScaleK16M128x4 [16384,5120], both in q/k/value/z row order. W8
 * admits A16Only. For dense B=1, NVFP4 A16Only is registered through W=16 and AllowA4 for every
 * positive W; B>1 uses the aggregate projection policy directly over B*W columns.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, LinearPolicy policy, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Applies the A16-only single-parent form. For NVFP4, dense B=1 is valid through W=16; the batched
 * domain is B=2..8 and W=1..16.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Returns the transient capacity for the registered Q4/Q5 or W8 record-producing profile.
 * `batch_size` is exact, and the inclusive T interval must lie within ReplaySSM's B=1..8,
 * T=2..16 execution domain. These profiles require no transient storage because materialized
 * projection writes directly to caller-owned conv_record.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Returns the transient capacity for the [16384,5120] NVFP4 record-producing profile. A16 and
 * fused small-T routes require no storage. AllowA4 returns only the activation-quantization
 * workspace selected by the corresponding projection route; conv_record is caller-owned.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Op: gdn_input_proj_conv_record
 *
 * For each batch row, evaluates the registered projection, width-four causal convolution, SiLU,
 * and q/k/value/z split from the BF16 history selected by initial_state_slots. It writes the BF16
 * represented projection column consumed by the convolution to conv_record [C,T,B]. Query, key,
 * and value are zero in each row's invalid tail; z is projected for every physical column.
 *
 * The execution domain is B=1..8 and T=2..16. valid_columns is empty for dense input or device
 * I32 [B], with each caller-supplied extent in [1,T]. conv_states is a read-only BF16 [C,3,S]
 * state-pool view, and initial_state_slots contains absolute slots in [0,S). Source state is not
 * modified. Only the valid prefix of conv_record is semantically defined.
 *
 * The two-parent form registers Q4 q/k [4096,5120] and the Q5 value/z parent [12288,5120]. All
 * tensor operands, outputs, conv_record, source state, and live workspace must be disjoint.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& qk_weight,
                                const Weight& value_z_weight, const Tensor& conv_weight,
                                const Tensor& conv_states, const Tensor& valid_columns,
                                const Tensor& initial_state_slots, Tensor& conv_record,
                                Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Returns the complete transient capacity of the corrected Q4/Q5 record form for an exact
 * `batch_size` and every T in the inclusive interval, with `lora_rank` the largest leading rank
 * any call evaluates. The domain is that of the uncorrected Q4/Q5 record form.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_record_lora_workspace_capacity_bytes(
    std::int32_t lora_rank, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width);

/**
 * gdn_input_proj_conv_record over the two-parent Q4/Q5 projection with a banked LoRA correction
 * (see GdnInputLora). conv_record holds the corrected projection the convolution consumed, which
 * is what a replay of the accepted prefix must start from.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& qk_weight,
                                const Weight& value_z_weight, const GdnInputLora& lora,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Single-parent record-producing form. Registered parents are W8G32_F16S [12288,2048] and NVFP4
 * [16384,5120]. W8 admits A16Only. NVFP4 admits A16Only and AllowA4.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, LinearPolicy policy, WorkspaceArena& workspace,
                                cudaStream_t stream);

/** Applies the A16-only single-parent record-producing form. */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
