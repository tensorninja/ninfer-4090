#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

struct SparseMoeWeights {
    Weight router_shared_gate;
    Weight routed_gate_up;
    Weight routed_down;
    Weight shared_gate_up;
    Weight shared_down;
};

enum class SparseMoeEpilogue : std::uint8_t {
    AddResidual, ///< destination = BF16(destination + moe(x))
    Write,       ///< destination = BF16(moe(x)); the incoming destination is never read
};

/**
 * Returns the transient capacity required by SparseMoe for every T in the inclusive
 * [min_tokens,max_tokens] interval. The routed QTypes are the fixed implementation profile.
 * Invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up,
                                                              QType routed_down,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * Closed sparse-MoE Op for the exact future 35B-A3B geometry.
 *
 * For contiguous BF16 x [2048,T] and destination [2048,T] with T>0, 256 routed experts, top-8
 * selection, and one always-on shared expert, this Op owns router projection and selection,
 * selected routed and shared SwiGLU projections, down projections, their merge, and the
 * epilogue independently for every token column. At an exact top-8 boundary tie the lower expert
 * id wins. destination is the only observable mutation. With AddResidual its incoming value is
 * the residual and its outgoing value is BF16(sparse-MoE result + residual); with Write it is
 * BF16(sparse-MoE result) and the incoming value is not read. Both round once.
 *
 * The complete mathematical oracle starts from represented BF16 inputs, exact stored-weight
 * decode, and evaluates the logical formula naively in FP32/FP64. Scores, route weights, expert
 * activations, workspace representation, reduction association, and scale placement are private
 * execution choices rather than semantic rounding boundaries.
 *
 * The five weights have the exact registered shapes: BF16 router/shared gate [257,2048], routed
 * gate/up [256*1024,2048], routed down [256*2048,512], shared gate/up [1024,2048], and shared down
 * [2048,512]. Admitted codec profiles are Q4+Q5, Q4+Q6, NL4+Q5 (NL4B256_F16S gate/up), and W8+W8
 * for the two routed banks; both shared banks are W8. Expert e directly selects its stored row
 * spans; no selected-weight gather or repack occurs.
 *
 * Every positive T is supported.
 *
 * x, destination, all weight planes, and live workspace must be pairwise non-overlapping.
 * Execution is enqueued on stream without host synchronization. Workspace is caller-owned,
 * graph-stable transient storage and carries no state beyond the call.
 *
 * Optional device U32 route_counts[256] gains 1 per (token, selected expert) with wrapping
 * atomics. Optional pinned host host_ids[T, 8] receives the selected experts in rank
 * order on the same stream. Neither observation changes the computation.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                std::uint32_t* route_counts = nullptr, std::int32_t* host_ids = nullptr);

/**
 * Banked low-rank correction of the shared expert, for the LoRA form below.
 *
 * `group` carries exactly three sites: sites[0] corrects the shared gate rows (N=512, K=2048),
 * sites[1] the shared up rows (N=512, K=2048), and sites[2] the shared down projection (N=2048,
 * K=512). Each reads its own A plane, and any may be inactive. `adapter_index` routes the T
 * columns as ops::lora_delta_add does: one entry for the whole call, or one per equal run of
 * columns, and a negative entry leaves its columns uncorrected.
 */
struct SparseMoeSharedLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Returns the transient capacity of the LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 * Invalid profiles, ranks or intervals throw.
 */
[[nodiscard]] std::size_t sparse_moe_lora_workspace_capacity_bytes(QType routed_gate_up,
                                                                   QType routed_down,
                                                                   std::int32_t lora_rank,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

/**
 * Op: sparse_moe, shared-expert LoRA form (Qwen4-35B-A3B)
 *
 * Math / indexing:
 *   As sparse_moe, with R = group.rank, s = adapter_index[t / (T / adapter_index.ne[0])], and the
 *   shared expert of column t evaluated as
 *     gate'[j] = gate[j] + B_0[s][j,:R] * (A_0[s][:R,:] * x[:,t])
 *     up'[j]   = up[j]   + B_1[s][j,:R] * (A_1[s][:R,:] * x[:,t])
 *     h[j]     = silu(gate'[j]) * up'[j]
 *     d[i]     = W_down[i,:] * h + B_2[s][i,:R] * (A_2[s][:R,:] * h)
 *   and merged as sigmoid(shared-gate score) * d, when s >= 0; the uncorrected shared expert
 *   otherwise. The router, the routed experts and the epilogue are unchanged.
 *
 * Logical shapes / supported domain:
 *   The sparse_moe domain: every codec profile and every positive T. Factors are the banked BF16
 *   planes of ops::LoraGroup at a registered rank.
 *
 * Numeric:
 *   The oracle evaluates the formula naively in FP64 from the represented inputs, the exact stored
 *   weights and the exact BF16 factors. Every route adds each correction - a dot of the stored
 *   BF16 B row with a private FP32 shrink - to the FP32 projection sum it corrects: gate and up
 *   before SwiGLU, down before the shared gate scales it. The down shrink reads the route's own
 *   shared activation, whose precision is a private execution choice. A column whose adapter index
 *   is negative, every column of a call with no active site, and an element whose computed
 *   correction is exactly zero are bit-identical to the uncorrected form at the same T.
 *
 * Precondition:
 *   Every factor value of every banked adapter is finite (ops::LoraGroup).
 *
 * Effects:
 *   As sparse_moe. The factors, the selectors and live workspace must not overlap x or
 *   destination.
 *
 * Workspace:
 *   Caller-owned transient storage reported by sparse_moe_lora_workspace_capacity_bytes(), scoped
 *   to the call. The Op holds no persistent state.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, const SparseMoeSharedLora& lora,
                SparseMoeEpilogue epilogue, Tensor& destination, WorkspaceArena& workspace,
                cudaStream_t stream, std::uint32_t* route_counts = nullptr,
                std::int32_t* host_ids = nullptr);

} // namespace ninfer::ops
