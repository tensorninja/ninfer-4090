#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

/// Largest rank a banked adapter may occupy. Shorter adapters zero-pad.
inline constexpr std::int32_t kMaximumLoraRank = 64;

/// Most simultaneous projections one call may correct.
inline constexpr std::int32_t kMaximumLoraSites = 6;

/**
 * One banked low-rank factor pair.
 *
 * `a` addresses BF16 `[stored_rank, k]` and `b` addresses BF16 `[n, stored_rank]`, both
 * row-major and contiguous, for adapter 0. Adapter `i` begins `i * stride`
 * bytes later in each plane. A pair whose `a` or `b` is null is inactive and
 * contributes nothing.
 */
struct LoraSite {
    const void* a                = nullptr;
    const void* b                = nullptr;
    std::int32_t n               = 0;
    std::int32_t k               = 0;
    std::size_t a_adapter_stride = 0;
    std::size_t b_adapter_stride = 0;
};

/**
 * A set of sites sharing a routing vector, applied by one call.
 *
 * `stored_rank` is the bank rank, uniform across every adapter and site: every
 * `a` plane holds `stored_rank` rows and every `b` row holds `stored_rank`
 * coefficients. `rank` is the leading rank the call evaluates, at most
 * `stored_rank`; rows of `a` and columns of `b` beyond it are not read. An
 * adapter trained at a lower rank stores zeros in that trailing remainder, so a
 * caller that knows every selected adapter's rank may evaluate only that much.
 *
 * Precondition: every factor value of every adapter a group addresses is
 * finite. Adapter admission enforces it: the converter and bank staging both
 * reject an adapter holding an Inf or NaN. Consumers rely on it. The fused
 * linear_swiglu form evaluates one adapter's B against a whole warp tile and
 * masks the columns routed elsewhere by zeroing their shrink operand, so an
 * unselected column receives an exact zero only when that B is finite
 * (0 * Inf is NaN).
 */
struct LoraGroup {
    std::int32_t rank                             = 0;
    std::int32_t stored_rank                      = 0;
    std::int32_t adapter_count                    = 0;
    std::int32_t site_count                       = 0;
    std::array<LoraSite, kMaximumLoraSites> sites = {};
};

/**
 * Returns the transient capacity lora_delta_add requires for every T in the
 * inclusive [min_tokens,max_tokens] interval at this rank and site count.
 * Invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t lora_delta_add_workspace_capacity_bytes(std::int32_t rank,
                                                                 std::int32_t site_count,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens);

/**
 * Banked low-rank correction with per-token adapter selection:
 *
 *   a = adapter_index[t / (T / adapter_index.ne[0])]
 *   r = group.rank
 *   for every site s, when a >= 0:
 *     destination_s[:, t] += B_s[a][:, :r] * (A_s[a][:r, :] * x[:, t])
 *
 * `x` is a contiguous BF16 `[K,T]` activation with T>0, shared by every site in
 * the group. Each `destination_s` is a contiguous BF16 `[N_s,T]` tensor updated
 * in place; its incoming value is the uncorrected projection result and its
 * outgoing value is that result plus the selected adapter's delta. A column
 * whose adapter index is negative is left exactly unchanged, so the base model
 * and any adapter may share one batch. An element whose computed correction is
 * exactly zero also keeps its bits, a negative zero included, so evaluating a
 * site against zero factors is bit-identical to skipping it. That holds for
 * finite `x`: an infinite or NaN activation makes `0 * x` NaN. A correction
 * that is zero only mathematically, with nonzero factors whose products cancel,
 * may round to a small nonzero value in the private arithmetic; it is held to
 * the oracle criterion like any other correction, not to bit-identity.
 *
 * `adapter_index` is a contiguous I32 tensor whose extent is 1 or an exact
 * divisor of T. One element selects uniformly for the whole call; T elements
 * select per column; `batch` elements select per sequence in a `[width, batch]`
 * verify tile, where each entry covers `width` consecutive columns. Every
 * non-negative index must be below `group.adapter_count`.
 *
 * A group carries `site_count` sites in `sites[0..site_count)` and the caller
 * supplies exactly that many destinations, in the same order. Two sites may
 * share one `a` plane; the Op does not deduplicate that projection.
 *
 * The complete mathematical oracle starts from the represented BF16 inputs and
 * exactly decoded factors, and evaluates `destination + B * (A * x)` naively in
 * FP32/FP64. The intermediate `A * x`, its accumulation order, its workspace
 * representation, and the kernel decomposition are private execution choices
 * rather than semantic rounding boundaries. Activations are BF16 at the public
 * boundary in every route; no activation-quantized profile is admitted, because
 * this Op runs inside the phase that CUDA Graphs capture.
 *
 * `x`, every destination, every factor plane, and live workspace must be
 * pairwise non-overlapping. Execution is enqueued on `stream` without host
 * synchronization. Workspace is caller-owned, graph-stable transient storage and
 * carries no state beyond the call. The Op holds no persistent state.
 */
void lora_delta_add(const Tensor& x, const LoraGroup& group, const Tensor& adapter_index,
                    std::span<Tensor* const> destinations, WorkspaceArena& workspace,
                    cudaStream_t stream);

/// Grouped form: one shared input or one [K_s,T] input per site in site order.
/// Input views may coincide. The arithmetic and routing of each site are unchanged.
void lora_delta_add(std::span<const Tensor> inputs, const LoraGroup& group,
                    const Tensor& adapter_index, std::span<Tensor* const> destinations,
                    WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
