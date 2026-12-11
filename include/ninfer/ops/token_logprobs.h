#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

inline constexpr std::int32_t kTokenLogprobsMaxTop     = 20;
inline constexpr std::int32_t kTokenLogprobsMaxRows    = 8;
inline constexpr std::int32_t kTokenLogprobsMaxColumns = 64;
// Largest token domain the route represents (its final merge holds every tile candidate).
inline constexpr std::int32_t kTokenLogprobsMaxTokenDomain = 417792;

// One scored column. Plain data with 4-byte members only, so a LogprobRecord[C] array moves to
// host memory in a single copy.
struct LogprobRecord {
    float lp;                                  // log probability of the committed token
    float lse;                                 // logsumexp over the token domain
    std::int32_t top_id[kTokenLogprobsMaxTop]; // ranked alternatives, -1 past the row's top_n
    float top_lp[kTokenLogprobsMaxTop];        // their log probabilities, -inf past top_n
};
static_assert(sizeof(LogprobRecord) == 168);

// By-value per-row request. Column c belongs to row c / cols_per_row at position
// c % cols_per_row.
struct TokenLogprobRows {
    std::int32_t top_n[kTokenLogprobsMaxRows] = {}; // each in [0,20]
    std::uint32_t enabled                     = 0;  // bit b set: row b is scored
    std::int32_t cols_per_row                 = 1;
};

// Caller-owned transient capacity for every column count in the inclusive interval at the fixed
// token_domain profile. Invalid profiles or intervals throw.
[[nodiscard]] std::size_t token_logprobs_workspace_capacity_bytes(std::int32_t token_domain,
                                                                  std::int32_t min_columns,
                                                                  std::int32_t max_columns);

/**
 * Op: token log probabilities
 *
 * Math / indexing:
 *   For column c, let z_v = float(logits[v,c]) for v in [0,token_domain), and
 *     lse_c = log(sum_v exp(z_v)).
 *   Column c belongs to row b = c / P at position j = c % P (P = rows.cols_per_row). It is
 *   scored when bit b of rows.enabled is set and, when row_counts is non-null, j <
 *   row_counts[b]. For a scored column with n = rows.top_n[b] and t = tokens[c]:
 *     out[c].lp  = z_t - lse_c
 *     out[c].lse = lse_c
 *     (top_id[r], top_lp[r]) = (v_r, z_{v_r} - lse_c) for r < min(n, token_domain), where
 *       v_0, v_1, ... orders the domain by z_v descending with the lower token id first among
 *       equal values (the order sample() uses), and (-1, -inf) for every later slot.
 *   The committed token is scored whether or not it ranks among the top n.
 *
 * Logical shapes:
 *   logits [physical_rows,C] with column stride logits.nb[1]; tokens I32 with C elements;
 *   row_counts I32 with C/P elements or null; out LogprobRecord[C]. 1 <= C <= 64, C % P == 0,
 *   C / P <= 8, 1 <= token_domain <= min(physical_rows, kTokenLogprobsMaxTokenDomain).
 *
 * Supported domain:
 *   BF16 or FP32 logits with unit element stride and any column stride of at least
 *   physical_rows elements. Logits in the token domain are finite. tokens[c] is in
 *   [0,token_domain) for every scored column.
 *
 * Numeric:
 *   float(.) is the exact FP32 value of the stored element, and +0 equals -0. Ranking is exact;
 *   lp, lse and top_lp carry FP32 reduction error. Rows [token_domain,physical_rows) are padding
 *   and are never read.
 *
 * Effects:
 *   Writes out[c] for every scored column and leaves every other record unchanged. Inputs are
 *   read-only; out must not overlap them.
 *
 * Workspace:
 *   token_logprobs_workspace_capacity_bytes(token_domain, C, C) bytes of caller-owned transient
 *   scratch, suballocated from `workspace` within the call.
 *
 * Execution:
 *   Asynchronous on `stream` without host synchronization; `rows` is consumed by value at the
 *   call.
 */
void token_logprobs(const Tensor& logits, const Tensor& tokens, const Tensor* row_counts,
                    std::int32_t token_domain, const TokenLogprobRows& rows, LogprobRecord* out,
                    WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
