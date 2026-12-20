#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprob_record.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

inline constexpr std::int32_t kTokenLogprobsMaxRows    = 8;
inline constexpr std::int32_t kTokenLogprobsMaxColumns = 64;
// Largest token domain the route represents (its final merge holds every tile candidate).
inline constexpr std::int32_t kTokenLogprobsMaxTokenDomain = 417792;

// The sample() parameters of one row that a sampler-mode score reproduces. Penalties are not
// represented: a sampler-mode score describes a draw without presence or frequency penalties.
struct TokenLogprobSampler {
    float temperature  = 0.0F; // <= 0 => greedy argmax
    std::int32_t top_k = 0;    // <= 0 or >= K_max => K_max candidates (rows.candidates)
    float top_p        = 1.0F; // >= 1 => disabled
    float min_p        = 0.0F; // <= 0 => disabled
};

// By-value per-row request. Column c belongs to row c / cols_per_row at position
// c % cols_per_row.
struct TokenLogprobRows {
    std::int32_t top_n[kTokenLogprobsMaxRows] = {}; // each in [0,20]
    std::uint32_t enabled                     = 0;  // bit b set: row b is scored
    std::uint32_t sampler                     = 0;  // bit b set: row b scores in sampler mode
    TokenLogprobSampler sampling[kTokenLogprobsMaxRows] = {}; // read for sampler-mode rows only
    std::int32_t cols_per_row                 = 1;
    // The candidate bound K_max of the sample() route whose draws the sampler-mode rows score.
    SamplerCandidates candidates = SamplerCandidates::Top20;
};

// Caller-owned transient capacity for every column count in the inclusive interval at the fixed
// token_domain profile. Invalid profiles or intervals throw.
[[nodiscard]] std::size_t token_logprobs_workspace_capacity_bytes(std::int32_t token_domain,
                                                                  std::int32_t min_columns,
                                                                  std::int32_t max_columns);

// The same capacity for calls whose rows.candidates is `candidates`. Top20 equals the form above;
// Top64 requires token_domain <= kTokenLogprobsTop64MaxTokenDomain.
[[nodiscard]] std::size_t token_logprobs_workspace_capacity_bytes(std::int32_t token_domain,
                                                                  std::int32_t min_columns,
                                                                  std::int32_t max_columns,
                                                                  SamplerCandidates candidates);

// Largest token domain of a Top64 call (its final merge holds every tile candidate).
inline constexpr std::int32_t kTokenLogprobsTop64MaxTokenDomain = 262144;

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
 *   Sampler mode (bit b of rows.sampler set) replaces lp and the alternatives with the
 *   distribution sample() draws from for this column without penalties, using S =
 *   rows.sampling[b]. With S.temperature <= 0, mu puts mass 1 on v_0, the argmax. Otherwise let
 *   K = min(S.top_k in [1,K_max-1] ? S.top_k : K_max, token_domain) with K_max =
 *   rows.candidates (20 or 64) and, for r < K in the order above,
 *     w_r = exp(z_{v_r} / S.temperature - z_{v_0} / S.temperature),  W = sum_{r<K} w_r.
 *   The support keeps ranks r < m, where m is the largest count such that every kept rank has
 *   w_r >= S.min_p * w_0 (when S.min_p > 0) and, when S.top_p < 1, m stops at the first rank
 *   whose cumulative weight reaches S.top_p * W; m >= 1. Then mu(v_r) = w_r / sum_{j<m} w_j for
 *   r < m and mu(v) = 0 for every other v, and
 *     out[c].lp = log mu(t)  (-inf when t is outside the support)
 *     (top_id[r], top_lp[r]) = (v_r, log mu(v_r)) for r < min(n, m), (-1, -inf) after.
 *   out[c].lse keeps its model-mode value.
 *
 * Logical shapes:
 *   logits [physical_rows,C] with column stride logits.nb[1]; tokens I32 with C elements;
 *   row_counts I32 with C/P elements or null; out LogprobRecord[C]. 1 <= C <= 64, C % P == 0,
 *   C / P <= 8, 1 <= token_domain <= min(physical_rows, kTokenLogprobsMaxTokenDomain), or
 *   kTokenLogprobsTop64MaxTokenDomain when rows.candidates is Top64.
 *
 * Supported domain:
 *   BF16 or FP32 logits with unit element stride and any column stride of at least
 *   physical_rows elements. Logits in the token domain are finite. tokens[c] is in
 *   [0,token_domain) for every scored column. rows.sampler is a subset of rows.enabled.
 *
 * Numeric:
 *   float(.) is the exact FP32 value of the stored element, and +0 equals -0. Ranking is exact;
 *   lp, lse and top_lp carry FP32 reduction error. A sampler-mode support and its probabilities
 *   are the FP32 values sample() computes for the same column and parameters, so a token
 *   sample() drew is always inside the support. Rows [token_domain,physical_rows) are padding
 *   and are never read.
 *
 * Effects:
 *   Writes out[c] for every scored column and leaves every other record unchanged. Inputs are
 *   read-only; out must not overlap them.
 *
 * Workspace:
 *   token_logprobs_workspace_capacity_bytes(token_domain, C, C, rows.candidates) bytes of
 *   caller-owned transient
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
