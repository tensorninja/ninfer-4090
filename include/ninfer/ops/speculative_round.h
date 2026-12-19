#pragma once

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// Caller-owned transient capacity for every draft-count and batch-size pair in the inclusive
// domains. token_domain is the fixed sampling profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_prepare_verify_inputs
 *
 * Math / indexing:
 *   For row b and 0<=j<=K:
 *     verify_ids[j,b] = anchors[b]                         when j=0
 *                       drafts[j-1,b]                     when 0<j<=Pcur[b]
 *                       anchors[b]                        otherwise;
 *     positions[j,b]  = base_positions[b] + min(j,Pcur[b]).
 *
 * Logical shapes:
 *   All tensors are contiguous I32. anchors/base_positions/current_extents are [B], drafts is
 *   [K,B] with K>=1 and B>=1, and verify_ids/positions are [K+1,B]. Each current extent is in
 *   [0,K]. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Writes every physical output element, including safe invalid-tail values. Inputs remain
 *   unchanged.
 *
 * Workspace:
 *   None.
 */
void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream);

/**
 * Prepare only the target verification ids when the caller already owns the matching position
 * matrix. Shapes and id semantics are identical to speculative_prepare_verify_inputs; the
 * existing positions remain untouched.
 */
void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream);

/**
 * Op: speculative_accept_greedy_drafts
 *
 * Algorithm:
 *   Independently for each row b, greedy mode accepts the longest available draft prefix matching
 *   target_tokens and commits the target token at the first mismatch (or the bonus column).
 *   Sampling mode applies configs[b] to each valid verification column, accepts draft i with
 *   target probability p_i(draft_i), samples from the residual distribution on first rejection,
 *   and samples a bonus from column Pcur[b] when every available draft is accepted. The draft
 *   proposal distribution is one-hot at each greedy draft token.
 *   RNG domains are the speculative accept/correction/bonus SamplePurpose values and logical
 *   positions derived from the old length.
 *
 * Logical shapes:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B], drafts is
 *   I32 [K,B], logits is BF16 [physical_rows,K+1,B], and current_extents/lengths/anchors/
 *   licensed_counts/accepted are I32 [B]. token_domain is in [1,physical_rows], K>=1, B>=1, and
 *   configs points to a device-resident SamplingConfig[B]. Tensor arguments, configs, and
 *   configs[b].token_counts do not overlap except for the explicitly mutated objects.
 *
 * Numeric:
 *   Sampling filtering, penalties, normalization, and RNG semantics are those of sampling.h.
 *
 * Effects:
 *   For each row, let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives
 *   accepted drafts, licensed_tokens[A,b] receives the correction/bonus token, and the remaining
 *   physical slots are zero. licensed_counts[b]=L; accepted[b]=A; anchors[b] becomes the
 *   correction/bonus token; lengths[b]+=L. In sampling mode, each produced token increments
 *   configs[b].token_counts when that pointer is non-null. Greedy mode does not update
 *   token_counts. current_extents and all other inputs remain unchanged. Request statistics are
 *   deliberately outside this Op.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_greedy_drafts_workspace_capacity_bytes().
 */
void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: speculative_prepare_block_verify_ids
 *
 * The step-major peer of speculative_prepare_verify_ids for a full block of K proposals:
 *   verify_ids[0,b] = anchors[b], verify_ids[1+i,b] = drafts[b,i] = drafts.data[b+B*i].
 * anchors is I32 [B], drafts I32 [B,K] (step-major) and verify_ids I32 [K+1,B], all contiguous and
 * disjoint, 1<=K<=15, 1<=B<=8. Writes all of verify_ids; no workspace or other state.
 */
void speculative_prepare_block_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                          Tensor& verify_ids, cudaStream_t stream);

// Caller-owned transient capacity of speculative_accept_block_drafts for K in [1,K_max] and B in
// [1,B_max] over the fixed token_domain profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_block_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t max_drafts, std::int32_t max_batch);

/**
 * Op: speculative_accept_block_drafts
 *
 * Verifies a block of K proposals per row, each drawn from its own draft distribution, against the
 * target's K+1 verification columns.
 *
 * Logical shapes:
 *   target_logits is FP32 [physical_rows,K+1,B] (column j of row b verifies proposal j and column
 *   K is the bonus column). draft_logits is BF16 [physical_rows,B,K] and drafts is I32 [B,K]: both
 *   step-major, proposal i of row b at column b+B*i. lengths is I32 [B], the position L of each
 *   row's anchor. licensed_tokens is I32 [K+1,B]; licensed_counts and accepted are I32 [B]. configs
 *   and draft_configs are device SamplingConfig[B]: the target's request parameters and the ones
 *   the proposals were drawn with. 1<=K<=7, 1<=B<=8, token_domain in (256,physical_rows] within
 *   the sampler's multi-block envelope.
 *
 * Distributions:
 *   p_j is the truncated distribution sample() builds from target column j under configs[b], with
 *   the penalty counts of configs[b].token_counts plus drafts[b,0..j). q_i is the one sample()
 *   builds from draft column i under draft_configs[b], or the point mass at drafts[b,i] when
 *   draft_configs[b].temperature<=0.
 *
 * Greedy row (configs[b].temperature<=0): t_j = min argmax_{v<token_domain} target_logits[v,j,b];
 *   A is the longest prefix with drafts[b,i]==t_i, and the row licenses drafts[b,0..A) then t_A.
 * Stochastic row: for i=0..K-1, proposal d=drafts[b,i] is accepted when u*q_i(d) < p_i(d) with
 *   u=U(seed,L+i+1,SpeculativeAccept), that is with probability min(1,p_i(d)/q_i(d)). The first
 *   rejection draws the correction from max(p_i-q_i,0) renormalized, by inverse CDF in p_i's
 *   candidate order with U(seed,L+i+1,SpeculativeCorrection) (from p_i if that mass is zero), and
 *   ends the row. When every proposal is accepted the bonus is drawn from p_K with
 *   U(seed,L+K+1,SpeculativeBonus). U is sampling.h's counter-based uniform.
 *
 * Effects:
 *   licensed_tokens[0..A,b] receives the accepted proposals and the correction or bonus, the rest
 *   of the column is zero; licensed_counts[b]=A+1 and accepted[b]=A. A stochastic row increments
 *   configs[b].token_counts once per licensed token when that pointer is non-null. Every other
 *   input is unchanged.
 *
 * Workspace:
 *   Caller-owned transient storage of
 *   speculative_accept_block_drafts_workspace_capacity_bytes(); no other state.
 */
void speculative_accept_block_drafts(const Tensor& target_logits, const Tensor& draft_logits,
                                     const Tensor& drafts, const Tensor& lengths,
                                     Tensor& licensed_tokens, Tensor& licensed_counts,
                                     Tensor& accepted, std::int32_t token_domain,
                                     const SamplingConfig* configs,
                                     const SamplingConfig* draft_configs, WorkspaceArena& workspace,
                                     cudaStream_t stream);

// Caller-owned transient capacity of speculative_accept_matched_drafts for W in [2,max_columns]
// and B in [1,max_batch] over the fixed token_domain profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_matched_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t max_columns, std::int32_t max_batch);

/**
 * Op: speculative_accept_matched_drafts
 *
 * Verifies a block of drafts by drawing each target column as plain Top64 decode draws it, and
 * accepts the drafts that equal the draws (matched speculative sampling: the licensed tokens have
 * the distribution of token-by-token decode, and its values for a fixed seed on equal logits).
 *
 * Logical shapes:
 *   logits is contiguous BF16 or FP32 [physical_rows,W,B]: column j of row b holds the target's
 *   logits after verify_ids[j,b]. verify_ids is I32 [W,B] = [anchor, d_1..d_{W-1}] per row.
 *   valid_columns is I32 [B] with each V_b in [1,W]; lengths is I32 [B], the anchor's position
 *   L_b. licensed_tokens is I32 [W,B]; licensed_counts and accepted are I32 [B]. configs is a
 *   device SamplingConfig[B]. 2<=W<=16, 1<=B<=8, token_domain in [1,min(physical_rows,
 *   kSamplerTop64MaxTokenDomain)].
 *
 * Draws (j < V_b):
 *   t_j = sample(Top64) of column j under configs[b], with the penalty counts of
 *   configs[b].token_counts plus d_1..d_j, and the key (seed, L_b+j+1, kSamplePurposeDecode).
 *   A greedy row (temperature<=0) takes t_j = min argmax_{v<token_domain} logits[v,j,b].
 *
 * Effects:
 *   A_b is the largest A < V_b with d_{i+1} == t_i for every i < A. licensed_tokens[0..A_b,b] =
 *   t_0..t_{A_b} (the accepted drafts, then the correction or bonus); the rest of the column is
 *   zero. licensed_counts[b] = A_b+1, accepted[b] = A_b. A stochastic row increments
 *   configs[b].token_counts once per licensed token when that pointer is non-null. Columns at or
 *   past V_b are never read. Every other input is unchanged.
 *
 * Workspace:
 *   Caller-owned transient storage of
 *   speculative_accept_matched_drafts_workspace_capacity_bytes(); no other state.
 */
void speculative_accept_matched_drafts(const Tensor& logits, const Tensor& verify_ids,
                                       const Tensor& valid_columns, const Tensor& lengths,
                                       Tensor& licensed_tokens, Tensor& licensed_counts,
                                       Tensor& accepted, std::int32_t token_domain,
                                       const SamplingConfig* configs, WorkspaceArena& workspace,
                                       cudaStream_t stream);

/**
 * Op: speculative_select_accepted_hidden
 *
 * Math / indexing:
 *   out[:,b] = hidden[:,selectors[b],b].
 *
 * Shape / numeric / effects:
 *   hidden is contiguous BF16 [D,T,B], selectors is contiguous I32 [B] with every value in [0,T),
 *   and out is distinct contiguous BF16 [D,B]. The Op exactly copies BF16 bits, writes all of out,
 *   and uses no workspace or other state.
 */
void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream);

/**
 * Op: proposal_remap_token_ids
 *
 * Math / indexing:
 *   proposal_tokens[i]' = id_map[proposal_tokens[i]] for every proposal token.
 *
 * Effects:
 *   Updates the contiguous non-empty I32 proposal_tokens vector in place; every input id is in
 *   [0,count), and id_map is a distinct device I32 array [count]. There is no workspace or other
 *   state side effect.
 */
void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, cudaStream_t stream);

} // namespace ninfer::ops
