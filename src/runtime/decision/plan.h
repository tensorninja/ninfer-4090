#pragma once

#include "runtime/branch_pack/branch_pack.h"
#include "runtime/contract/types.h"
#include "runtime/decision/decision.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime::decision {

// The unit sequence of one decision, fixed when the request is planned: the state prefills in
// `pass_columns` chunks, then its question branches run as packed passes and long branches.
struct DecisionPlan : branch_pack::Packing {
    std::uint32_t state_tokens = 0;
    std::uint32_t input_tokens = 0;
    // 1 / (sqrt(pointer_dim) * T): the pointer logit scale of the adapter's calibrated head.
    float logit_scale = 0.0F;
    // Keep the state [0, state_tokens) resident as a retained lane after the decision.
    bool retain_state = false;
    // The embedding readout instead: each branch's last column through the leading
    // `embedding_dimensions` rows of the adapter's embedding head.
    BranchReadout readout              = BranchReadout::Decision;
    std::uint32_t embedding_dimensions = 0;
};

// Rejects a branch tape whose branches do not tile it in order, whose option readouts do not
// ascend strictly inside their branch before its decide token (an embedding item has none), or
// whose image spans are empty, overlap or leave the instructions (the item before its pooling
// token).
void validate_layout(const DecisionLayout& layout, BranchReadout readout);

// Plans a validated layout's passes and long branches for `pass_columns` columns and at most
// `max_branches_per_pass` branches per pass. The readout fields are left for the caller.
[[nodiscard]] DecisionPlan
plan_decision(const DecisionLayout& layout, std::uint32_t pass_columns,
              std::uint32_t max_branches_per_pass = branch_pack::kUnboundedBranches);

[[nodiscard]] float pointer_logit_scale(std::int32_t pointer_dim, double temperature);

// Question-image rows inside one unit: the unit's columns [column, column + count) take rows
// [first, first + count) of the distinct question image `item`.
struct ImageRun {
    std::int32_t column = 0;
    std::int32_t count  = 0;
    std::uint32_t item  = 0;
    std::uint32_t first = 0;
};

// The token columns and readout tables of one pass. `questions` is the pointer-head score table:
// per question its decide column in `query_columns`, its first option in `key_columns` and its
// option count. `images` are its question-image runs in column order.
struct PassReadouts {
    std::vector<TokenId> ids;
    std::vector<branch_pack::Segment> segments;
    std::vector<std::int32_t> query_columns;
    std::vector<std::int32_t> key_columns;
    std::vector<std::int32_t> questions;
    std::vector<ImageRun> images;
};

[[nodiscard]] PassReadouts pass_readouts(const DecisionLayout& layout,
                                         const branch_pack::Pass& pass);

// The question-image runs of a long-branch chunk [begin, end), in chunk-relative columns.
[[nodiscard]] std::vector<ImageRun> chunk_image_runs(const DecisionBranch& branch,
                                                     std::uint32_t begin, std::uint32_t end);

// Whether a unit from pass `next_pass` or long branch `next_long` on still reads a question
// image; units run every pass before the first long branch.
[[nodiscard]] bool images_after(const DecisionLayout& layout, const DecisionPlan& plan,
                                std::size_t next_pass, std::size_t next_long) noexcept;

// Stores one pass's per-option probabilities, laid out as `readouts.key_columns`, per question.
void store_pass_probabilities(const branch_pack::Pass& pass, const PassReadouts& readouts,
                              std::span<const float> probabilities, DecisionOutcome& outcome);

// Chunk-relative columns of the option readouts a long-branch chunk [begin, end) computes.
[[nodiscard]] std::vector<std::int32_t>
chunk_option_columns(const DecisionBranch& branch, std::uint32_t begin, std::uint32_t end);

} // namespace ninfer::runtime::decision
