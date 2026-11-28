#pragma once

#include "runtime/decision/decision.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime::decision {

// The unit sequence of one decision, fixed when the request is planned. The state prefills in
// `pass_columns` chunks. Short branches are packed first-fit in request order into passes of at
// most `pass_columns`; each pass is one weight stream in which every branch continues the state
// independently and attends its own columns from the pass, so a pass writes no state. A branch
// longer than a pass runs alone as a long branch, chunk by chunk, over a scratch copy of the
// state's recurrent slots, with its KV above the state.
struct DecisionPlan {
    struct Pass {
        // Branch indices in pass column order, and the columns they occupy together.
        std::vector<std::uint32_t> branches;
        std::uint32_t columns = 0;
    };

    std::vector<Pass> passes;
    // Branch indices in request order.
    std::vector<std::uint32_t> long_branches;
    std::uint32_t state_tokens = 0;
    std::uint32_t input_tokens = 0;
    std::uint32_t pass_columns = 0;
    // KV tokens a lane holds above the state for its longest long branch (zero without one);
    // never interpreted afterwards.
    std::uint32_t scratch_extent = 0;
    // Passes plus long-branch chunks: every unit after the state.
    std::uint64_t branch_units = 0;
    // 1 / (sqrt(pointer_dim) * T): the pointer logit scale of the adapter's calibrated head.
    float logit_scale = 0.0F;
    // Keep the state [0, state_tokens) resident as a retained lane after the decision.
    bool retain_state = false;
};

// Rejects a branch tape whose branches do not tile it in order, whose option readouts do not
// ascend strictly inside their branch before its decide token, or whose image spans are empty,
// overlap or leave the instructions.
void validate_layout(const DecisionLayout& layout);

// Plans a validated layout's passes and long branches for `pass_columns` columns per unit.
// `logit_scale` and `retain_state` are left for the caller.
[[nodiscard]] DecisionPlan plan_decision(const DecisionLayout& layout, std::uint32_t pass_columns);

[[nodiscard]] float pointer_logit_scale(std::int32_t pointer_dim, double temperature);

// One packed branch inside a pass: the pass columns [column, column + length), which continue the
// resident state on their own at positions state, state + 1, ...
struct Segment {
    std::int32_t column = 0;
    std::int32_t length = 0;
};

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
    std::vector<Segment> segments;
    std::vector<std::int32_t> query_columns;
    std::vector<std::int32_t> key_columns;
    std::vector<std::int32_t> questions;
    std::vector<ImageRun> images;
};

[[nodiscard]] PassReadouts pass_readouts(const DecisionLayout& layout,
                                         const DecisionPlan::Pass& pass);

// The question-image runs of a long-branch chunk [begin, end), in chunk-relative columns.
[[nodiscard]] std::vector<ImageRun> chunk_image_runs(const DecisionBranch& branch,
                                                     std::uint32_t begin, std::uint32_t end);

// Whether a unit from pass `next_pass` or long branch `next_long` on still reads a question
// image; units run every pass before the first long branch.
[[nodiscard]] bool images_after(const DecisionLayout& layout, const DecisionPlan& plan,
                                std::size_t next_pass, std::size_t next_long) noexcept;

// Stores one pass's per-option probabilities, laid out as `readouts.key_columns`, per question.
void store_pass_probabilities(const DecisionPlan::Pass& pass, const PassReadouts& readouts,
                              std::span<const float> probabilities, DecisionOutcome& outcome);

// Chunk-relative columns of the option readouts a long-branch chunk [begin, end) computes.
[[nodiscard]] std::vector<std::int32_t>
chunk_option_columns(const DecisionBranch& branch, std::uint32_t begin, std::uint32_t end);

} // namespace ninfer::runtime::decision
