#pragma once

#include <ninfer/targets/qwen3_8/prepared_prompt.h>

#include "runtime/decision/decision.h"

#include <cstdint>
#include <vector>

namespace ninfer::targets::qwen3_8 {

// System One decisions (runtime/decision/decision.h) on the Qwen3.8 family. The state row and
// every branch use these delimiters; a branch's RoPE positions continue the state's MRoPE.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"};

// The question images of a decision. `store` is a prompt of only their placeholders, one run per
// distinct image (content digest and preprocessing profile) in first-use order: item k is
// `store.vision_items[k]`, its rows are the store columns of its token span and its patches are
// `store.patches`. `positions` holds the axis-major [3, branch tokens] MRoPE positions of the
// whole branch tape: every branch starts at the state's next text position
// (state tokens + state rope delta), an image takes its (t, h, w) grid there and the text after
// it continues past the grid's largest position. Both are empty without a question image.
struct DecisionBranchMedia {
    PreparedPromptData store;
    std::vector<std::int32_t> positions;

    [[nodiscard]] bool has_media() const noexcept { return store.has_media(); }
};

using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPromptData, DecisionBranchMedia>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

} // namespace ninfer::targets::qwen3_8
