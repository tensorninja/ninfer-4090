#pragma once

#include "runtime/decision/decision.h"
#include "targets/qwen_vl/prompt.h"

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen4 {

// System One decisions (runtime/decision/decision.h) on the Qwen4 family. The state row and every
// branch use the Qwen-VL fill-in-the-middle and box tokens, inserted by id (the native encoder
// parses specials only in its own scaffolding); a branch's RoPE positions continue the state's
// MRoPE.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"};
inline constexpr std::array<TokenId, 5> kDecisionDelimiterIds = {248060, 248061, 248049, 248050,
                                                                 248062};

// The hidden state the pointer head reads, as decision adapter metadata names it: the final
// mixer's output gated_residual_read(residual, final_mixer), 2048 wide. Qwen4 has no final
// RMSNorm, so this is the input of the output head.
inline constexpr std::string_view kDecisionReadout = "final_mixer";

// The question images of a decision. `store` is a prompt of only their placeholders, one run per
// distinct image (content digest and preprocessing profile) in first-use order: item k is
// `store.vision_items[k]`, its rows are the store columns of its token span and its patches are
// `store.patches`. `positions` holds the axis-major [3, branch tokens] MRoPE positions of the
// whole branch tape: every branch starts at the state's next text position
// (state tokens + state rope delta), an image takes its (t, h, w) grid there and the text after
// it continues past the grid's largest position. Both are empty without a question image.
struct DecisionBranchMedia {
    qwen_vl::PromptData store;
    std::vector<std::int32_t> positions;

    [[nodiscard]] bool has_media() const noexcept { return store.has_media(); }
};

} // namespace ninfer::targets::qwen4
