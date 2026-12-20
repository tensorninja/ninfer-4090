#pragma once

#include "media/muse_glimmer/preprocess.h"
#include "runtime/decision/decision.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace ninfer::targets::muse_glimmer {

struct PreparedPrompt;

// The five decision delimiters in kev order (state, question, option open, option close, decide).
// The state delimiter is the template's own `<|begin_of_text|>` at position 0, so it is never a
// readout; the others are reserved single-id tokens the template and Vision never emit.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|begin_of_text|>", "<|reserved_special_token_9|>", "<|reserved_special_token_10|>",
    "<|reserved_special_token_11|>", "<|reserved_special_token_12|>"};

// The compact system turn every decision state opens with after its delimiter: the template's
// identity line only, without the knowledge cutoff, date, reasoning strength or recipient guide.
inline constexpr std::string_view kDecisionSystemTurn =
    "<|start|>system<|message|>You are an open source large language model trained by Meta "
    "Superintelligence Labs";

// What the pointer head reads: the final RMSNorm with its plain gain, the output head's input.
inline constexpr std::string_view kDecisionReadout = "final_norm";

// Pointer head geometry of a Muse Glimmer decision adapter.
inline constexpr std::int32_t kDecisionPointerDim = 256;

// The question images of a decision, one preprocessed item per distinct image in first-use order.
// Each is encoded once after the state, whether or not the state shows the same image.
struct DecisionBranchMedia {
    std::vector<media::muse_glimmer::Item> images;

    [[nodiscard]] bool has_media() const noexcept { return !images.empty(); }
};

using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPrompt, DecisionBranchMedia>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

} // namespace ninfer::targets::muse_glimmer
