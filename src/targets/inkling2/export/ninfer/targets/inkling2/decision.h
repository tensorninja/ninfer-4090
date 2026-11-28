#pragma once

#include "runtime/decision/decision.h"
#include <ninfer/targets/inkling2/image.h>

#include <cstdint>
#include <vector>

namespace ninfer::targets::inkling2 {

struct PreparedPrompt;

// The five decision delimiters in kev order (state, question, option open, option close, decide):
// reserved single-id tokens the chat template and Vision never emit.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|unused_200011|>", "<|unused_200012|>", "<|unused_200013|>", "<|unused_200014|>",
    "<|unused_200015|>"};

// Pointer head geometry of an Inkling decision adapter.
inline constexpr std::int32_t kDecisionPointerDim = 256;

// The question images of a decision, one item per distinct image (content digest) in first-use
// order. `state_images[k]` names the state image item k repeats, or is -1. `images[k]` keeps
// the item's patches either way, since a resident state may hold no encoded rows for it.
struct DecisionBranchMedia {
    std::vector<PatchImage> images;
    std::vector<std::int32_t> state_images;

    [[nodiscard]] bool has_media() const noexcept { return !images.empty(); }
};

using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPrompt, DecisionBranchMedia>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

} // namespace ninfer::targets::inkling2
