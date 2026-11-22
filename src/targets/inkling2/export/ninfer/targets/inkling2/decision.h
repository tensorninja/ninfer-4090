#pragma once

#include "runtime/decision/decision.h"

namespace ninfer::targets::inkling2 {

// The five decision delimiters in kev order (state, question, option open, option close, decide):
// reserved single-id tokens the chat template and Vision never emit.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|unused_200011|>", "<|unused_200012|>", "<|unused_200013|>", "<|unused_200014|>",
    "<|unused_200015|>"};

// Pointer head geometry of an Inkling decision adapter.
inline constexpr std::int32_t kDecisionPointerDim = 256;

} // namespace ninfer::targets::inkling2
