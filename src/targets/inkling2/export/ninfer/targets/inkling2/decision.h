#pragma once

#include "runtime/decision/decision.h"

#include <cstdint>

namespace ninfer::targets::inkling2 {

struct PreparedPrompt;

// The five decision delimiters in kev order (state, question, option open, option close, decide):
// reserved single-id tokens the chat template and Vision never emit.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|unused_200011|>", "<|unused_200012|>", "<|unused_200013|>", "<|unused_200014|>",
    "<|unused_200015|>"};

// Pointer head geometry of an Inkling decision adapter.
inline constexpr std::int32_t kDecisionPointerDim = 256;

using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPrompt>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

} // namespace ninfer::targets::inkling2
