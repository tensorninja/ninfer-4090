#pragma once

#include "runtime/decision/decision.h"

namespace ninfer::targets::inkling2 {

struct PreparedPrompt;

inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|unused_200011|>", "<|unused_200012|>", "<|unused_200013|>", "<|unused_200014|>",
    "<|unused_200015|>"};

using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPrompt>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

} // namespace ninfer::targets::inkling2
