#pragma once

#include <ninfer/targets/qwen3_8/prepared_prompt.h>

#include "runtime/decision/decision.h"

namespace ninfer::targets::qwen3_8 {

// System One decisions (runtime/decision/decision.h) on the Qwen3.8 family. The state row and
// every branch use these delimiters; a branch's RoPE positions continue the state's MRoPE.
inline constexpr runtime::decision::DelimiterNames kDecisionDelimiterNames = {
    "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"};

using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPromptData>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

} // namespace ninfer::targets::qwen3_8
