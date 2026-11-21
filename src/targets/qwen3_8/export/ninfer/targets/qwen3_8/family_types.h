#pragma once

#include <ninfer/targets/qwen3_8/decision.h>
#include <ninfer/targets/qwen3_8/frontend.h>
#include <ninfer/targets/qwen3_8/runtime.h>

namespace ninfer::targets::qwen3_8 {

// The family value types the engine and executor move between the frontend, the cache and a
// Program. Every Qwen3.8 package publishes this set, so the engine holds one prompt type per
// family rather than per package.
struct FamilyTypes {
    using PreparedPrompt      = qwen3_8::PreparedPrompt;
    using OutputSession       = qwen3_8::OutputSession;
    using PublishedOutput     = qwen3_8::PublishedOutput;
    using DecodedContinuation = qwen3_8::DecodedContinuation;
    using DecisionPrompt      = qwen3_8::DecisionPrompt;
    using DecisionOutcome     = qwen3_8::DecisionOutcome;
};

} // namespace ninfer::targets::qwen3_8
