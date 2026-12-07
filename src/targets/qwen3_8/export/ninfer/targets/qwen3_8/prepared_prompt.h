#pragma once

#include "targets/qwen_vl/prompt.h"

namespace ninfer::targets::qwen3_8 {

class PreparedPrompt;

// The prompt vocabulary every Qwen-VL family shares.
using qwen_vl::PrepareStats;
using qwen_vl::PromptBoundary;
using qwen_vl::PromptBoundaryKind;
using qwen_vl::PromptIdentity;
using qwen_vl::PromptModality;
using qwen_vl::TokenSpan;
using qwen_vl::VisionGrid;
using qwen_vl::VisionItem;

// This family's prompt: the shared Qwen-VL prompt, and whether the rendered generation prompt
// already opened a reasoning block.
struct PreparedPromptData : qwen_vl::PromptData {
    bool starts_in_reasoning = false;
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace ninfer::targets::qwen3_8
