#pragma once

#include "media/qwen_vl/preprocess.h"
#include "runtime/decision/decision.h"
#include "targets/qwen3_8/impl/frontend/chat_template.h"
#include "targets/qwen_vl/prompt.h"
#include "text/byte_level_bpe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8::frontend_internal {

namespace mq = media::qwen_vl;

struct EncodedChat {
    std::vector<int> input_ids;
    std::optional<std::uint32_t> turn_rewrite_boundary;
    std::optional<std::uint32_t> user_turn_boundary;
    // Strictly ascending token depths. Template-derived boundaries must be exact token prefixes;
    // an explicit one snaps back to the longest exact token prefix of its byte cut, and one that
    // collapses onto an earlier boundary is dropped.
    std::vector<PromptBoundary> boundaries;
};

void adjust_rendered_boundaries_for_replacement(RenderedChat& rendered, std::size_t position,
                                                std::size_t needle_size,
                                                std::size_t replacement_size);

EncodedChat encode_rendered_chat(const text::BytePairTokenizer& tokenizer,
                                 const RenderedChat& rendered);

struct ProcessedDecisionState {
    qwen_vl::PromptData input;
    std::size_t discarded_state_tokens = 0;
    // See runtime::decision::DecisionPrompt::cache_breakpoints.
    std::vector<std::uint32_t> cache_breakpoints;
};

// The state row [state_token, state...]. A state of only user items is their escaped text and
// images; any other item renders the whole state as the chat template's decision transcript.
ProcessedDecisionState process_decision_state(const text::BytePairTokenizer& tokenizer,
                                              const CompiledChatTemplate& chat_template,
                                              TokenId state_token, const DecisionInput& input,
                                              const mq::PreprocessOptions& options);

class Processor {
public:
    Processor(const text::BytePairTokenizer& tokenizer, const CompiledChatTemplate& chat_template,
              mq::PreprocessOptions options = {});

    qwen_vl::PromptData process(const std::vector<ChatMessage>& messages,
                                ChatRenderOptions render_options = {}) const;

private:
    const text::BytePairTokenizer& tokenizer_;
    const CompiledChatTemplate& chat_template_;
    mq::PreprocessOptions options_;
};

} // namespace ninfer::targets::qwen3_8::frontend_internal
