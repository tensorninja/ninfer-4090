#pragma once

#include "ninfer/types.h"
#include "text/byte_level_bpe.h"
#include "text/python_json.h"

namespace ninfer::targets::qwen4 {

enum class ReasoningMode { Off, Low, High, XHigh };
// Product efforts (OpenAI and Anthropic) after request validation.
ReasoningMode reasoning_mode(std::optional<ReasoningEffort> effort, bool thinking);

struct EncodeOptions {
    ReasoningMode reasoning    = ReasoningMode::High;
    bool add_generation_prompt = false;
    bool preserve_thinking     = true;
};

struct MediaPlaceholder {
    std::size_t pad_offset;
    std::size_t message_index; // original input, even after sorting tool results
    std::size_t part_index;
    MediaKind kind;
};

struct EncodedChat {
    std::vector<TokenId> ids;
    // In rendered order. Replace only the pad id with qwen_vl::placeholder_ids(item, tok),
    // append media in this order to PromptData, then call qwen_vl::finish_prompt.
    std::vector<MediaPlaceholder> media;
};

struct LabeledChat {
    EncodedChat chat;
    std::vector<TokenId> labels; // -100 for context / prefilled tokens
};

class Qwen4ChatEncoder {
public:
    explicit Qwen4ChatEncoder(const text::BytePairTokenizer& tokenizer) : tokenizer_(tokenizer) {}

    EncodedChat render_tokens(const text::pyjson::Value& messages,
                              const text::pyjson::Value& tools = {},
                              EncodeOptions options            = {}) const;
    LabeledChat render_tokens_and_labels(const text::pyjson::Value& messages,
                                         const text::pyjson::Value& tools = {},
                                         EncodeOptions options            = {}) const;
    EncodedChat render_tokens(std::span<const ChatMessage> messages,
                              const PromptOptions& options) const;
private:
    const text::BytePairTokenizer& tokenizer_;
};
} // namespace ninfer::targets::qwen4
