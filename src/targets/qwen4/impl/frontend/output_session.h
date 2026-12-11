#pragma once

#include "targets/qwen4/impl/frontend/encoder.h"

#include <array>

namespace ninfer::targets::qwen4 {

// The model card's recommended settings per mode; generation_config.json carries the thinking ones.
inline constexpr ModelSamplingDefaults kSamplingDefaults{
    .thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F},
    .non_thinking = {.temperature = 0.7F, .top_k = 20, .top_p = 0.80F, .presence_penalty = 1.5F},
};
inline constexpr std::array<TokenId, 2> kStopIds{248046, 248044};

struct ParsedToolCall {
    std::size_t index;
    std::string name;
    std::string arguments_json; // complete Python json.dumps, not XML or a JSON fragment
};

struct ParsedDelta {
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> calls;
};

// Follows decoded text through a session, in order, for log-probability accounting. `token`
// reports that the next pushed id's bytes entered the UTF-8 decoder; a control id, a stop id, an
// id after a completed call and an id without bytes never do. `decoded` reports the next `bytes`
// decoded bytes and where they went: OutputChannel::Reasoning or ::Content text, which the
// session returns in this order (content possibly a later push), or ::ToolCall, a call body that
// is never returned as text. `settled` holds when the decoder keeps no partial code point.
class DecodeObserver {
public:
    virtual void token() = 0;
    virtual void decoded(OutputChannel destination, std::size_t bytes, bool settled) = 0;

protected:
    ~DecodeObserver() = default;
};

// One generated assistant turn. The prompt already contains <think> (and </think> in off
// mode); pass generated ids only. The tokenizer must outlive the session. Tools are the same
// OpenAI schemas passed to generation. No caller-owned history or repeat decoding required.
class OutputSession {
public:
    OutputSession(const text::BytePairTokenizer& tokenizer, ReasoningMode reasoning,
                  text::pyjson::Value tools = {});
    ParsedDelta push(std::span<const TokenId> ids, DecodeObserver* observer = nullptr);
    // Flush held UTF-8 at length limit/end of stream. Idempotent; drops unfinished tool calls.
    ParsedDelta finish(DecodeObserver* observer = nullptr);

    [[nodiscard]] std::optional<TokenId> stop_token() const noexcept { return stop_token_; }
private:
    enum class Phase { Reasoning, Content, ToolCall, AfterCall, Done };
    void flush_bytes(ParsedDelta& delta, bool final, DecodeObserver* observer);
    bool close_call(ParsedDelta& delta);
    const text::BytePairTokenizer& tokenizer_;
    text::pyjson::Value tools_;
    TokenId end_think_, open_call_, end_call_;
    Phase phase_;
    std::optional<TokenId> stop_token_;
    std::size_t call_index_ = 0;
    std::string utf8_pending_, content_pending_, call_body_;
};
} // namespace ninfer::targets::qwen4
