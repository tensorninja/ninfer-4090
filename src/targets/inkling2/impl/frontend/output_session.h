#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2::frontend_internal {

// The spellings with which a tool-call block reaches the content channel. Serving's
// InklingToolCallStream parses them back into calls.
inline constexpr std::string_view kToolCallOpen  = "<|content_invoke_tool_json|>";
inline constexpr std::string_view kToolCallClose = "<|end_message|>";

// One round's published deltas in order, adjacent deltas of one channel merged. A round can
// cross any number of blocks, so the count is unbounded.
class PublishedOutput {
public:
    using const_iterator = std::vector<OutputDelta>::const_iterator;
    using iterator       = std::vector<OutputDelta>::iterator;

    [[nodiscard]] bool empty() const noexcept { return deltas_.empty(); }

    [[nodiscard]] std::size_t size() const noexcept { return deltas_.size(); }

    [[nodiscard]] iterator begin() noexcept { return deltas_.begin(); }

    [[nodiscard]] iterator end() noexcept { return deltas_.end(); }

    [[nodiscard]] const_iterator begin() const noexcept { return deltas_.begin(); }

    [[nodiscard]] const_iterator end() const noexcept { return deltas_.end(); }

    void clear() noexcept { deltas_.clear(); }

    void append(OutputChannel channel, std::string_view text);

private:
    std::vector<OutputDelta> deltas_;
};

// Sampling defaults from generation_config.json. Inkling has one sampling preset for every
// reasoning effort, so both modes carry it.
[[nodiscard]] ModelSamplingDefaults sampling_defaults(std::string_view generation_config_json);

// The caller's stop policy with the model's eos_token_id added unless excluded, validated
// against the vocabulary, duplicates removed.
[[nodiscard]] StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller);

// Maps generated tokens to published channels with the semantics of vLLM's Inkling parser.
// A model message is a sequence of typed blocks, each closed by <|end_message|>:
//
//   <|message_model|>[author]<|content_thinking|>...   -> reasoning
//   <|message_model|>[author]<|content_text|>...       -> content (also invoke_tool_text and
//                                                         tool_error)
//   <|message_model|>[author]<|content_invoke_tool_json|>{"name":..,"args":{..}}
//                                                       -> content, framed by kToolCallOpen and
//                                                          kToolCallClose for the tool parser
//
// The author header after <|message_model|> is dropped once a content kind follows; a header
// that a block end (or the end of output) closes instead is published as content, as is text
// outside any block. Inside a block only <|end_message|> and <|content_model_end_sampling|>
// are structure. Every other added token is text and publishes its spelling, because vLLM's
// parser reads special-preserving detokenized text; `preserve_special_tokens` therefore changes
// nothing. `raw` publishes every token's spelling on the content channel.
// Text is decoded per channel run with UTF-8 held across tokens; a run that a framing token or
// the end of output breaks inside a code point ends in one U+FFFD.
//
// The session follows the engine's preview/commit protocol: `preview` decides a round against
// the remaining budget without publishing, `commit_preview` publishes it. Stop strings match
// within one channel's published text; a channel switch ends a pending partial match.
class OutputSession {
public:
    // An empty session, held by a request that publishes no output (a System One decision).
    OutputSession() = default;
    OutputSession(std::shared_ptr<const Tokenizer> tokenizer, StopPolicy policy,
                  OutputOptions output);

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview() noexcept;
    // Tokens of thinking blocks, from <|content_thinking|> through its <|end_message|>.
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;

    enum class Block : std::uint8_t { Idle, Header, Text, Reasoning, ToolCall };

    struct State {
        Block block = Block::Idle;
        std::string header;       // author header held until the block kind decides it
        std::string utf8_pending; // bytes of an incomplete code point
        std::array<std::string, 2> stop_pending;
        std::uint64_t decoded_bytes    = 0;
        std::uint32_t reasoning_tokens = 0;
        OutputChannel channel          = OutputChannel::Content; // of the last published text
        bool terminal                  = false;
    };

private:
    struct StopMatch;

    enum class TokenRole : std::uint8_t {
        Ordinary,
        MessageStart,
        TextKind,
        ThinkingKind,
        ToolCallKind,
        BlockEnd,
        OtherAdded,
    };

    [[nodiscard]] TokenRole role(TokenId token) const noexcept;
    void feed_token(State& state, PublishedOutput& out, TokenId token, std::uint32_t count,
                    StopMatch* match) const;
    void route_text(State& state, PublishedOutput& out, std::string_view text, std::uint32_t count,
                    StopMatch* match) const;
    void flush_utf8(State& state, PublishedOutput& out, bool final, std::uint32_t count,
                    StopMatch* match) const;
    void emit(State& state, PublishedOutput& out, OutputChannel channel, std::string_view text,
              std::uint32_t count, StopMatch* match) const;
    void terminalize(State& state, PublishedOutput& out, std::uint32_t count) const;

    std::shared_ptr<const Tokenizer> tokenizer_;
    StopPolicy policy_;
    bool raw_              = false;
    TokenId message_model_ = 0;
    TokenId content_text_  = 0;
    TokenId invoke_text_   = 0;
    TokenId tool_error_    = 0;
    TokenId thinking_      = 0;
    TokenId invoke_json_   = 0;
    TokenId end_message_   = 0;
    TokenId end_sampling_  = 0;

    State state_;
    State preview_state_;
    PublishedOutput preview_output_;
    bool preview_ready_ = false;
};

} // namespace ninfer::targets::inkling2::frontend_internal
