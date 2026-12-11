#pragma once

#include "ninfer/ops/token_logprob_record.h"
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
    // Inserts `delta` before the delta at `index` (at the end when `index` is size()).
    void insert(std::size_t index, OutputDelta delta);

private:
    std::vector<OutputDelta> deltas_;
};

// Follows scored tokens from their bytes to the published text of their channel. The decoder
// turns a token into decoded UTF-8 (its text bytes, a framing spelling it stands for, or nothing);
// the decoded stream is consumed in order, each byte either fed to a channel's text (whose
// published text is always a prefix of what was fed) or dropped (an author header a content kind
// discards). A token owns the decoded bytes from where it began to where the decoder last settled
// a code point that holds its bytes, so tokens that split a code point share one range. Its entry
// takes the channel and fed offsets its bytes landed on, and is released once that channel has
// published them.
class LogprobLedger {
public:
    void begin_token(TokenLogprob value);
    // `bytes` more decoded bytes; `settled` when the decoder holds no partial code point.
    void decoded(std::size_t bytes, bool settled);
    void route(OutputChannel channel, std::size_t bytes);
    void drop(std::size_t bytes) noexcept { routed_ += bytes; }
    // Moves every entry whose published text `output` completes onto a delta of its channel, in
    // token order; an entry that routed to no channel is dropped.
    void release(PublishedOutput& output);
    // At the end of output: releases every entry with published text, its range cut at what was
    // published, and drops the rest (text a stop string stripped).
    void release_terminal(PublishedOutput& output);
    // Records that `output` was published.
    void commit(const PublishedOutput& output) noexcept;

private:
    static constexpr std::uint64_t kOpen = ~std::uint64_t{0};

    struct Entry {
        TokenLogprob value;
        std::uint64_t decoded_begin = 0;
        std::uint64_t decoded_end   = kOpen;
        bool routed                 = false;
    };

    [[nodiscard]] std::uint64_t published_bytes(const PublishedOutput& output,
                                                OutputChannel channel) const noexcept;
    void attach(PublishedOutput& output, TokenLogprob value) const;

    std::vector<Entry> pending_;
    std::uint64_t decoded_ = 0;
    std::uint64_t routed_  = 0;
    std::array<std::uint64_t, 2> fed_{};
    std::array<std::uint64_t, 2> published_{};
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
//
// With log probability records, every token that produced published text gets a TokenLogprob
// (types.h) on the delta that completes it. Framing tokens that publish nothing (a message start,
// a content kind, a block end outside a tool call) and an author header the kind drops get none.
// A tool-call block reaches content as text, so its tokens (kToolCallOpen and kToolCallClose
// included) get entries whose ranges serving drops when its tool parser moves that text into a
// call, as it does for Qwen3.8.
class OutputSession {
public:
    // An empty session, held by a request that publishes no output (a System One decision).
    OutputSession() = default;
    OutputSession(std::shared_ptr<const Tokenizer> tokenizer, StopPolicy policy,
                  OutputOptions output);

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    // `logprobs` scores `tokens` element for element.
    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::span<const ops::LogprobRecord> logprobs,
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
        LogprobLedger logprobs;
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
    // The entry of `token` scored by `record`, before the ledger places it in published text.
    [[nodiscard]] TokenLogprob scored_token(TokenId token, const ops::LogprobRecord& record) const;
    // `scored`, when set, is the token's entry; the ledger takes it once text before the token
    // has settled.
    void feed_token(State& state, PublishedOutput& out, TokenId token, std::uint32_t count,
                    StopMatch* match, TokenLogprob* scored) const;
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
