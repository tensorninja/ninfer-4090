#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include "targets/qwen4/impl/frontend/output_session.h"
#include "targets/qwen_vl/prompt.h"
#include <ninfer/targets/qwen4/decision.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {
class Binder;
class MaterializedArtifact;
struct ObjectHandle;
} // namespace ninfer::artifact

namespace ninfer::targets::qwen4 {

// Tokenizer-addressable ids 0..248076; vocabulary rows 248077..248319 are padding.
inline constexpr std::uint32_t kTokenDomain = 248077;

// The five raw frontend resources every Qwen4 artifact embeds (no chat template: the chat is the
// Python segmented encoder that `Qwen4ChatEncoder` reimplements).
struct FrontendResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string generation_config_json;
    std::string preprocessor_config_json;
    std::string video_preprocessor_config_json;
};

struct FrontendResourcePlan {
    std::size_t tokenizer_json                 = 0;
    std::size_t tokenizer_config_json          = 0;
    std::size_t generation_config_json         = 0;
    std::size_t preprocessor_config_json       = 0;
    std::size_t video_preprocessor_config_json = 0;
};

[[nodiscard]] FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder);
[[nodiscard]] FrontendResources take_frontend_resources(artifact::MaterializedArtifact& backing,
                                                       const FrontendResourcePlan& plan);

// One round's published deltas in order, adjacent text deltas of one channel merged. Each tool
// call is its own delta.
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
    void append_call(std::string name, std::string arguments_json);
    // Adds `entry` to the last delta of its channel. Without one, its text left in an earlier
    // round, and the entry rides a new text-less delta: in front for reasoning, which precedes
    // every other output in token order, else at the end.
    void attach(TokenLogprob entry);

private:
    std::vector<OutputDelta> deltas_;
};

// Places scored tokens in the published text of their channel. A token owns the decoded bytes
// from where it began to where the decoder last settled a code point holding its bytes, so tokens
// that split a code point share one range. Its entry takes the channel those bytes went to and is
// released once that channel has published them; bytes that went into a call body route nowhere,
// and their token gets no entry.
class LogprobLedger final : public DecodeObserver {
public:
    // The entry of the token about to be fed. It is kept only if the token's bytes enter the
    // decoder (token()); `discard` drops it otherwise.
    void prepare(TokenLogprob value) { next_ = std::move(value); }
    void discard() noexcept { next_.reset(); }
    void token() override;
    void decoded(OutputChannel destination, std::size_t bytes, bool settled) override;
    // Moves every entry whose text `output` completes onto it, in token order.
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

    std::optional<TokenLogprob> next_;
    std::vector<Entry> pending_;
    std::uint64_t decoded_ = 0;
    std::array<std::uint64_t, 2> fed_{};       // per channel (reasoning, content)
    std::array<std::uint64_t, 2> published_{}; // per channel (reasoning, content)
};

// An owning prepared prompt: the Qwen-VL prompt data (ids, token types, MRoPE positions and the
// prefix-reuse identity with its boundaries), and the reasoning mode the chat was rendered with.
// A raw-id prompt has no mode and publishes every token as content.
struct PreparedPrompt : qwen_vl::PromptData {
    std::optional<ReasoningMode> reasoning;
    std::string tools_json; // the request's tool schemas as one JSON array, for call parsing
    double prepare_seconds_ = 0.0;

    [[nodiscard]] PromptSummary summary() const noexcept {
        return PromptSummary{.prompt_tokens = static_cast<std::uint32_t>(token_ids.size()),
                             .has_media     = has_media()};
    }

    [[nodiscard]] double prepare_seconds() const noexcept { return prepare_seconds_; }

    // The sampling preset of the rendered turn: efforts none and minimal render the non-thinking
    // turn whatever the thinking switch said. A raw-id prompt uses the thinking preset.
    [[nodiscard]] SamplingMode sampling_mode() const noexcept {
        return reasoning == ReasoningMode::Off ? SamplingMode::NonThinking : SamplingMode::Thinking;
    }
};

// A decision's state is a prepared prompt without a reasoning mode: the row
// [<|fim_prefix|>, state...] with its Vision items and MRoPE positions.
using DecisionPrompt  = runtime::decision::DecisionPrompt<PreparedPrompt, DecisionBranchMedia>;
using DecisionOutcome = runtime::decision::DecisionOutcome;

// A text prompt over `ids`: positions equal indices on every MRoPE axis, no boundaries. With
// `reusable` false the prompt neither continues nor leaves reusable state.
[[nodiscard]] PreparedPrompt text_prompt(std::vector<TokenId> ids, bool reusable);

// The engine's preview/commit output protocol over the Qwen4 output parser (`OutputSession` of
// impl/frontend). `preview` decides a round against the remaining budget without publishing;
// `commit_preview` publishes it. Reasoning precedes </think>; a completed tool call publishes on
// OutputChannel::ToolCall with the parser's name and arguments JSON, and no call markup reaches
// the content channel. Stop strings match within one channel's published text: a channel switch
// or a tool call ends a pending partial match, and call bodies are never matched.
class GenerationOutput {
public:
    GenerationOutput() = default;
    GenerationOutput(std::shared_ptr<const text::BytePairTokenizer> tokenizer,
                     std::optional<ReasoningMode> reasoning, text::pyjson::Value tools,
                     StopPolicy policy, OutputOptions output);

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    // As above, with `logprobs[i]` scoring `tokens[i]`. The session publishes a TokenLogprob for
    // every scored token that produces published text, on the delta that completes that text:
    // none for a control id (</think>, call markers), a stop id, a call body or text a stop
    // string stripped.
    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::span<const ops::LogprobRecord> logprobs,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview() noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept {
        return state_ ? state_->reasoning_tokens : 0U;
    }

private:
    struct State {
        std::optional<OutputSession> parser; // chat prompts
        std::string utf8_pending;            // raw-id prompts
        // Published text a stop string may still begin with, per channel (reasoning, content).
        std::array<std::string, 2> stop_pending;
        std::uint64_t decoded_bytes    = 0; // text bytes routed so far, both channels
        OutputChannel channel          = OutputChannel::Content; // of the last routed text
        std::uint32_t reasoning_tokens = 0;
        bool reasoning                 = false;
        bool terminal                  = false;
        LogprobLedger logprobs; // used once a preview passes records
    };
    struct StopMatch;

    [[nodiscard]] runtime::OutputDecision
    preview_round(std::span<const TokenId> tokens, std::span<const ops::LogprobRecord> logprobs,
                  std::uint32_t budget_remaining, FinishReason limit_reason);
    // The entry of `token` scored by `record`, before the ledger places it in published text.
    [[nodiscard]] TokenLogprob scored_token(TokenId token, const ops::LogprobRecord& record) const;
    // `ledger` (the state's own, or null) follows the decoded text of a scored round.
    void feed(State& state, PublishedOutput& out, TokenId token, std::uint32_t count,
              StopMatch* match, LogprobLedger* ledger) const;
    void finish(State& state, PublishedOutput& out, std::uint32_t count,
                LogprobLedger* ledger) const;
    void emit(State& state, PublishedOutput& out, OutputChannel channel, std::string_view text,
              std::uint32_t count, StopMatch* match) const;
    void release(State& state, PublishedOutput& out) const;

    std::shared_ptr<const text::BytePairTokenizer> tokenizer_;
    StopPolicy policy_;
    bool raw_ = false;
    // The parser holds a tokenizer reference, so states are copied and swapped, never assigned.
    std::unique_ptr<State> state_;
    std::unique_ptr<State> preview_state_;
    PublishedOutput preview_output_;
    bool previewed_ = false; // a round was previewed, which fixed `scored_`
    bool scored_    = false; // every round passes log probability records
};

// The Qwen4 frontend: chat rendering through Qwen4ChatEncoder, tokenization, image and video
// preprocessing with the reference processor's placeholder expansion, and output semantics.
// Copies share one immutable implementation.
class Frontend {
public:
    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    // System One decision layout (see decision.h). A state of only user items is their escaped
    // text (kev's rule, added tokens parsed as kev's tokenizer does) and images; any other item
    // renders the whole state through the native encoder with effort off, no tools and no
    // generation prompt, every text escaped. Throws DecisionInputError for budget errors.
    [[nodiscard]] DecisionPrompt prepare_decision(const DecisionInput& input) const;
    // Embedding layout (runtime/embedding/embedding.h, framing in embedding.h) as a decision
    // prompt whose branches are the items: the effort-off preamble, the instruction's system turn
    // and the user opener as the state, each item closed by <|im_end|> and <|endoftext|>.
    [[nodiscard]] DecisionPrompt prepare_embedding(const EmbeddingInput& input) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] std::uint32_t count_text_tokens(std::string_view text) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] GenerationOutput make_output_session(const PreparedPrompt& prompt,
                                                       const StopPolicy& caller_stop,
                                                       const OutputOptions& output = {}) const;

    class Impl;

private:
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

    std::shared_ptr<const Impl> impl_;

    friend Frontend make_frontend(const FrontendResources& resources, bool vision_enabled,
                                  std::uint32_t vision_max_tokens);
};

// The prompt contract of every Qwen4 frontend: efforts low, medium (rendered high), high and
// xhigh; none and minimal render the non-thinking turn; tool calls publish natively.
[[nodiscard]] PromptCapabilities prompt_capabilities(bool vision_enabled) noexcept;

// With `vision_enabled` false a prompt carrying media is rejected. `vision_max_tokens` caps one
// item's merged tokens to the encoder workspace the Program planned.
[[nodiscard]] Frontend make_frontend(const FrontendResources& resources,
                                     bool vision_enabled             = false,
                                     std::uint32_t vision_max_tokens = 8192);

} // namespace ninfer::targets::qwen4
