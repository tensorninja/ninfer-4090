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

private:
    std::vector<OutputDelta> deltas_;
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
    };
    struct StopMatch;

    void feed(State& state, PublishedOutput& out, TokenId token, std::uint32_t count,
              StopMatch* match) const;
    void finish(State& state, PublishedOutput& out, std::uint32_t count) const;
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
