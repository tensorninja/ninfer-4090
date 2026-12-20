#pragma once

#include "ninfer/types.h"
#include "media/muse_glimmer/preprocess.h"
#include "runtime/contract/types.h"
#include "runtime/embedding/embedding.h"
#include "text/byte_level_bpe.h"
#include "text/python_json.h"
#include <ninfer/targets/muse_glimmer/decision.h>

#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::targets::muse_glimmer {

inline constexpr TokenId kBos = 200000, kEos = 200001, kEom = 200007, kEot = 200008,
                         kStart = 200022, kMessage = 200023, kVideo = 200091, kPatch = 200092;
using FrontendResources = text::TokenizerResources;
using PublishedOutput   = std::vector<OutputDelta>;

struct PlaceholderRun {
    std::uint32_t token_begin, count, feature_row, group; // item-relative feature row
};

struct MediaSpan {
    std::uint32_t first_token, token_count; // including delimiters and timestamps
    MediaKind kind;
    media::muse_glimmer::Item item;
    std::vector<PlaceholderRun> runs;
};

struct PromptBoundary {
    std::uint32_t depth;
    bool publish;
};

struct PreparedPrompt {
    std::vector<TokenId> token_ids;
    std::vector<MediaSpan> media;
    std::vector<PromptBoundary> boundaries;
    std::vector<text::pyjson::Value> tools;
    bool chat               = false;
    bool reusable           = true;
    double prepare_seconds_ = 0.0;

    [[nodiscard]] bool has_media() const noexcept { return !media.empty(); }

    [[nodiscard]] PromptSummary summary() const noexcept {
        return {static_cast<std::uint32_t>(token_ids.size()), has_media()};
    }

    [[nodiscard]] double prepare_seconds() const noexcept { return prepare_seconds_; }
};

class OutputSession {
public:
    OutputSession();
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;
    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::span<const ops::LogprobRecord> logprobs,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview() noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;

private:
    friend class Frontend;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] ModelSamplingDefaults sampling_defaults(std::string_view generation_config_json);
[[nodiscard]] PromptCapabilities prompt_capabilities(bool vision_enabled = false) noexcept;

class Frontend {
public:
    explicit Frontend(FrontendResources resources, bool vision_enabled = false,
                      std::string_view processor_config = {},
                      std::uint32_t vision_max_tokens   = 8192);
    // As in Transformers, omitted means today's local date. An empty date omits the line.
    [[nodiscard]] PreparedPrompt
    prepare(PromptInput input, std::optional<std::string_view> current_date = std::nullopt) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> ids,
                                                bool allow_prefix_identity = true) const;
    // A System One decision (runtime/decision/decision.h): the state row [<|begin_of_text|>,
    // compact system turn, ...]. A user-only state continues an open user turn with its items'
    // text kev-escaped and encoded with added-token parsing, as the trainer encodes it; any other
    // state renders its items as the chat template renders their messages, each turn closed.
    // Images become `<|image_start|>`, one `<|patch|>` per row and `<|image_end|>`.
    [[nodiscard]] DecisionPrompt prepare_decision(const DecisionInput& input) const;
    // An embedding (runtime/embedding/embedding.h, framing in embedding.h) as a decision prompt
    // whose branches are the items. Item images follow the question-image policy: each distinct
    // image is preprocessed at its native resolution and encoded once.
    [[nodiscard]] DecisionPrompt prepare_embedding(const EmbeddingInput& input) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] std::uint32_t count_text_tokens(std::string_view text) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                    const StopPolicy& caller_stop,
                                                    const OutputOptions& output = {}) const;

    [[nodiscard]] const text::BytePairTokenizer& tokenizer() const noexcept { return *tokenizer_; }

private:
    std::shared_ptr<const text::BytePairTokenizer> tokenizer_;
    bool vision_enabled_;
    std::uint32_t vision_max_tokens_;
    runtime::decision::Delimiters delimiters_;
    runtime::embedding::Framing embedding_framing_;
};

} // namespace ninfer::targets::muse_glimmer
