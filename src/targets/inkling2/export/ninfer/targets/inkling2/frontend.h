#pragma once

#include "ninfer/types.h"
#include "artifact/sha256.h"
#include <ninfer/targets/inkling2/decision.h>
#include <ninfer/targets/inkling2/image.h>
#include <ninfer/targets/inkling2/startup_features.h>
#include "targets/inkling2/impl/frontend/output_session.h"
#include <ninfer/targets/inkling2/frontend_resources.h>

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2 {

namespace frontend_internal {
class Tokenizer;
class ChatTemplate;
} // namespace frontend_internal

using OutputSession   = frontend_internal::OutputSession;
using PublishedOutput = frontend_internal::PublishedOutput;

// One content-addressed prompt boundary: the rendered prefix [0, depth) ends after a complete
// template block, so a later prompt that renders the same prefix may continue its state.
// `publish` marks the end of the shared preamble (tool declaration, system messages and the
// reasoning-effort block), the prefix other conversations are expected to share; a request that
// prefills through it publishes its state there.
struct PromptBoundary {
    std::uint32_t depth = 0;
    bool publish        = false;
};

struct ImageIdentity {
    std::uint32_t first_pad;
    artifact::Sha256Digest digest;
    bool operator==(const ImageIdentity&) const = default;
};

// An owning prepared prompt. The token row holds the expanded chat rendering, or the
// caller's raw ids. `boundaries` ascend strictly inside the prompt; `reusable` is false when the
// caller withheld prefix identity, in which case nothing is published or reused.
struct PreparedPrompt {
    std::vector<TokenId> token_ids;
    std::vector<PromptBoundary> boundaries;
    std::vector<ImageIdentity> media;
    std::vector<PatchImage> images; // parallel to media; never retained in a prefix ledger
    artifact::Sha256Digest preprocessing_digest{}; // decision preprocessing profile
    bool reusable           = true;
    double prepare_seconds_ = 0.0;

    [[nodiscard]] PromptSummary summary() const noexcept {
        return PromptSummary{.prompt_tokens = static_cast<std::uint32_t>(token_ids.size()),
                             .has_media     = has_media()};
    }

    [[nodiscard]] bool has_media() const noexcept { return !media.empty(); }
    [[nodiscard]] double prepare_seconds() const noexcept { return prepare_seconds_; }
};

// The Inkling2 frontend: chat rendering, tokenization and output semantics. Copies share one
// immutable implementation.
class Frontend {
public:
    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;
    [[nodiscard]] DecisionPrompt prepare_decision(const DecisionInput& input) const;
    // Embedding layout (runtime/embedding/embedding.h) as a decision prompt whose branches are the
    // items. Throws DecisionInputError for budget errors.
    [[nodiscard]] DecisionPrompt prepare_embedding(const EmbeddingInput& input) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] std::uint32_t count_text_tokens(std::string_view text) const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                    const StopPolicy& caller_stop,
                                                    const OutputOptions& output = {}) const;

    class Impl;

private:
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

    std::shared_ptr<const Impl> impl_;

    friend Frontend make_frontend(const FrontendResources& resources,
                                  std::shared_ptr<const frontend_internal::Tokenizer> tokenizer,
                                  StartupFeatures features);
};

// `tokenizer` is the load-time tokenizer built from the same resources.
[[nodiscard]] Frontend make_frontend(const FrontendResources& resources,
                                     std::shared_ptr<const frontend_internal::Tokenizer> tokenizer,
                                     StartupFeatures features = {});

} // namespace ninfer::targets::inkling2
