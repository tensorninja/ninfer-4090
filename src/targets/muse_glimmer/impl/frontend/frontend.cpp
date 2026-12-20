#include "ninfer/targets/muse_glimmer/frontend.h"

#include <ninfer/targets/muse_glimmer/embedding.h>

#include <nlohmann/json.hpp>

#include <array>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::muse_glimmer {

ModelSamplingDefaults sampling_defaults(std::string_view generation_config_json) {
    const auto config = nlohmann::json::parse(generation_config_json);
    const SamplingPreset preset{.temperature = config.at("temperature").get<float>(),
                                .top_k       = config.at("top_k").get<int>(),
                                .top_p       = config.at("top_p").get<float>()};
    return {preset, preset};
}

PromptCapabilities prompt_capabilities(bool vision_enabled) noexcept {
    return {.enable_thinking  = false,
            .reasoning_effort = {.low            = true,
                                 .medium         = true,
                                 .xhigh          = true,
                                 .high           = true,
                                 .default_effort = ReasoningEffort::XHigh},
            .tool_call_format = ToolCallFormat::Native,
            .media_input      = vision_enabled};
}

Frontend::Frontend(FrontendResources resources, bool vision_enabled,
                   std::string_view processor_config, std::uint32_t vision_max_tokens)
    : tokenizer_(std::make_shared<const text::BytePairTokenizer>(resources)),
      vision_enabled_(vision_enabled), vision_max_tokens_(vision_max_tokens) {
    if (vision_enabled_) { media::muse_glimmer::validate_processor(processor_config); }
    if (!tokenizer_->uses_o200k_split() || !tokenizer_->has_exact_token_domain(202048) ||
        tokenizer_->default_stop_token_ids() != std::vector<TokenId>{kEos, kEot}) {
        throw std::invalid_argument("invalid Muse Glimmer tokenizer or generation config");
    }
    for (const auto& [id, spelling] : {std::pair{kBos, "<|begin_of_text|>"},
                                       {kEos, "<|end_of_text|>"},
                                       {kEom, "<|eom|>"},
                                       {kEot, "<|eot|>"},
                                       {kStart, "<|start|>"},
                                       {kMessage, "<|message|>"},
                                       {kVideo, "<|video|>"},
                                       {kPatch, "<|patch|>"}}) {
        if (!tokenizer_->is_special_token(id) || tokenizer_->decode_token_bytes(id) != spelling) {
            throw std::invalid_argument(std::string("invalid Muse Glimmer control token: ") +
                                        spelling);
        }
    }
    // The state delimiter is <|begin_of_text|>; the others are reserved tokens 9 to 12.
    constexpr std::array<TokenId, 5> kDelimiterIds{kBos, 200009, 200010, 200011, 200012};
    std::size_t role = 0;
    delimiters_ =
        runtime::decision::resolve_delimiters(kDecisionDelimiterNames, [&](std::string_view name) {
            const TokenId id = tokenizer_->token_id(name);
            if (id != kDelimiterIds[role++] || !tokenizer_->is_special_token(id)) {
                throw std::invalid_argument("unexpected Muse Glimmer decision delimiter: " +
                                            std::string(name));
            }
            return id;
        });
    const auto encode = [&](std::string_view text) { return tokenizer_->encode(text); };
    embedding_framing_ =
        runtime::embedding::Framing{.preamble     = encode(kEmbeddingPreamble),
                                    .system_open  = encode(kEmbeddingSystemOpen),
                                    .system_close = encode(kEmbeddingSystemClose),
                                    .user_open    = encode(kEmbeddingUserOpen),
                                    .item_close   = encode(kEmbeddingItemClose),
                                    .pooling      = tokenizer_->token_id(kEmbeddingPoolingToken)};
    if (embedding_framing_.preamble != std::vector<TokenId>{kBos} ||
        embedding_framing_.item_close != std::vector<TokenId>{kEot} ||
        embedding_framing_.pooling != kEos) {
        throw std::invalid_argument("unexpected Muse Glimmer embedding framing ids");
    }
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> ids,
                                        bool allow_prefix_identity) const {
    for (const auto id : ids) {
        if (!tokenizer_->is_valid_token(id)) {
            throw std::invalid_argument("prompt token outside the Muse Glimmer vocabulary");
        }
    }
    PreparedPrompt result;
    result.token_ids = std::move(ids);
    result.reusable  = allow_prefix_identity;
    return result;
}

std::uint32_t Frontend::count_tokens(PromptInput input) const {
    return prepare(std::move(input)).summary().prompt_tokens;
}

std::uint32_t Frontend::count_text_tokens(std::string_view text) const {
    return static_cast<std::uint32_t>(tokenizer_->encode(text).size());
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    return muse_glimmer::prompt_capabilities(vision_enabled_);
}

} // namespace ninfer::targets::muse_glimmer
