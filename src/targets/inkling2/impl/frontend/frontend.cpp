#include <ninfer/targets/inkling2/frontend.h>
#include "media/decode/decode.h"

#include "targets/inkling2/impl/frontend/chat_template.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::inkling2 {

namespace {

runtime::decision::Delimiters decision_delimiters(const frontend_internal::Tokenizer& tokenizer) {
    return runtime::decision::resolve_delimiters(
        kDecisionDelimiterNames, [&](std::string_view name) {
            const TokenId id = tokenizer.token_id(name);
            if (!tokenizer.is_special(id) || id < 200011 || id > 200015 ||
                kDecisionDelimiterNames[id - 200011] != name) {
                throw std::invalid_argument("unexpected Inkling2 decision delimiter: " +
                                            std::string(name));
            }
            return id;
        });
}

} // namespace

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources,
         std::shared_ptr<const frontend_internal::Tokenizer> tokenizer_in,
         StartupFeatures features_in)
        : tokenizer(std::move(tokenizer_in)),
          chat(frontend_internal::ChatTemplate::resolve(resources.chat_template_jinja, tokenizer)),
          features(features_in), delimiters(decision_delimiters(*tokenizer)) {}

    std::shared_ptr<const frontend_internal::Tokenizer> tokenizer;
    frontend_internal::ChatTemplate chat;
    StartupFeatures features;
    runtime::decision::Delimiters delimiters;
};

namespace {

using Clock = std::chrono::steady_clock;

// The template's reasoning effort for the public options: `none` without thinking, the
// template's named level for an explicit effort, and the template default otherwise.
std::optional<double> reasoning_effort(const PromptOptions& options) {
    if (!options.enable_thinking) { return frontend_internal::named_reasoning_effort("none"); }
    if (!options.reasoning_effort) { return std::nullopt; }
    if (const auto* number = std::get_if<double>(&options.reasoning_effort->value)) {
        return *number;
    }
    switch (std::get<ReasoningEffort::Level>(options.reasoning_effort->value)) {
    case ReasoningEffort::None:
        return frontend_internal::named_reasoning_effort("none");
    case ReasoningEffort::Minimal:
        return frontend_internal::named_reasoning_effort("minimal");
    case ReasoningEffort::High:
        return frontend_internal::named_reasoning_effort("high");
    case ReasoningEffort::Max:
        return frontend_internal::named_reasoning_effort("max");
    case ReasoningEffort::Low:
        return frontend_internal::named_reasoning_effort("low");
    case ReasoningEffort::Medium:
        return frontend_internal::named_reasoning_effort("medium");
    case ReasoningEffort::XHigh:
        return frontend_internal::named_reasoning_effort("xhigh");
    }
    return std::nullopt;
}

std::vector<frontend_internal::ChatMessage> chat_messages(const std::vector<ChatMessage>& input,
                                                          bool preserve_thinking) {
    std::vector<frontend_internal::ChatMessage> out;
    out.reserve(input.size());
    const auto open_turn =
        std::find_if(input.rbegin(), input.rend(), [](const ChatMessage& message) {
            return message.role == "user";
        }).base();
    for (const ChatMessage& message : input) {
        frontend_internal::ChatMessage converted;
        converted.role              = message.role;
        if (preserve_thinking ||
            out.size() >= static_cast<std::size_t>(open_turn - input.begin())) {
            converted.reasoning_content = message.reasoning_content;
        }
        converted.tool_call_id      = message.tool_call_id;
        for (const ToolCall& call : message.tool_calls) {
            converted.tool_calls.push_back(frontend_internal::ChatToolCall{
                .id = call.id, .name = call.name, .arguments_json = call.arguments_json});
        }
        if (message.parts.empty()) {
            converted.form = frontend_internal::ContentForm::Absent;
        } else if (message.parts.size() == 1 &&
                   message.parts.front().kind == MessagePartKind::Text) {
            converted.form    = frontend_internal::ContentForm::String;
            converted.content = message.parts.front().text;
        } else {
            converted.form = frontend_internal::ContentForm::Parts;
            for (const MessagePart& part : message.parts) {
                converted.parts.push_back(
                    frontend_internal::ChatPart{.kind = part.kind == MessagePartKind::Media
                                                            ? frontend_internal::ChatPartKind::Image
                                                            : frontend_internal::ChatPartKind::Text,
                                                .text = part.text});
            }
        }
        out.push_back(std::move(converted));
    }
    return out;
}

media::decode::Image decode_prompt_image(std::span<const std::uint8_t> bytes) {
    return media::decode::decode_image(
        bytes, {.image_alpha = media::decode::AlphaBackground::Checkerboard8});
}

std::uint64_t image_cells(const media::decode::Image& image) {
    return (1ULL + (image.width - 1) / 40) * (1ULL + (image.height - 1) / 40);
}

// The content identity of a decoded image: its dimensions and RGB8 pixels.
artifact::Sha256Digest image_digest(const media::decode::Image& image) {
    artifact::Sha256 hash;
    const std::array<std::uint32_t, 2> dimensions{static_cast<std::uint32_t>(image.width),
                                                  static_cast<std::uint32_t>(image.height)};
    hash.update(std::as_bytes(std::span(dimensions)));
    hash.update(std::as_bytes(std::span(image.rgb)));
    return hash.finish();
}

void charge_cells(std::uint64_t cells, std::uint32_t& remaining) {
    if (cells > remaining) {
        throw media::decode::Error(media::decode::ErrorKind::BudgetExceeded,
                                   "images exceed the Inkling2 Vision token budget");
    }
    remaining -= static_cast<std::uint32_t>(cells);
}

std::uint32_t prepare_image(std::span<const std::uint8_t> bytes, std::uint32_t& remaining,
                            PreparedPrompt* prompt) {
    auto image       = decode_prompt_image(bytes);
    const auto cells = image_cells(image);
    charge_cells(cells, remaining);
    if (prompt) {
        prompt->media.push_back({0, image_digest(image)});
        prompt->images.push_back(preprocess_rgb(image.rgb, image.width, image.height));
    }
    return static_cast<std::uint32_t>(cells);
}

frontend_internal::RenderedChat render(const Frontend::Impl& impl, const PromptInput& input,
                                       PreparedPrompt* prompt) {
    if (input.messages.empty()) { throw std::invalid_argument("prompt has no messages"); }
    frontend_internal::ChatRenderOptions options;
    options.tool_jsons       = input.options.tool_jsons;
    options.reasoning_effort = reasoning_effort(input.options);
    std::vector<std::uint32_t> counts;
    std::uint32_t remaining = impl.features.vision_max_tokens;
    for (const auto& message : input.messages) {
        for (const auto& part : message.parts) {
            if (part.kind != MessagePartKind::Media) { continue; }
            if (!impl.features.vision) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "Vision is disabled for this Engine");
            }
            if (part.media.kind != MediaKind::Image) {
                throw std::invalid_argument("Inkling2 supports still images only");
            }
            try {
                counts.push_back(prepare_image(part.media.bytes, remaining, prompt));
            } catch (const media::decode::Error& error) {
                throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
            }
        }
    }
    return impl.chat.render(chat_messages(input.messages, input.options.preserve_thinking), options,
                            counts);
}

artifact::Sha256Digest decision_state_digest(const PreparedPrompt& state,
                                             const runtime::decision::Delimiters& delimiters) {
    artifact::Sha256 hash;
    constexpr std::string_view domain = "inkling2.decision-state.rgb8.checker8.cell40.v1";
    hash.update(std::as_bytes(std::span(domain)));
    const std::array roles{delimiters.state, delimiters.question, delimiters.option_open,
                           delimiters.option_close, delimiters.decide};
    hash.update(std::as_bytes(std::span(roles)));
    const std::array counts{static_cast<std::uint32_t>(state.token_ids.size()),
                            static_cast<std::uint32_t>(state.media.size())};
    hash.update(std::as_bytes(std::span(counts)));
    hash.update(std::as_bytes(std::span(state.token_ids)));
    for (const ImageIdentity& image : state.media) {
        hash.update(std::as_bytes(std::span(&image.first_pad, 1)));
        hash.update(std::as_bytes(std::span(image.digest)));
    }
    return hash.finish();
}

void append_decision_image(const DecisionPart& part, const frontend_internal::Tokenizer& tokenizer,
                           std::uint32_t& remaining, PreparedPrompt& state) {
    const auto index = state.media.size();
    if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia,
                                 "decision state supports images, not video");
    }
    std::uint32_t cells;
    try {
        cells = prepare_image(part.image.bytes, remaining, &state);
    } catch (const media::decode::Error& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::BudgetExceeded, error.what());
    } catch (const std::invalid_argument& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
    } catch (const std::runtime_error& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
    state.token_ids.push_back(tokenizer.token_id("<|content_image|>"));
    state.media.back().first_pad = static_cast<std::uint32_t>(state.token_ids.size());
    state.token_ids.insert(state.token_ids.end(), cells, tokenizer.token_id("<|unused_200054|>"));
}

// The question images of one decision, prepared like state images into distinct items. An
// image repeating an earlier question image or a state image (content digest) is charged
// against the Vision budget, which continues from the state's, only once.
class DecisionBranchImages {
public:
    DecisionBranchImages(const frontend_internal::Tokenizer& tokenizer, std::uint32_t remaining,
                         const PreparedPrompt& state, DecisionBranchMedia& media)
        : tokenizer_(tokenizer), remaining_(remaining), state_(state), media_(media) {}

    runtime::decision::BranchImage add(const DecisionPart& part, std::size_t index) {
        if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
            throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia,
                                     "decision questions support images, not video");
        }
        std::uint32_t item  = 0;
        std::uint32_t cells = 0;
        try {
            media::decode::Image image          = decode_prompt_image(part.image.bytes);
            const artifact::Sha256Digest digest = image_digest(image);
            cells                               = static_cast<std::uint32_t>(image_cells(image));
            const auto known                    = std::ranges::find(digests_, digest);
            if (known != digests_.end()) {
                item = static_cast<std::uint32_t>(known - digests_.begin());
            } else {
                const auto in_state =
                    std::ranges::find_if(state_.media, [&](const ImageIdentity& media) {
                        return media.digest == digest;
                    });
                if (in_state == state_.media.end()) { charge_cells(cells, remaining_); }
                item = static_cast<std::uint32_t>(digests_.size());
                digests_.push_back(digest);
                media_.state_images.push_back(
                    in_state == state_.media.end()
                        ? -1
                        : static_cast<std::int32_t>(in_state - state_.media.begin()));
                media_.images.push_back(preprocess_rgb(image.rgb, image.width, image.height));
            }
        } catch (const media::decode::Error& error) {
            throw DecisionMediaError(index,
                                     error.kind() == media::decode::ErrorKind::BudgetExceeded
                                         ? DecisionMediaErrorKind::BudgetExceeded
                                         : DecisionMediaErrorKind::InvalidMedia,
                                     error.what());
        } catch (const std::invalid_argument& error) {
            throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
        } catch (const std::runtime_error& error) {
            throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
        }
        runtime::decision::BranchImage out;
        out.tokens.reserve(static_cast<std::size_t>(cells) + 1);
        out.tokens.push_back(tokenizer_.token_id("<|content_image|>"));
        out.tokens.insert(out.tokens.end(), cells, tokenizer_.token_id("<|unused_200054|>"));
        out.first = 1;
        out.count = cells;
        out.item  = item;
        return out;
    }

private:
    const frontend_internal::Tokenizer& tokenizer_;
    std::uint32_t remaining_;
    const PreparedPrompt& state_;
    DecisionBranchMedia& media_;
    std::vector<artifact::Sha256Digest> digests_;
};

} // namespace

PreparedPrompt Frontend::prepare(PromptInput input) const {
    const auto start = Clock::now();
    PreparedPrompt prompt;
    frontend_internal::RenderedChat rendered = render(*impl_, input, &prompt);
    prompt.token_ids = std::move(rendered.token_ids);
    if (prompt.token_ids.empty()) { throw std::invalid_argument("prompt rendered no tokens"); }
    if (prompt.token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32");
    }
    std::uint32_t previous = 0;
    for (std::size_t i = 0; i < rendered.images.size(); ++i) {
        prompt.media[i].first_pad = static_cast<std::uint32_t>(rendered.images[i].first_pad);
    }
    for (const frontend_internal::ChatBoundary& boundary : rendered.boundaries) {
        const auto depth = static_cast<std::uint32_t>(boundary.token_offset);
        if (depth <= previous || depth > prompt.token_ids.size()) { continue; }
        prompt.boundaries.push_back(PromptBoundary{
            .depth   = depth,
            .publish = boundary.kind == frontend_internal::ChatBoundaryKind::ReasoningEffort});
        previous = depth;
    }
    prompt.prepare_seconds_ = std::chrono::duration<double>(Clock::now() - start).count();
    return prompt;
}

std::uint32_t Frontend::count_tokens(PromptInput input) const {
    return static_cast<std::uint32_t>(render(*impl_, input, nullptr).token_ids.size());
}

DecisionPrompt Frontend::prepare_decision(const DecisionInput& input) const {
    const auto start = Clock::now();
    const std::optional<std::vector<const DecisionPart*>> parts =
        runtime::decision::user_state_parts(input.state);
    if (!parts) { throw DecisionInputError("conversation and tool items are not supported yet"); }
    const auto images = std::ranges::count_if(
        *parts, [](const DecisionPart* part) { return part->kind == DecisionPartKind::Image; });
    const std::size_t all_images = runtime::decision::count_images(input);
    if (all_images != 0 && !impl_->features.vision) {
        throw RequestError(RequestErrorKind::Unavailable, "Vision is disabled for this Engine");
    }
    if (all_images > runtime::decision::kMaxImages) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "a decision holds at most 128 images");
    }
    const auto& tokenizer = *impl_->tokenizer;
    DecisionPrompt prompt;
    auto& state = prompt.state;
    state.token_ids.push_back(impl_->delimiters.state);
    std::uint32_t remaining = impl_->features.vision_max_tokens;
    std::string text;
    const auto flush_text = [&] {
        tokenizer.encode_into(runtime::decision::escape_decision_text(text),
                              frontend_internal::AddedTokens::Literal, state.token_ids);
        text.clear();
    };
    for (const DecisionPart* part : *parts) {
        if (part->kind == DecisionPartKind::Text) {
            text += part->text;
        } else {
            flush_text();
            append_decision_image(*part, tokenizer, remaining, state);
        }
    }
    flush_text();
    prompt.summary.discarded_state_tokens =
        runtime::decision::admit_state(state.token_ids, input.overflow, images != 0);
    prompt.summary.images        = static_cast<std::uint32_t>(images);
    prompt.summary.vision_tokens = impl_->features.vision_max_tokens - remaining;
    DecisionBranchImages branch_images(tokenizer, remaining, state, prompt.branch_media);
    runtime::decision::layout_decision_branches(
        [&](std::string_view run) {
            return tokenizer.encode(run, frontend_internal::AddedTokens::Literal);
        },
        [&](const DecisionPart& part, std::size_t index) { return branch_images.add(part, index); },
        impl_->delimiters, input, state.token_ids.size(), state.media.size(), prompt);
    state.preprocessing_digest = decision_state_digest(state, impl_->delimiters);
    prompt.prepare_seconds     = std::chrono::duration<double>(Clock::now() - start).count();
    state.prepare_seconds_     = prompt.prepare_seconds;
    return prompt;
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    if (token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    for (const TokenId id : token_ids) {
        if (!impl_->tokenizer->is_valid(id)) {
            throw std::invalid_argument("prompt token " + std::to_string(id) +
                                        " is outside the Inkling2 vocabulary");
        }
    }
    PreparedPrompt prompt;
    prompt.token_ids = std::move(token_ids);
    prompt.reusable  = allow_prefix_identity;
    return prompt;
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    return PromptCapabilities{
        .enable_thinking  = true,
        .reasoning_effort = {.low     = true,
                             .medium  = true,
                             .xhigh   = true,
                             .minimal = true,
                             .high    = true,
                             .max     = true,
                             .numeric = true},
        .tool_call_format = ToolCallFormat::Inkling,
        .media_input      = impl_->features.vision,
    };
}

std::uint32_t Frontend::count_text_tokens(std::string_view text) const {
    return static_cast<std::uint32_t>(
        impl_->tokenizer->encode(text, frontend_internal::AddedTokens::Literal).size());
}

OutputSession Frontend::make_output_session(const PreparedPrompt&, const StopPolicy& caller_stop,
                                            const OutputOptions& output) const {
    return OutputSession(impl_->tokenizer,
                         frontend_internal::merge_stop_policy(*impl_->tokenizer, caller_stop),
                         output);
}

Frontend make_frontend(const FrontendResources& resources,
                       std::shared_ptr<const frontend_internal::Tokenizer> tokenizer,
                       StartupFeatures features) {
    return Frontend(
        std::make_shared<const Frontend::Impl>(resources, std::move(tokenizer), features));
}

} // namespace ninfer::targets::inkling2
