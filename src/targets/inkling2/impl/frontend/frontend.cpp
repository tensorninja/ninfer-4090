#include <ninfer/targets/inkling2/frontend.h>

#include <ninfer/targets/inkling2/embedding.h>

#include "runtime/embedding/embedding.h"
#include "media/decode/decode.h"

#include "targets/inkling2/impl/frontend/chat_template.h"
#include "text/python_json.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <span>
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

runtime::embedding::Framing embedding_framing(const frontend_internal::Tokenizer& tokenizer) {
    const auto ids = [&](std::span<const std::string_view> names) {
        std::vector<TokenId> out;
        out.reserve(names.size());
        for (const std::string_view name : names) { out.push_back(tokenizer.token_id(name)); }
        return out;
    };
    return runtime::embedding::Framing{.system_open  = ids(kEmbeddingSystemOpen),
                                       .system_close = ids(kEmbeddingSystemClose),
                                       .user_open    = ids(kEmbeddingUserOpen),
                                       .item_close   = ids(kEmbeddingItemClose),
                                       .pooling      = tokenizer.token_id(kEmbeddingPoolingToken)};
}

} // namespace

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources,
         std::shared_ptr<const frontend_internal::Tokenizer> tokenizer_in,
         StartupFeatures features_in)
        : tokenizer(std::move(tokenizer_in)),
          chat(frontend_internal::ChatTemplate::resolve(resources.chat_template_jinja, tokenizer)),
          features(features_in), delimiters(decision_delimiters(*tokenizer)),
          framing(embedding_framing(*tokenizer)) {}

    std::shared_ptr<const frontend_internal::Tokenizer> tokenizer;
    frontend_internal::ChatTemplate chat;
    StartupFeatures features;
    runtime::decision::Delimiters delimiters;
    runtime::embedding::Framing framing;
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

// The decision preprocessing profile: image preprocessing and delimiter IDs. Tokens and images
// are not part of it; a state prefix's own identity names them.
artifact::Sha256Digest decision_profile_digest(const runtime::decision::Delimiters& delimiters) {
    artifact::Sha256 hash;
    constexpr std::string_view domain = "inkling2.decision-state.rgb8.checker8.cell40.v1";
    hash.update(std::as_bytes(std::span(domain)));
    const std::array roles{delimiters.state, delimiters.question, delimiters.option_open,
                           delimiters.option_close, delimiters.decide};
    hash.update(std::as_bytes(std::span(roles)));
    return hash.finish();
}

// Preprocesses one state image into `state` and returns its pad count.
std::uint32_t prepare_decision_image(const ContentPart& part, std::uint32_t& remaining,
                                     PreparedPrompt& state) {
    const auto index = state.media.size();
    if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia,
                                 "decision state supports images, not video");
    }
    try {
        return prepare_image(part.image.bytes, remaining, &state);
    } catch (const media::decode::Error& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::BudgetExceeded, error.what());
    } catch (const std::invalid_argument& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
    } catch (const std::runtime_error& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
}

// A state of only user items: each run of adjacent text escaped as one literal string and each
// image as `<|content_image|>` and its pads. A text breakpoint snaps back to the last token that
// ends at or before its byte; an image breakpoint follows the image's last pad.
void append_user_state(std::span<const ContentPart* const> parts,
                       const frontend_internal::Tokenizer& tokenizer, std::uint32_t& remaining,
                       PreparedPrompt& state, std::vector<std::uint32_t>& breakpoints) {
    std::vector<TokenId>& tokens = state.token_ids;
    std::vector<std::string_view> run;
    std::vector<bool> run_marks;
    const auto flush_run = [&] {
        const runtime::decision::EscapedTexts escaped =
            runtime::decision::escape_decision_texts(run);
        std::size_t token = tokens.size();
        tokenizer.encode_into(escaped.text, frontend_internal::AddedTokens::Literal, tokens);
        // Literal byte-level BPE spells the run exactly, so token byte lengths locate the cut.
        std::size_t bytes = 0;
        for (std::size_t i = 0; i < run.size(); ++i) {
            if (!run_marks[i]) { continue; }
            while (token < tokens.size() &&
                   bytes + tokenizer.token_bytes(tokens[token]).size() <= escaped.ends[i]) {
                bytes += tokenizer.token_bytes(tokens[token]).size();
                ++token;
            }
            breakpoints.push_back(static_cast<std::uint32_t>(token));
        }
        run.clear();
        run_marks.clear();
    };
    for (const ContentPart* part : parts) {
        if (part->kind == ContentPartKind::Text) {
            run.push_back(part->text);
            run_marks.push_back(part->cache_breakpoint);
            continue;
        }
        flush_run();
        const std::uint32_t cells = prepare_decision_image(*part, remaining, state);
        tokens.push_back(tokenizer.token_id("<|content_image|>"));
        state.media.back().first_pad = static_cast<std::uint32_t>(tokens.size());
        tokens.insert(tokens.end(), cells, tokenizer.token_id("<|unused_200054|>"));
        if (part->cache_breakpoint) {
            breakpoints.push_back(static_cast<std::uint32_t>(tokens.size()));
        }
    }
    flush_run();
}

// The template messages of a state holding a non-user item. Calls join the assistant turn they
// follow, or open one with no content; outputs are tool turns whose author the template resolves
// from their call. A custom call's arguments are {"input": its input}.
std::vector<frontend_internal::ChatMessage>
transcript_messages(std::span<const DecisionItem> state) {
    namespace fi = frontend_internal;
    std::vector<fi::ChatMessage> messages;
    messages.reserve(state.size());
    bool calls_attach = false;
    for (const DecisionItem& item : state) {
        if (item.kind == DecisionItemKind::FunctionCall ||
            item.kind == DecisionItemKind::CustomToolCall) {
            if (!calls_attach) { messages.push_back({.role = "assistant"}); }
            calls_attach = true;
            std::string arguments;
            if (item.kind == DecisionItemKind::FunctionCall) {
                arguments = item.arguments;
            } else {
                arguments = "{\"input\":";
                ninfer::text::pyjson::dump_string(item.arguments, arguments);
                arguments += '}';
            }
            messages.back().tool_calls.push_back(
                {.id = item.call_id, .name = item.name, .arguments_json = std::move(arguments)});
            continue;
        }
        fi::ChatMessage& message = messages.emplace_back();
        switch (item.kind) {
        case DecisionItemKind::User:
            message.role = "user";
            break;
        case DecisionItemKind::Developer:
            message.role = "system";
            break;
        case DecisionItemKind::Assistant:
            message.role = "assistant";
            break;
        default:
            message.role         = "tool";
            message.tool_call_id = item.call_id;
            break;
        }
        // A list of parts renders as a single string content does; a part list keeps each
        // part's breakpoint.
        message.form = item.parts.empty() ? fi::ContentForm::Absent : fi::ContentForm::Parts;
        for (const ContentPart& part : item.parts) {
            message.parts.push_back({.kind             = part.kind == ContentPartKind::Image
                                                             ? fi::ChatPartKind::Image
                                                             : fi::ChatPartKind::Text,
                                     .text             = part.text,
                                     .cache_breakpoint = part.cache_breakpoint});
        }
        calls_attach = item.kind == DecisionItemKind::Assistant;
    }
    // Except for an assistant's lone empty text before its calls, which as a string renders
    // nothing.
    for (fi::ChatMessage& message : messages) {
        if (!message.tool_calls.empty() && message.parts.size() == 1 &&
            message.parts.front().kind == fi::ChatPartKind::Text &&
            message.parts.front().text.empty()) {
            message.form = fi::ContentForm::Absent;
            message.parts.clear();
        }
    }
    return messages;
}

// The question images of one decision, prepared like state images into distinct items. An
// image repeating an earlier question image or a state image (content digest) is charged
// against the Vision budget, which continues from the state's, only once.
class DecisionBranchImages {
public:
    DecisionBranchImages(const frontend_internal::Tokenizer& tokenizer, std::uint32_t remaining,
                         const PreparedPrompt& state, DecisionBranchMedia& media)
        : tokenizer_(tokenizer), remaining_(remaining), state_(state), media_(media) {}

    runtime::decision::BranchImage add(const ContentPart& part, std::size_t index) {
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
    std::size_t images = 0;
    for (const DecisionItem& item : input.state) {
        images +=
            static_cast<std::size_t>(std::ranges::count_if(item.parts, [](const ContentPart& part) {
                return part.kind == ContentPartKind::Image;
            }));
    }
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
    prompt.cache_key  = input.cache_key;
    prompt.cache_mode = input.cache_mode;
    auto& state       = prompt.state;
    state.token_ids.push_back(impl_->delimiters.state);
    std::uint32_t remaining = impl_->features.vision_max_tokens;
    std::vector<std::uint32_t> breakpoints;
    const std::optional<std::vector<const ContentPart*>> user_parts =
        runtime::decision::user_state_parts(input.state);
    if (user_parts) {
        append_user_state(*user_parts, tokenizer, remaining, state, breakpoints);
    } else {
        std::vector<std::uint32_t> pads;
        pads.reserve(images);
        for (const DecisionItem& item : input.state) {
            for (const ContentPart& part : item.parts) {
                if (part.kind == ContentPartKind::Image) {
                    pads.push_back(prepare_decision_image(part, remaining, state));
                }
            }
        }
        const frontend_internal::RenderedChat rendered = impl_->chat.render(
            transcript_messages(input.state), {.decision_transcript = true}, pads);
        state.token_ids.insert(state.token_ids.end(), rendered.token_ids.begin(),
                               rendered.token_ids.end());
        for (std::size_t i = 0; i < rendered.images.size(); ++i) {
            state.media[i].first_pad = static_cast<std::uint32_t>(rendered.images[i].first_pad + 1);
        }
        for (const frontend_internal::ChatBoundary& boundary : rendered.boundaries) {
            if (boundary.kind == frontend_internal::ChatBoundaryKind::Breakpoint) {
                breakpoints.push_back(static_cast<std::uint32_t>(boundary.token_offset + 1));
            }
        }
    }
    // Only a user-only (TypeSafe) state may be truncated; a transcript keeps its framing whole.
    prompt.summary.discarded_state_tokens = runtime::decision::admit_state(
        state.token_ids, user_parts ? input.overflow : DecisionStateOverflow::Reject, images != 0);
    for (const std::uint32_t depth : breakpoints) {
        if (depth > state.token_ids.size()) { break; }
        if (depth > 1 &&
            (prompt.cache_breakpoints.empty() || depth > prompt.cache_breakpoints.back())) {
            prompt.cache_breakpoints.push_back(depth);
        }
    }
    prompt.summary.images        = static_cast<std::uint32_t>(images);
    prompt.summary.vision_tokens = impl_->features.vision_max_tokens - remaining;
    DecisionBranchImages branch_images(tokenizer, remaining, state, prompt.branch_media);
    runtime::decision::layout_decision_branches(
        [&](std::string_view run) {
            return tokenizer.encode(run, frontend_internal::AddedTokens::Literal);
        },
        [&](const ContentPart& part, std::size_t index) { return branch_images.add(part, index); },
        impl_->delimiters, input, state.token_ids.size(), state.media.size(), prompt);
    state.preprocessing_digest = decision_profile_digest(impl_->delimiters);
    prompt.prepare_seconds     = std::chrono::duration<double>(Clock::now() - start).count();
    state.prepare_seconds_     = prompt.prepare_seconds;
    return prompt;
}

DecisionPrompt Frontend::prepare_embedding(const EmbeddingInput& input) const {
    const auto start         = Clock::now();
    const std::size_t images = runtime::embedding::count_images(input);
    if (images != 0 && !impl_->features.vision) {
        throw RequestError(RequestErrorKind::Unavailable, "Vision is disabled for this Engine");
    }
    if (images > runtime::embedding::kMaxImages) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "an embedding request holds at most 128 images");
    }
    const auto& tokenizer                       = *impl_->tokenizer;
    const runtime::decision::TextEncoder encode = [&](std::string_view run) {
        return tokenizer.encode(run, frontend_internal::AddedTokens::Literal);
    };
    DecisionPrompt prompt;
    auto& state     = prompt.state;
    state.token_ids = runtime::embedding::layout_state(encode, impl_->framing, input.instruction);
    DecisionBranchImages item_images(tokenizer, impl_->features.vision_max_tokens, state,
                                     prompt.branch_media);
    runtime::embedding::layout_items(
        encode,
        [&](const ContentPart& part, std::size_t index) { return item_images.add(part, index); },
        impl_->framing, input, state.token_ids.size(), prompt);
    prompt.prepare_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    state.prepare_seconds_ = prompt.prepare_seconds;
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
        .reasoning_effort = {.low            = true,
                             .medium         = true,
                             .xhigh          = true,
                             .minimal        = true,
                             .high           = true,
                             .max            = true,
                             .numeric        = true,
                             .default_effort = ReasoningEffort::High},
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
