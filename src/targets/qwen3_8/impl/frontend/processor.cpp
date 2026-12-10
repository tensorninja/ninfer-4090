#include "targets/qwen3_8/impl/frontend/processor.h"

#include "media/decode/decode.h"
#include "runtime/decision/decision.h"
#include "targets/qwen_vl/decision_media.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8::frontend_internal {

void adjust_rendered_boundaries_for_replacement(RenderedChat& rendered, std::size_t position,
                                                std::size_t needle_size,
                                                std::size_t replacement_size) {
    const auto adjust = [=](std::size_t& boundary) {
        const std::size_t end = position + needle_size;
        // A semantic frontier may surround a media item, but it cannot describe partial media.
        if (position < boundary && boundary < end) {
            throw std::logic_error("prompt boundary intersects a media placeholder");
        }
        if (end <= boundary) { boundary = boundary - needle_size + replacement_size; }
    };
    if (rendered.turn_rewrite_byte_offset) { adjust(*rendered.turn_rewrite_byte_offset); }
    if (rendered.user_turn_byte_offset) { adjust(*rendered.user_turn_byte_offset); }
    for (PromptBoundaryByteHint& hint : rendered.boundaries) { adjust(hint.byte_offset); }
}

namespace {

constexpr std::string_view kImagePad    = "<|image_pad|>";
constexpr std::string_view kVideoPad    = "<|video_pad|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";
constexpr TokenId kImageToken           = qwen_vl::kVisionTokenIds.image_pad;
constexpr TokenId kVideoToken           = qwen_vl::kVisionTokenIds.video_pad;

std::vector<const ChatPart*> media_parts(const std::vector<ChatMessage>& messages) {
    std::vector<const ChatPart*> out;
    for (const ChatMessage& message : messages) {
        if (message.role == "system" || message.role == "developer") {
            if (message.has_media()) {
                throw std::invalid_argument("system message cannot contain images or videos");
            }
            continue;
        }
        if (message.role != "user" && message.role != "assistant" && message.role != "tool") {
            throw std::invalid_argument("unsupported chat role: " + message.role);
        }
        for (const ChatPart& part : message.parts) {
            if (part.kind != ChatPartKind::Text) { out.push_back(&part); }
        }
    }
    return out;
}

RenderedChat expand_placeholders(RenderedChat rendered, const std::vector<VisionItem>& items) {
    std::size_t search = 0;
    for (const VisionItem& item : items) {
        const std::string_view needle =
            item.modality == PromptModality::Image ? kImagePad : kVideoPad;
        const std::size_t position       = rendered.text.find(needle, search);
        const std::string_view other =
            item.modality == PromptModality::Image ? kVideoPad : kImagePad;
        const std::size_t other_position = rendered.text.find(other, search);
        if (position == std::string::npos ||
            (other_position != std::string::npos && other_position < position)) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        const std::string replacement = qwen_vl::placeholder_text(item);
        adjust_rendered_boundaries_for_replacement(rendered, position, needle.size(),
                                                   replacement.size());
        rendered.text.replace(position, needle.size(), replacement);
        search = position + replacement.size();
    }
    if (rendered.text.find(kImagePad, search) != std::string::npos ||
        rendered.text.find(kVideoPad, search) != std::string::npos) {
        throw std::invalid_argument("rendered chat has unbound vision placeholders");
    }
    return rendered;
}

void validate_special_token(const text::BytePairTokenizer& tokenizer, std::string_view text,
                            int expected) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1 || ids.front() != expected) {
        throw std::invalid_argument(
            "Qwen3.8 tokenizer vision token IDs do not match model contract");
    }
}

} // namespace

EncodedChat encode_rendered_chat(const text::BytePairTokenizer& tokenizer,
                                 const RenderedChat& rendered) {
    EncodedChat encoded;
    text::SegmentedEncoding encoding = tokenizer.encode_segmented(rendered.text);
    const std::size_t prompt_tokens = encoding.ids().size();
    const auto encode_boundary = [&](std::size_t byte_offset, bool allow_full_prompt,
                                     std::string_view name) {
        if (byte_offset > rendered.text.size()) {
            throw std::logic_error(std::string(name) + " byte offset exceeds rendered chat");
        }
        // Tokenizers can merge across a byte cut. Relating the prefix's own encoding to the
        // complete encoding is what makes a byte frontier safe as model-state identity.
        text::SegmentedEncoding::PrefixRelation prefix;
        try {
            prefix = encoding.prefix(byte_offset);
        } catch (const std::invalid_argument&) {
            throw std::logic_error(std::string(name) + " cannot be tokenized independently");
        }
        if (!prefix.exact || prefix.common_tokens == 0 ||
            (!allow_full_prompt && prefix.common_tokens >= prompt_tokens)) {
            throw std::logic_error(std::string(name) + " is not an exact token prefix");
        }
        if (prefix.common_tokens > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error(std::string(name) + " token boundary exceeds uint32");
        }
        return static_cast<std::uint32_t>(prefix.common_tokens);
    };
    // A client byte cut has no token-alignment guarantee. The longest common prefix of its own
    // encoding with the complete encoding is the deepest exact token prefix at or before the
    // cut, which is what the boundary snaps back to.
    const auto snap_boundary = [&](std::size_t byte_offset) -> std::uint32_t {
        if (byte_offset > rendered.text.size()) {
            throw std::logic_error("explicit boundary byte offset exceeds rendered chat");
        }
        std::size_t common = 0;
        try {
            common = encoding.prefix(byte_offset).common_tokens;
        } catch (const std::invalid_argument&) { return 0; }
        if (common > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("explicit token boundary exceeds uint32");
        }
        return static_cast<std::uint32_t>(common);
    };
    if (rendered.turn_rewrite_byte_offset) {
        encoded.turn_rewrite_boundary =
            encode_boundary(*rendered.turn_rewrite_byte_offset, false, "turn rewrite prefix");
    }
    if (rendered.user_turn_byte_offset && *rendered.user_turn_byte_offset > 0) {
        encoded.user_turn_boundary =
            encode_boundary(*rendered.user_turn_byte_offset, false, "user turn prefix");
    }
    encoded.boundaries.reserve(rendered.boundaries.size());
    for (const PromptBoundaryByteHint& hint : rendered.boundaries) {
        // Do not derive one boundary from another: every template byte cut must independently
        // satisfy tokenizer prefix stability.
        const bool explicit_cut    = hint.kind == PromptBoundaryKind::Explicit;
        const std::uint32_t depth = explicit_cut
                                        ? snap_boundary(hint.byte_offset)
                                        : encode_boundary(hint.byte_offset, true, "prompt boundary");
        if (depth == 0) { continue; }
        if (!encoded.boundaries.empty()) {
            PromptBoundary& last = encoded.boundaries.back();
            if (depth < last.depth) {
                if (explicit_cut) { continue; }
                throw std::logic_error("prompt boundaries are not ordered");
            }
            if (depth == last.depth) {
                last.publish = last.publish || hint.publish;
                if (last.kind == PromptBoundaryKind::TurnOpener && explicit_cut) {
                    last.kind = PromptBoundaryKind::Explicit;
                }
                continue;
            }
        }
        encoded.boundaries.push_back({.depth = depth, .kind = hint.kind, .publish = hint.publish});
    }
    encoded.input_ids = encoding.release_ids();
    return encoded;
}

Processor::Processor(const text::BytePairTokenizer& tokenizer,
                     const CompiledChatTemplate& chat_template, mq::PreprocessOptions options)
    : tokenizer_(tokenizer), chat_template_(chat_template), options_(std::move(options)) {
    mq::validate_options(options_);
    validate_special_token(tokenizer_, kImagePad, kImageToken);
    validate_special_token(tokenizer_, kVideoPad, kVideoToken);
}

qwen_vl::PromptData Processor::process(const std::vector<ChatMessage>& messages,
                                       ChatRenderOptions render_options) const {
    const std::vector<const ChatPart*> parts = media_parts(messages);
    if (parts.size() > options_.max_media_items) {
        throw mq::PreprocessError(mq::PreprocessErrorKind::BudgetExceeded,
                                  "media item count exceeds processor budget");
    }
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options));
    const media::decode::Policy policy = mq::decode_policy(options_);
    qwen_vl::PromptData output;
    output.vision_items.reserve(parts.size());
    mq::PreprocessStats stats;
    stats.media_items = parts.size();
    for (const ChatPart* part : parts) {
        mq::PreparedMedia media;
        try {
            media = part->kind == ChatPartKind::Image
                        ? mq::prepare_image(media::decode::decode_image(part->media.bytes, policy),
                                            ImageDetail::High, options_, stats)
                        : mq::prepare_video(part->media.bytes, options_, policy, stats);
        } catch (const media::decode::Error& error) {
            if (error.kind() == media::decode::ErrorKind::BudgetExceeded) {
                throw mq::PreprocessError(mq::PreprocessErrorKind::BudgetExceeded, error.what());
            }
            throw;
        }
        qwen_vl::append_media(output, std::move(media), part->media.bytes);
    }

    rendered                     = expand_placeholders(std::move(rendered), output.vision_items);
    EncodedChat encoded          = encode_rendered_chat(tokenizer_, rendered);
    output.token_ids             = std::move(encoded.input_ids);
    output.identity.turn_rewrite_boundary = encoded.turn_rewrite_boundary;
    output.identity.user_turn_boundary    = encoded.user_turn_boundary;
    output.identity.boundaries            = std::move(encoded.boundaries);
    qwen_vl::finish_prompt(output, stats, options_);
    return output;
}

namespace {

// A state of only user items: each run of adjacent text escaped as one string, and each image as
// the chat template's single-pad placeholder, with an Explicit hint after every marked part.
RenderedChat render_user_state(std::span<const ContentPart* const> parts) {
    RenderedChat rendered;
    std::vector<std::string_view> run;
    std::vector<bool> run_marks;
    const auto mark = [&](std::size_t byte_offset) {
        rendered.boundaries.push_back(
            {.kind = PromptBoundaryKind::Explicit, .byte_offset = byte_offset, .publish = true});
    };
    const auto flush_run = [&] {
        const runtime::decision::EscapedTexts escaped =
            runtime::decision::escape_decision_texts(run);
        for (std::size_t i = 0; i < run.size(); ++i) {
            if (run_marks[i]) { mark(rendered.text.size() + escaped.ends[i]); }
        }
        rendered.text += escaped.text;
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
        rendered.text += kVisionStart;
        rendered.text += kImagePad;
        rendered.text += kVisionEnd;
        if (part->cache_breakpoint) { mark(rendered.text.size()); }
    }
    flush_run();
    return rendered;
}

// The template messages of a state holding a non-user item. Calls join the assistant turn they
// follow, or open one with no content; outputs are tool turns. A custom call's arguments are
// {"input": its input}.
std::vector<ChatMessage> transcript_messages(std::span<const DecisionItem> state) {
    std::vector<ChatMessage> messages;
    messages.reserve(state.size());
    bool calls_attach = false;
    for (const DecisionItem& item : state) {
        if (item.kind == DecisionItemKind::FunctionCall ||
            item.kind == DecisionItemKind::CustomToolCall) {
            if (!calls_attach) { messages.push_back({.role = "assistant"}); }
            calls_attach = true;
            std::string arguments =
                item.kind == DecisionItemKind::FunctionCall
                    ? item.arguments
                    : nlohmann::ordered_json::object({{"input", item.arguments}})
                          .dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
            messages.back().tool_calls.push_back(
                {.id = item.call_id, .name = item.name, .arguments_json = std::move(arguments)});
            continue;
        }
        ChatMessage& message = messages.emplace_back();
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
        message.parts.reserve(item.parts.size());
        for (const ContentPart& part : item.parts) {
            ChatPart& target        = message.parts.emplace_back(part.kind == ContentPartKind::Text
                                                                     ? ChatPart::text_part(part.text)
                                                                     : ChatPart::image({}));
            target.cache_breakpoint = part.cache_breakpoint;
        }
        calls_attach = item.kind == DecisionItemKind::Assistant;
    }
    return messages;
}

} // namespace

ProcessedDecisionState process_decision_state(const text::BytePairTokenizer& tokenizer,
                                              const CompiledChatTemplate& chat_template,
                                              TokenId state_token, const DecisionInput& input,
                                              const mq::PreprocessOptions& options) {
    ProcessedDecisionState result;
    qwen_vl::PromptData& output = result.input;
    std::vector<const ContentPart*> images;
    for (const DecisionItem& item : input.state) {
        for (const ContentPart& part : item.parts) {
            if (part.kind == ContentPartKind::Image) { images.push_back(&part); }
        }
    }
    mq::PreprocessStats stats;
    stats.media_items = images.size();
    mq::enforce_budget(stats, options);
    if (!images.empty()) { validate_special_token(tokenizer, kImagePad, kImageToken); }

    const std::optional<std::vector<const ContentPart*>> user_parts =
        runtime::decision::user_state_parts(input.state);
    RenderedChat rendered =
        user_parts
            ? render_user_state(*user_parts)
            : chat_template.render(transcript_messages(input.state),
                                   {.add_generation_prompt = false, .decision_transcript = true});

    const media::decode::Policy policy = mq::decode_policy(options);
    output.vision_items.reserve(images.size());
    for (std::size_t index = 0; index < images.size(); ++index) {
        const ContentPart& part = *images[index];
        qwen_vl::append_media(output,
                              qwen_vl::prepare_decision_image(part, index, options, policy, stats),
                              part.image.bytes);
    }
    rendered            = expand_placeholders(std::move(rendered), output.vision_items);
    EncodedChat encoded = encode_rendered_chat(tokenizer, rendered);
    output.token_ids.reserve(encoded.input_ids.size() + 1);
    output.token_ids.push_back(state_token);
    output.token_ids.insert(output.token_ids.end(), encoded.input_ids.begin(),
                            encoded.input_ids.end());
    // Only a user-only (TypeSafe) state may be truncated; a transcript keeps its framing whole.
    result.discarded_state_tokens = runtime::decision::admit_state(
        output.token_ids, user_parts ? input.overflow : DecisionStateOverflow::Reject,
        !images.empty());
    // Encoded boundaries are ascending and past the first token, so past the delimiter here.
    for (const PromptBoundary& boundary : encoded.boundaries) {
        const std::uint32_t depth = boundary.depth + 1;
        if (depth > output.token_ids.size()) { break; }
        result.cache_breakpoints.push_back(depth);
    }
    qwen_vl::finish_prompt(output, stats, options);
    return result;
}

} // namespace ninfer::targets::qwen3_8::frontend_internal
