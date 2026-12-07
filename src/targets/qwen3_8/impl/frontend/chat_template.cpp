#include "targets/qwen3_8/impl/frontend/chat_template.h"

#include "artifact/sha256.h"
#include "runtime/decision/decision.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::targets::qwen3_8::frontend_internal {
namespace {

using OrderedJson = nlohmann::ordered_json;

constexpr artifact::Sha256Digest kThinkingToggleTemplateDigest{
    0xe8, 0x4f, 0x32, 0xa2, 0x3f, 0xdd, 0xa2, 0x76, 0x89, 0xf8, 0x68, 0xaa, 0x4a, 0x1a, 0x56, 0x21,
    0xf4, 0x11, 0x33, 0xe5, 0x1a, 0x48, 0xd7, 0xf3, 0xef, 0xcb, 0xea, 0x28, 0x39, 0x57, 0x42, 0x59,
};

constexpr artifact::Sha256Digest kReasoningEffortTemplateDigest{
    0xc3, 0xcf, 0x9e, 0x34, 0xab, 0xf4, 0xf9, 0xe3, 0x6c, 0x2d, 0x72, 0x16, 0x5a, 0xa9, 0xc1, 0x32,
    0xd3, 0xe2, 0xa7, 0x25, 0xb6, 0xc2, 0x58, 0x6a, 0xaa, 0x3a, 0x8a, 0xf9, 0xd7, 0xa8, 0x10, 0x41,
};

constexpr std::string_view kLowReasoningInstructions =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
    "the conclusion without unnecessary elaboration.";

constexpr std::string_view kXHighReasoningInstructions =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
    "clarity in the final answer.";

bool is_allowed_role(const std::string& role) {
    return role == "system" || role == "user" || role == "assistant" || role == "tool";
}

std::size_t leading_ascii_whitespace(const std::string& text) {
    std::size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    return begin;
}

std::string trim_ascii_whitespace(const std::string& text) {
    const std::size_t begin = leading_ascii_whitespace(text);
    std::size_t end         = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return text.substr(begin, end - begin);
}

bool starts_with(const std::string& text, std::string_view prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::optional<long> last_real_user_query(const std::vector<ChatMessage>& messages) {
    for (long i = static_cast<long>(messages.size()) - 1; i >= 0; --i) {
        const ChatMessage& message = messages[static_cast<std::size_t>(i)];
        if (message.role != "user") { continue; }
        const std::string content = trim_ascii_whitespace(message.rendered_content());
        if (!(starts_with(content, "<tool_response>") && ends_with(content, "</tool_response>"))) {
            return i;
        }
    }
    return std::nullopt;
}

std::string lstrip_newlines(std::string text) {
    std::size_t begin = 0;
    while (begin < text.size() && text[begin] == '\n') { ++begin; }
    return text.substr(begin);
}

std::string rstrip_newlines(std::string text) {
    std::size_t end = text.size();
    while (end > 0 && text[end - 1] == '\n') { --end; }
    return text.substr(0, end);
}

// Split an assistant turn into (reasoning, content) exactly as the Qwen3.8 jinja
// does when reasoning_content is not provided: reasoning is the text between the
// last <think> and the first </think>; content is everything after the last
// </think>. When there is no </think> the whole thing is content and reasoning is
// empty.
struct ThinkParts {
    std::string reasoning;
    std::string content;
};

ThinkParts derive_think_parts(const std::string& content) {
    ThinkParts parts;
    const std::size_t first_close = content.find("</think>");
    if (first_close == std::string::npos) {
        parts.content = content;
        return parts;
    }
    // reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
    std::string before          = rstrip_newlines(content.substr(0, first_close));
    const std::size_t last_open = before.rfind("<think>");
    std::string reasoning       = (last_open == std::string::npos)
                                      ? before
                                      : before.substr(last_open + std::string("<think>").size());
    parts.reasoning             = lstrip_newlines(std::move(reasoning));
    // content = content.split('</think>')[-1].lstrip('\n')
    const std::size_t last_close = content.rfind("</think>");
    parts.content = lstrip_newlines(content.substr(last_close + std::string("</think>").size()));
    return parts;
}

constexpr std::string_view kToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

std::string tojson_text(const OrderedJson& value) {
    if (value.is_array()) {
        std::string rendered = "[";
        for (std::size_t index = 0; index < value.size(); ++index) {
            if (index != 0) { rendered += ", "; }
            rendered += tojson_text(value[index]);
        }
        rendered += "]";
        return rendered;
    }
    if (value.is_object()) {
        std::string rendered = "{";
        std::size_t index    = 0;
        for (auto it = value.begin(); it != value.end(); ++it, ++index) {
            if (index != 0) { rendered += ", "; }
            rendered += OrderedJson(it.key()).dump();
            rendered += ": ";
            rendered += tojson_text(it.value());
        }
        rendered += "}";
        return rendered;
    }
    return value.dump();
}

std::string parameter_text(const OrderedJson& value) {
    if (value.is_string()) { return value.get<std::string>(); }
    return tojson_text(value);
}

// A decision transcript's arguments, or a discarded value when they are not JSON or nest deeper
// than tojson_text should recurse: client text a decision must render, never reject.
OrderedJson decision_arguments(const std::string& text) {
    constexpr int kMaxDepth = 64;

    struct TooDeep {};

    try {
        return OrderedJson::parse(
            text,
            [](int depth, nlohmann::detail::parse_event_t, OrderedJson&) {
                if (depth > kMaxDepth) { throw TooDeep{}; }
                return true;
            },
            false);
    } catch (const TooDeep&) { return OrderedJson(nlohmann::detail::value_t::discarded); }
}

// `decision`: a decision transcript's call, whose payloads are escaped and whose arguments render
// as none unless they are a JSON object.
std::string render_tool_call(const ToolCall& call, bool allow_empty_arguments, bool decision) {
    const auto payload = [decision](const std::string& text) {
        return decision ? runtime::decision::escape_decision_text(text) : text;
    };
    if (allow_empty_arguments && call.arguments_json.empty()) {
        return "<tool_call>\n<function=" + payload(call.name) + ">\n</function>\n</tool_call>";
    }
    OrderedJson args = decision ? decision_arguments(call.arguments_json)
                                : OrderedJson::parse(call.arguments_json);
    if (!args.is_object()) {
        if (!decision) { throw std::invalid_argument("tool call arguments must be a JSON object"); }
        args = OrderedJson::object();
    }

    std::string rendered;
    rendered += "<tool_call>\n<function=";
    rendered += payload(call.name);
    rendered += ">\n";
    for (auto it = args.begin(); it != args.end(); ++it) {
        rendered += "<parameter=";
        rendered += payload(it.key());
        rendered += ">\n";
        rendered += payload(parameter_text(it.value()));
        rendered += "\n</parameter>\n";
    }
    rendered += "</function>\n</tool_call>";
    return rendered;
}

std::string render_tools_system_block(const std::vector<std::string>& tool_jsons,
                                      const std::string& merged_system,
                                      std::string_view reasoning_instructions) {
    std::string rendered;
    rendered += "<|im_start|>system\n";
    if (!reasoning_instructions.empty()) {
        rendered += reasoning_instructions;
        rendered += "\n\n";
    }
    rendered += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const std::string& tool : tool_jsons) {
        rendered += "\n";
        rendered += tojson_text(OrderedJson::parse(tool));
    }
    rendered += "\n</tools>";
    rendered += std::string(kToolInstructions);
    if (!merged_system.empty()) {
        rendered += "\n\n";
        rendered += merged_system;
    }
    rendered += "<|im_end|>\n";
    return rendered;
}

std::string_view resolve_reasoning_instructions(ChatTemplateSemantics semantics,
                                                const ChatRenderOptions& options) {
    if (semantics == ChatTemplateSemantics::ThinkingToggle) {
        if (options.reasoning_effort) {
            throw std::invalid_argument("loaded chat template does not support reasoning effort");
        }
        return {};
    }
    if (!options.enable_thinking) {
        if (options.reasoning_effort) {
            throw std::invalid_argument(
                "reasoning effort cannot be combined with disabled thinking");
        }
        return {};
    }

    const ReasoningEffort effort = options.reasoning_effort.value_or(ReasoningEffort::XHigh);
    if (effort == ReasoningEffort::Low) { return kLowReasoningInstructions; }
    if (effort == ReasoningEffort::Medium) { return {}; }
    if (effort == ReasoningEffort::XHigh) { return kXHighReasoningInstructions; }
    throw std::invalid_argument("invalid reasoning effort");
}

} // namespace

bool ChatMessage::has_media() const noexcept {
    for (const ChatPart& part : parts) {
        if (part.kind != ChatPartKind::Text) { return true; }
    }
    return false;
}

std::string ChatMessage::rendered_content(bool add_vision_id, int* image_count, int* video_count,
                                          std::vector<std::size_t>* part_ends,
                                          bool escape_text) const {
    int local_images = 0;
    int local_videos = 0;
    int& images      = image_count == nullptr ? local_images : *image_count;
    int& videos      = video_count == nullptr ? local_videos : *video_count;
    std::string out;
    if (part_ends != nullptr) { part_ends->assign(parts.size(), 0); }
    // Escaped text parts wait here so that one escape sees each run of adjacent text whole.
    std::vector<std::string_view> run;
    std::size_t run_begin = 0;
    const auto flush_run  = [&] {
        if (run.empty()) { return; }
        runtime::decision::EscapedTexts escaped = runtime::decision::escape_decision_texts(run);
        if (part_ends != nullptr) {
            for (std::size_t i = 0; i < run.size(); ++i) {
                (*part_ends)[run_begin + i] = out.size() + escaped.ends[i];
            }
        }
        out += escaped.text;
        run.clear();
    };
    for (std::size_t index = 0; index < parts.size(); ++index) {
        const ChatPart& part = parts[index];
        if (escape_text && part.kind == ChatPartKind::Text) {
            if (run.empty()) { run_begin = index; }
            run.push_back(part.text);
            continue;
        }
        flush_run();
        switch (part.kind) {
        case ChatPartKind::Text:
            out += part.text;
            break;
        case ChatPartKind::Image:
            ++images;
            if (add_vision_id) { out += "Picture " + std::to_string(images) + ": "; }
            out += "<|vision_start|><|image_pad|><|vision_end|>";
            break;
        case ChatPartKind::Video:
            ++videos;
            if (add_vision_id) { out += "Video " + std::to_string(videos) + ": "; }
            out += "<|vision_start|><|video_pad|><|vision_end|>";
            break;
        }
        if (part_ends != nullptr) { (*part_ends)[index] = out.size(); }
    }
    flush_run();
    return out;
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source) {
    const artifact::Sha256Digest digest = artifact::sha256(source);
    if (digest == kThinkingToggleTemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::ThinkingToggle);
    }
    if (digest == kReasoningEffortTemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::ReasoningEffort);
    }
    throw std::invalid_argument("unsupported frontend/chat_template.jinja (sha256 " +
                                artifact::sha256_hex(digest) + ")");
}

PromptCapabilities CompiledChatTemplate::capabilities() const noexcept {
    PromptCapabilities result;
    result.enable_thinking = true;
    if (semantics_ == ChatTemplateSemantics::ReasoningEffort) {
        result.reasoning_effort.low            = true;
        result.reasoning_effort.medium         = true;
        result.reasoning_effort.xhigh          = true;
        result.reasoning_effort.default_effort = ReasoningEffort::XHigh;
    }
    return result;
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          ChatRenderOptions options) const {
    if (messages.empty()) { throw std::invalid_argument("chat messages must not be empty"); }

    const bool decision        = options.decision_transcript;
    const bool effort_template = semantics_ == ChatTemplateSemantics::ReasoningEffort;
    const std::string_view reasoning_instructions =
        decision ? std::string_view() : resolve_reasoning_instructions(semantics_, options);
    const bool has_tools         = !decision && !options.tool_jsons.empty();
    const bool generation_prompt = !decision && options.add_generation_prompt;

    const bool implicit_boundaries =
        !decision && options.prompt_cache_mode == PromptCacheMode::Implicit;
    std::vector<PromptBoundaryByteHint> boundaries;
    // Boundaries are produced in rendering order, so they arrive ascending. Two that land on the
    // same byte merge: the merged boundary publishes if either did, and a client breakpoint
    // absorbs a turn opener so it is never subject to the opener lookup window.
    const auto push_boundary = [&](PromptBoundaryKind kind, std::size_t byte_offset,
                                   bool publish) {
        if (byte_offset == 0) { return; }
        if (!boundaries.empty()) {
            PromptBoundaryByteHint& last = boundaries.back();
            if (byte_offset < last.byte_offset) {
                throw std::logic_error("prompt boundaries are not ordered");
            }
            if (byte_offset == last.byte_offset) {
                last.publish = last.publish || publish;
                if (last.kind == PromptBoundaryKind::TurnOpener &&
                    kind == PromptBoundaryKind::Explicit) {
                    last.kind = PromptBoundaryKind::Explicit;
                }
                return;
            }
        }
        boundaries.push_back({kind, byte_offset, publish});
    };

    std::size_t num_sys = 0;
    std::string merged_system;
    bool system_breakpoint = false;
    // Decision transcripts: the end of each marked leading system part in `merged_system`.
    std::vector<std::size_t> system_marks;
    std::vector<std::size_t> part_ends;
    while (num_sys < messages.size() && messages[num_sys].role == "system") {
        const ChatMessage& message = messages[num_sys];
        if (message.has_media()) {
            throw std::invalid_argument("system message cannot contain images or videos");
        }
        const std::string raw =
            message.rendered_content(false, nullptr, nullptr, &part_ends, decision);
        const std::string block = trim_ascii_whitespace(raw);
        if (!merged_system.empty() && !block.empty()) { merged_system += "\n\n"; }
        const std::size_t lead = leading_ascii_whitespace(raw);
        for (std::size_t part = 0; part < message.parts.size(); ++part) {
            if (!message.parts[part].cache_breakpoint) { continue; }
            system_breakpoint = true;
            system_marks.push_back(merged_system.size() +
                                   std::clamp(part_ends[part], lead, lead + block.size()) - lead);
        }
        merged_system += block;
        ++num_sys;
    }

    std::string rendered;
    if (has_tools) {
        rendered +=
            render_tools_system_block(options.tool_jsons, merged_system, reasoning_instructions);
    } else if (num_sys != 0) {
        if (!effort_template || !merged_system.empty() || !reasoning_instructions.empty()) {
            rendered += "<|im_start|>system\n";
            if (!reasoning_instructions.empty()) {
                rendered += reasoning_instructions;
                if (!merged_system.empty()) { rendered += "\n\n"; }
            }
            if (decision) {
                for (const std::size_t mark : system_marks) {
                    push_boundary(PromptBoundaryKind::Explicit, rendered.size() + mark, true);
                }
            }
            rendered += merged_system;
            rendered += "<|im_end|>\n";
        }
    } else if (!reasoning_instructions.empty()) {
        rendered += "<|im_start|>system\n";
        rendered += reasoning_instructions;
        rendered += "<|im_end|>\n";
    }
    if (!rendered.empty()) {
        if (implicit_boundaries) {
            push_boundary(PromptBoundaryKind::SystemTools, rendered.size(), true);
        }
        // A breakpoint on a system (developer) message lands on the system/tools boundary, which
        // is how explicit mode reaches that prefix.
        if (system_breakpoint && !decision) {
            push_boundary(PromptBoundaryKind::Explicit, rendered.size(), true);
        }
    }

    // The template rejects a conversation without a user query. A decision transcript renders it
    // with the template's own starting value, the last message index.
    const std::optional<long> last_query = last_real_user_query(messages);
    if (!last_query && !decision) {
        throw std::invalid_argument("no user query found in chat messages");
    }
    const long last_query_index = last_query.value_or(static_cast<long>(messages.size()) - 1);
    std::optional<std::size_t> stable_turn_byte_offset;
    std::optional<std::size_t> rolling_tool_byte_offset;
    std::optional<std::size_t> user_turn_byte_offset;
    bool has_completed_tool_history = false;

    int image_count = 0;
    int video_count  = 0;
    bool opener_mark = false;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& message = messages[i];
        if (i < num_sys) { continue; }
        if (message.role == "system" && !decision) {
            throw std::invalid_argument("system message must be at the beginning");
        }
        if (!is_allowed_role(message.role)) {
            throw std::invalid_argument("unsupported chat role: " + message.role);
        }
        if (message.role == "system" && message.has_media()) {
            throw std::invalid_argument("system message cannot contain images or videos");
        }
        const std::string raw     = message.rendered_content(options.add_vision_id, &image_count,
                                                             &video_count, &part_ends, decision);
        const std::string content = trim_ascii_whitespace(raw);
        // A breakpoint on the message's last part sits after the message close; one on an
        // earlier part, or any part of a decision transcript, sits at the end of that part's
        // text. Trimming the content shifts every inner offset by the leading whitespace and
        // clips it to what remains. On the final message the close is followed only by the
        // assistant opener this request appends, which is what the next turn's history
        // reproduces and where the lane keeps its turn checkpoint, so the boundary sits there and
        // is published from the completed lane at no prefill cost.
        const std::size_t lead = leading_ascii_whitespace(raw);
        std::vector<std::size_t> inner_marks;
        bool close_mark = false;
        for (std::size_t part = 0; part < message.parts.size(); ++part) {
            if (!message.parts[part].cache_breakpoint) { continue; }
            if (part + 1 == message.parts.size() && !decision) {
                close_mark = true;
                continue;
            }
            inner_marks.push_back(std::clamp(part_ends[part], lead, lead + content.size()) - lead);
        }
        if (close_mark && i + 1 == messages.size() && generation_prompt) {
            close_mark  = false;
            opener_mark = true;
        }
        // `stripped` is the length of the content prefix the rendering drops before `body_start`.
        const auto push_inner_marks = [&](std::size_t body_start, std::size_t stripped) {
            for (const std::size_t mark : inner_marks) {
                push_boundary(PromptBoundaryKind::Explicit,
                              body_start + (mark > stripped ? mark - stripped : 0), true);
            }
        };

        if (message.role == "system") {
            rendered += "<|im_start|>system\n";
            push_inner_marks(rendered.size(), 0);
            rendered += content;
            rendered += "<|im_end|>\n";
            continue;
        }
        if (message.role == "user") {
            if (static_cast<long>(i) == last_query_index && !decision) {
                user_turn_byte_offset = rendered.size();
            }
            rendered += "<|im_start|>user\n";
            push_inner_marks(rendered.size(), 0);
            rendered += content;
            rendered += "<|im_end|>\n";
            if (close_mark) { push_boundary(PromptBoundaryKind::Explicit, rendered.size(), true); }
            continue;
        }
        if (message.role == "tool") {
            if (static_cast<long>(i) > last_query_index) { has_completed_tool_history = true; }
            const bool opens_group  = i > 0 && messages[i - 1].role != "tool";
            const bool closes_group = i + 1 == messages.size() || messages[i + 1].role != "tool";
            if (opens_group) { rendered += "<|im_start|>user"; }
            rendered += "\n<tool_response>\n";
            push_inner_marks(rendered.size(), 0);
            rendered += content;
            rendered += "\n</tool_response>";
            if (closes_group) {
                rendered += "<|im_end|>\n";
            }
            if (close_mark) { push_boundary(PromptBoundaryKind::Explicit, rendered.size(), true); }
            continue;
        }

        // assistant
        std::string reasoning;
        std::string body = content;
        if (!message.reasoning_content.empty()) {
            reasoning = message.reasoning_content;
        } else if (!effort_template && !decision) {
            ThinkParts parts = derive_think_parts(content);
            reasoning        = std::move(parts.reasoning);
            body             = std::move(parts.content);
        }
        reasoning = trim_ascii_whitespace(reasoning);

        const bool preserve_thinking = options.preserve_thinking.value_or(effort_template);
        const bool keep_thinking = preserve_thinking || (static_cast<long>(i) > last_query_index);
        rendered += "<|im_start|>assistant\n";
        if (!stable_turn_byte_offset && static_cast<long>(i) > last_query_index) {
            stable_turn_byte_offset = rendered.size();
        }
        if (implicit_boundaries) {
            push_boundary(PromptBoundaryKind::TurnOpener, rendered.size(), false);
        }
        if (keep_thinking) {
            rendered += "<think>\n";
            rendered += reasoning;
            rendered += "\n</think>\n\n";
        }
        // The derived body is a suffix of the content, so a mark inside the dropped reasoning
        // clips to the body start.
        push_inner_marks(rendered.size(), content.size() - body.size());
        rendered += body;
        if (!message.tool_calls.empty()) {
            const bool body_has_text = !trim_ascii_whitespace(body).empty();
            for (std::size_t call_index = 0; call_index < message.tool_calls.size(); ++call_index) {
                if (call_index == 0) {
                    if (body_has_text) { rendered += "\n\n"; }
                } else {
                    rendered += "\n";
                }
                rendered += render_tool_call(message.tool_calls[call_index],
                                             effort_template || decision, decision);
            }
        }
        rendered += "<|im_end|>\n";
        if (close_mark) { push_boundary(PromptBoundaryKind::Explicit, rendered.size(), true); }
    }

    if (generation_prompt) {
        rendered += "<|im_start|>assistant\n";
        rolling_tool_byte_offset = rendered.size();
        if (!stable_turn_byte_offset) { stable_turn_byte_offset = rolling_tool_byte_offset; }
        if (implicit_boundaries) {
            push_boundary(PromptBoundaryKind::TurnOpener, rendered.size(), false);
        }
        if (opener_mark) { push_boundary(PromptBoundaryKind::Explicit, rendered.size(), true); }
        if (options.enable_thinking) {
            rendered += "<think>\n";
        } else {
            rendered += "<think>\n\n</think>\n\n";
        }
    }
    std::optional<std::size_t> turn_rewrite_byte_offset =
        options.prefix_checkpoint_policy == PrefixCheckpointPolicy::RollingTool &&
                has_completed_tool_history && rolling_tool_byte_offset
            ? rolling_tool_byte_offset
            : stable_turn_byte_offset;
    if (decision) { turn_rewrite_byte_offset.reset(); }
    if (turn_rewrite_byte_offset) {
        // The lane ends this request holding its turn checkpoint at the rewrite frontier, and a
        // restore deeper than that frontier would leave it nothing to rewind to. Under the
        // rolling policy the frontier is the generation opener, so nothing is cut; the stable
        // policy deliberately forgoes state past the first opener of the turn.
        std::erase_if(boundaries, [&](const PromptBoundaryByteHint& hint) {
            return hint.byte_offset > *turn_rewrite_byte_offset;
        });
        for (PromptBoundaryByteHint& hint : boundaries) {
            if (hint.kind == PromptBoundaryKind::TurnOpener &&
                hint.byte_offset == *turn_rewrite_byte_offset) {
                hint.publish = true;
            }
        }
    }
    return RenderedChat{.text                     = std::move(rendered),
                        .turn_rewrite_byte_offset = turn_rewrite_byte_offset,
                        .user_turn_byte_offset    = user_turn_byte_offset,
                        .boundaries               = std::move(boundaries)};
}

} // namespace ninfer::targets::qwen3_8::frontend_internal
