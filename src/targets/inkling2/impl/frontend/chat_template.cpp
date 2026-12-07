#include "targets/inkling2/impl/frontend/chat_template.h"

#include "artifact/sha256.h"
#include "runtime/decision/decision.h"
#include "text/python_json.h"
#include "targets/inkling2/impl/frontend/utf8.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::inkling2::frontend_internal {
namespace pyjson = ninfer::text::pyjson;
namespace {

// sha256 of the checkpoint's chat_template.jinja (thinkingmachines/Inkling-2-Mini @ ed40e7da).
constexpr std::string_view kTemplateDigest =
    "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc";

constexpr std::string_view kImagePad = "<|unused_200054|>";

std::string sha256_hex(std::string_view text) {
    artifact::Sha256 hasher;
    hasher.update(std::as_bytes(std::span<const char>(text.data(), text.size())));
    const artifact::Sha256Digest digest = hasher.finish();
    std::string hex;
    for (const std::uint8_t byte : digest) {
        std::array<char, 3> pair{};
        std::snprintf(pair.data(), pair.size(), "%02x", static_cast<unsigned>(byte));
        hex += pair.data();
    }
    return hex;
}

[[noreturn]] void template_error(std::string message) {
    throw std::invalid_argument(std::move(message));
}

// Python str.isspace.
bool python_space(std::uint32_t cp) noexcept {
    return (cp >= 0x09U && cp <= 0x0DU) || (cp >= 0x1CU && cp <= 0x20U) || cp == 0x85U ||
           cp == 0xA0U || cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) || cp == 0x2028U ||
           cp == 0x2029U || cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

std::string_view python_strip(std::string_view text) {
    std::vector<Codepoint> codepoints;
    decode_utf8(text, "reasoning_effort", codepoints);
    std::size_t begin = 0;
    std::size_t end   = codepoints.size();
    while (begin < end && python_space(codepoints[begin].value)) { ++begin; }
    while (end > begin && python_space(codepoints[end - 1].value)) { --end; }
    const std::size_t first = begin < codepoints.size() ? codepoints[begin].offset : text.size();
    const std::size_t last  = end < codepoints.size() ? codepoints[end].offset : text.size();
    return text.substr(first, last - first);
}

struct Framing {
    explicit Framing(const Tokenizer& tokenizer)
        : message_user(tokenizer.token_id("<|message_user|>")),
          message_model(tokenizer.token_id("<|message_model|>")),
          message_system(tokenizer.token_id("<|message_system|>")),
          message_tool(tokenizer.token_id("<|message_tool|>")),
          content_text(tokenizer.token_id("<|content_text|>")),
          content_thinking(tokenizer.token_id("<|content_thinking|>")),
          content_xml(tokenizer.token_id("<|content_xml|>")),
          content_image(tokenizer.token_id("<|content_image|>")),
          content_invoke_tool_json(tokenizer.token_id("<|content_invoke_tool_json|>")),
          content_model_end_sampling(tokenizer.token_id("<|content_model_end_sampling|>")),
          end_message(tokenizer.token_id("<|end_message|>")),
          image_pad(tokenizer.token_id(kImagePad)) {}

    TokenId message_user;
    TokenId message_model;
    TokenId message_system;
    TokenId message_tool;
    TokenId content_text;
    TokenId content_thinking;
    TokenId content_xml;
    TokenId content_image;
    TokenId content_invoke_tool_json;
    TokenId content_model_end_sampling;
    TokenId end_message;
    TokenId image_pad;
};

// Accumulates the rendered text and its tokens together. Framing tokens enter both as their
// spelling and their id; every other byte is buffered and encoded literally at the next framing
// token, so a text run is encoded as one string exactly as HF would see it.
class Builder {
public:
    Builder(const Tokenizer& tokenizer, std::span<const std::uint32_t> image_token_counts,
            bool decision)
        : tokenizer_(tokenizer), framing_(tokenizer), image_token_counts_(image_token_counts),
          decision_(decision) {}

    const Framing& framing() const noexcept { return framing_; }

    // Whether this renders a decision transcript.
    bool decision() const noexcept { return decision_; }

    void special(TokenId id) {
        flush();
        out_.text += tokenizer_.token_bytes(id);
        out_.token_ids.push_back(id);
    }

    void text(std::string_view value) {
        out_.text += value;
        pending_ += value;
    }

    // Message text, a name or tool-call JSON: escaped in a decision transcript.
    void payload(std::string_view value) {
        if (decision_) {
            text(runtime::decision::escape_decision_text(value));
        } else {
            text(value);
        }
    }

    void image() {
        special(framing_.content_image);
        const std::uint32_t pads = image_token_counts_[out_.images.size()];
        out_.text += kImagePad;
        out_.images.push_back({.marker     = out_.token_ids.size() - 1,
                               .first_pad  = out_.token_ids.size(),
                               .pad_tokens = pads});
        out_.token_ids.insert(out_.token_ids.end(), pads, framing_.image_pad);
    }

    void boundary(ChatBoundaryKind kind, std::size_t message) {
        flush();
        out_.boundaries.push_back({.kind         = kind,
                                   .message      = message,
                                   .byte_offset  = out_.text.size(),
                                   .token_offset = out_.token_ids.size()});
    }

    RenderedChat finish() {
        flush();
        return std::move(out_);
    }

private:
    void flush() {
        if (pending_.empty()) { return; }
        tokenizer_.encode_into(pending_, AddedTokens::Literal, out_.token_ids);
        pending_.clear();
    }

    const Tokenizer& tokenizer_;
    Framing framing_;
    std::span<const std::uint32_t> image_token_counts_;
    bool decision_ = false;
    RenderedChat out_;
    std::string pending_;
};

const pyjson::DumpOptions kCompact{.sort_keys = false, .item_separator = ",", .key_separator = ":"};
const pyjson::DumpOptions kCompactSorted{
    .sort_keys = true, .item_separator = ",", .key_separator = ":"};

// The template's tool_declare block: one {description, name, parameters, type} spec per tool,
// serialized with sort_keys and compact separators.
void emit_tool_declaration(Builder& builder, const std::vector<std::string>& tool_jsons) {
    std::vector<pyjson::Value> specs;
    specs.reserve(tool_jsons.size());
    for (const std::string& tool_json : tool_jsons) {
        const pyjson::Value tool      = pyjson::parse(tool_json);
        const pyjson::Value* function = tool.is_object() ? tool.find("function") : nullptr;
        const pyjson::Value& fn       = function != nullptr ? *function : tool;
        const pyjson::Value* name     = fn.is_object() ? fn.find("name") : nullptr;
        if (name == nullptr) { template_error("tool definition has no function name"); }
        const pyjson::Value* description = fn.is_object() ? fn.find("description") : nullptr;
        const pyjson::Value* parameters  = fn.is_object() ? fn.find("parameters") : nullptr;
        const pyjson::Value* type        = tool.is_object() ? tool.find("type") : nullptr;
        specs.push_back(pyjson::Value::object({
            {"description", description != nullptr && description->truthy()
                                ? *description
                                : pyjson::Value::string("")},
            {"name", *name},
            {"parameters",
             parameters != nullptr && parameters->truthy() ? *parameters : pyjson::Value::object()},
            {"type", type != nullptr && type->truthy() ? *type : pyjson::Value::string("function")},
        }));
    }
    const Framing& framing = builder.framing();
    builder.special(framing.message_system);
    builder.text("tool_declare");
    builder.special(framing.content_xml);
    builder.text(pyjson::dumps(pyjson::Value::array(std::move(specs)), kCompactSorted));
    builder.special(framing.end_message);
}

void emit_reasoning_effort(Builder& builder, const std::optional<double>& effort) {
    const double value = effort.value_or(kDefaultReasoningEffort);
    if (value < 0.0 || value > 0.99) { template_error("reasoning_effort must be in [0.0, 0.99]"); }
    const Framing& framing = builder.framing();
    builder.special(framing.message_system);
    builder.special(framing.content_text);
    builder.text("Thinking effort level: ");
    builder.text(value == 0.0 ? std::string("0") : pyjson::float_repr(value));
    builder.special(framing.end_message);
}

TokenId role_token(const Framing& framing, std::string_view role) {
    if (role == "user") { return framing.message_user; }
    if (role == "assistant") { return framing.message_model; }
    if (role == "system") { return framing.message_system; }
    if (role == "tool") { return framing.message_tool; }
    template_error("Unknown message role: " + std::string(role));
}

// The arguments mapping the template iterates: falsy arguments render as {}, and so does anything
// but an object in a decision transcript.
pyjson::Value tool_call_arguments(const ChatToolCall& call, bool decision) {
    if (call.arguments_json.empty()) { return pyjson::Value::object(); }
    pyjson::Value arguments;
    try {
        arguments = pyjson::parse(call.arguments_json);
    } catch (const std::invalid_argument&) {
        if (decision) { return pyjson::Value::object(); }
        throw;
    }
    if (!arguments.truthy() || (decision && !arguments.is_object())) {
        return pyjson::Value::object();
    }
    if (arguments.is_string()) {
        template_error("tool call arguments must be a parsed object, not a JSON string; "
                       "canonicalize upstream");
    }
    if (!arguments.is_object()) { template_error("tool call arguments must be an object"); }
    return arguments;
}

void emit_tool_call(Builder& builder, const ChatToolCall& call) {
    const pyjson::Value arguments = tool_call_arguments(call, builder.decision());
    std::vector<const pyjson::Value::Member*> members;
    for (const pyjson::Value::Member& member : arguments.members()) { members.push_back(&member); }
    // dictsort(case_sensitive=true): Python str order, which is UTF-8 byte order.
    std::sort(members.begin(), members.end(),
              [](const auto* lhs, const auto* rhs) { return lhs->first < rhs->first; });
    std::string json = "{\"name\":";
    pyjson::dump_string(call.name, json);
    json += ",\"args\":{";
    for (std::size_t index = 0; index < members.size(); ++index) {
        if (index != 0) { json += ','; }
        pyjson::dump_string(members[index]->first, json);
        json += ':';
        pyjson::dump(members[index]->second, kCompact, json);
    }
    json += "}}";

    const Framing& framing = builder.framing();
    builder.special(framing.message_model);
    builder.payload(call.name);
    builder.special(framing.content_invoke_tool_json);
    // Every `<|name|>` in this JSON lies inside one of its strings, so escaping the text escapes
    // exactly the name, keys and values.
    builder.payload(json);
    builder.special(framing.end_message);
}

// `rtok`: the role token followed by the author name, opening each of a message's blocks.
void emit_header(Builder& builder, TokenId role, const std::string& author) {
    builder.special(role);
    builder.payload(author);
}

void emit_message(Builder& builder, const std::vector<ChatMessage>& messages, std::size_t index) {
    const ChatMessage& message = messages[index];
    const Framing& framing = builder.framing();
    const TokenId role     = role_token(framing, message.role);
    const bool assistant   = message.role == "assistant";
    const bool named       = message.name.has_value() && !message.name->empty();

    std::string author;
    if (message.role == "tool") {
        if (named) {
            author = *message.name;
        } else if (!message.tool_call_id.empty()) {
            // Every matching call of every assistant message, before or after this one.
            for (const ChatMessage& previous : messages) {
                if (previous.role != "assistant") { continue; }
                for (const ChatToolCall& call : previous.tool_calls) {
                    if (call.id == message.tool_call_id) { author += call.name; }
                }
            }
        }
    } else if (assistant && named) {
        author = *message.name;
    }

    const bool has_reasoning = !message.reasoning_content.empty();
    if (assistant && has_reasoning) {
        emit_header(builder, role, author);
        builder.special(framing.content_thinking);
        builder.payload(message.reasoning_content);
        builder.special(framing.end_message);
    }

    if (message.form == ContentForm::String &&
        (!message.content.empty() ||
         !(assistant && (!message.tool_calls.empty() || has_reasoning)))) {
        emit_header(builder, role, author);
        builder.special(framing.content_text);
        builder.payload(message.content);
        builder.special(framing.end_message);
    } else if (message.form == ContentForm::Parts) {
        const auto part_end = [&](const ChatPart& part) {
            if (builder.decision() && part.cache_breakpoint) {
                builder.boundary(ChatBoundaryKind::Breakpoint, index);
            }
        };
        for (const ChatPart& part : message.parts) {
            if (part.kind == ChatPartKind::Text) {
                emit_header(builder, role, author);
                builder.special(framing.content_text);
                builder.payload(part.text);
                part_end(part);
                builder.special(framing.end_message);
                continue;
            }
            if (message.role != "user" && message.role != "tool") {
                template_error("Image content is only supported for user and tool messages");
            }
            emit_header(builder, role, author);
            builder.image();
            part_end(part);
            builder.special(framing.end_message);
        }
    }

    if (assistant) {
        for (const ChatToolCall& call : message.tool_calls) {
            if (named && *message.name != call.name) {
                template_error("assistant name " + *message.name +
                               " does not match its tool call " + call.name);
            }
            emit_tool_call(builder, call);
        }
        builder.special(framing.content_model_end_sampling);
    }
}

} // namespace

double named_reasoning_effort(std::string_view name) {
    const std::string_view key = python_strip(name);
    if (key == "none") { return 0.0; }
    if (key == "minimal") { return 0.1; }
    if (key == "low") { return 0.2; }
    if (key == "medium") { return 0.7; }
    if (key == "high") { return 0.9; }
    if (key == "xhigh" || key == "max") { return 0.99; }
    template_error("Unknown reasoning_effort: " + std::string(name));
}

ChatTemplate::ChatTemplate(std::shared_ptr<const Tokenizer> tokenizer)
    : tokenizer_(std::move(tokenizer)) {}

ChatTemplate ChatTemplate::resolve(std::string_view source,
                                   std::shared_ptr<const Tokenizer> tokenizer) {
    if (tokenizer == nullptr) { throw std::invalid_argument("chat template needs a tokenizer"); }
    const std::string digest = sha256_hex(source);
    if (digest != kTemplateDigest) {
        throw std::invalid_argument("unsupported Inkling chat_template.jinja (sha256 " + digest +
                                    ")");
    }
    (void)Framing(*tokenizer); // every framing token must exist
    return ChatTemplate(std::move(tokenizer));
}

std::size_t ChatTemplate::image_count(const std::vector<ChatMessage>& messages) {
    std::size_t count = 0;
    for (const ChatMessage& message : messages) {
        if (message.form != ContentForm::Parts) { continue; }
        count += static_cast<std::size_t>(
            std::count_if(message.parts.begin(), message.parts.end(),
                          [](const ChatPart& part) { return part.kind == ChatPartKind::Image; }));
    }
    return count;
}

RenderedChat ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                  const ChatRenderOptions& options,
                                  std::span<const std::uint32_t> image_token_counts) const {
    // apply_chat_template's own precondition.
    if (messages.empty()) {
        template_error(
            "Cannot apply chat template to an empty conversation. Provide at least one message.");
    }
    if (image_token_counts.size() != image_count(messages)) {
        throw std::invalid_argument("image token counts do not match the prompt's image parts");
    }
    Builder builder(*tokenizer_, image_token_counts, options.decision_transcript);
    if (!options.tool_jsons.empty() && !options.decision_transcript) {
        emit_tool_declaration(builder, options.tool_jsons);
        builder.boundary(ChatBoundaryKind::ToolDeclaration, 0);
    }
    bool effort_emitted = options.decision_transcript;
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const ChatMessage& message = messages[index];
        (void)role_token(builder.framing(), message.role);
        if (!effort_emitted && message.role != "system") {
            emit_reasoning_effort(builder, options.reasoning_effort);
            builder.boundary(ChatBoundaryKind::ReasoningEffort, index);
            effort_emitted = true;
        }
        emit_message(builder, messages, index);
        builder.boundary(ChatBoundaryKind::Message, index);
    }
    if (!effort_emitted) {
        emit_reasoning_effort(builder, options.reasoning_effort);
        builder.boundary(ChatBoundaryKind::ReasoningEffort, messages.size());
    }
    return builder.finish();
}

} // namespace ninfer::targets::inkling2::frontend_internal
