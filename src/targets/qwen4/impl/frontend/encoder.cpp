#include "targets/qwen4/impl/frontend/encoder.h"
#include "targets/qwen4/impl/frontend/protocol.h"

#include <algorithm>
#include <numeric>
#include <unordered_map>

namespace ninfer::targets::qwen4 {
namespace {
using namespace protocol;
using text::pyjson::dumps;

std::string as_text(const Value& v) { return v.is_string() ? v.text() : dumps(v); }

std::string reasoning_text(const Value& v) {
    if (v.kind() == Kind::Null) { return {}; }
    if (v.kind() != Kind::Array) { return as_text(v); }
    std::string s;
    for (const auto& p : v.items()) {
        const auto& type = field(p, "type");
        s += p.is_object() && (type.kind() == Kind::Null || type.text() == "text")
                 ? string_field(p, "text")
                 : as_text(p);
    }
    return s;
}

std::string mode_name(ReasoningMode mode) {
    switch (mode) {
    case ReasoningMode::Off:
        return "off";
    case ReasoningMode::Low:
        return "low";
    case ReasoningMode::High:
        return "high";
    case ReasoningMode::XHigh:
        return "xhigh";
    }
    throw std::invalid_argument("invalid Qwen4 reasoning mode");
}

std::vector<std::size_t> message_order(const std::vector<Value>& messages) {
    std::vector<std::size_t> order(messages.size());
    std::iota(order.begin(), order.end(), 0);
    std::unordered_map<std::string, std::size_t> calls;
    const auto call_id = [](const Value& v) {
        // Protocol ids are normally strings. Python also matches integer ids to their spelling.
        if (v.kind() == Kind::Bool) { return std::string(v.as_bool() ? "True" : "False"); }
        return as_text(v);
    };
    const auto result_id = [&](std::size_t i) -> const Value& {
        const auto* id = messages[i].find("tool_call_id");
        return id ? *id : field(messages[i], "id");
    };
    for (std::size_t i = 0; i < order.size();) {
        const auto role = string_field(messages[i], "role");
        if (role == "assistant") {
            calls.clear();
            for (const auto& tc : field(messages[i], "tool_calls").items()) {
                const auto& id = field(tc, "id");
                if (id.kind() != Kind::Null) { calls.try_emplace(call_id(id), calls.size()); }
            }
        }
        if (role != "tool") {
            ++i;
            continue;
        }
        const auto begin = i;
        bool resolved    = true;
        while (i < order.size() && field(messages[i], "role").text() == "tool") {
            const auto& id = result_id(i++);
            resolved &= id.kind() != Kind::Null && calls.contains(call_id(id));
        }
        if (resolved) {
            std::stable_sort(order.begin() + begin, order.begin() + i, [&](auto a, auto b) {
                return calls.at(call_id(result_id(a))) < calls.at(call_id(result_id(b)));
            });
        }
    }
    return order;
}

struct Part {
    std::string bytes;
    bool scaffold = false;
    std::optional<MediaKind> media;
    std::size_t index = 0;
    bool breakpoint   = false; // a client cache breakpoint ends this part
};

std::vector<Part> content_parts(const Value& content) {
    if (content.kind() == Kind::Null) { return {}; }
    if (content.kind() != Kind::Array) { return {{as_text(content)}}; }
    std::vector<Part> parts;
    for (const auto& p : content.items()) {
        const auto type = field(p, "type").text();
        if (p.is_string() || type == "text") {
            const Value* mark = p.is_string() ? nullptr : p.find("cache_breakpoint");
            parts.push_back({.bytes      = p.is_string() ? p.text() : string_field(p, "text"),
                             .breakpoint = mark != nullptr && mark->kind() == Kind::Bool &&
                                           mark->as_bool()});
        } else if (type == "image" || type == "image_url") {
            parts.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true, MediaKind::Image,
                             parts.size()});
        } else if (type == "video" || type == "video_url") {
            parts.push_back({"<|vision_start|><|video_pad|><|vision_end|>", true, MediaKind::Video,
                             parts.size()});
        } else if (type == "audio" || type == "audio_url") {
            parts.push_back({"<|audio_start|><|audio_pad|><|audio_end|>", true});
        } else {
            throw std::invalid_argument("unsupported Qwen4 content part: " + type);
        }
    }
    return parts;
}

struct Writer {
    const text::BytePairTokenizer& tokenizer;
    EncodedChat& chat;
    std::vector<TokenId>* labels;

    void segment(std::string_view bytes, bool special, bool trainable = false) {
        if (bytes.empty()) { return; }
        const auto ids = tokenizer.encode(bytes, {.parse_added_tokens = special});
        chat.ids.insert(chat.ids.end(), ids.begin(), ids.end());
        if (!labels) { return; }
        if (trainable) {
            labels->insert(labels->end(), ids.begin(), ids.end());
        } else {
            labels->insert(labels->end(), ids.size(), -100);
        }
    }

    void tools_block(const Value& tools) {
        segment(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou "
            "are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            true);
        for (const auto& t : tools.items()) {
            if (!t.is_object()) { throw std::invalid_argument("expected a function schema"); }
            const auto* fn = t.find("function");
            if (fn && field(t, "type").text() == "function") {
                segment(dumps(t), false);
            } else {
                segment(dumps(Value::object(
                            {{"type", Value::string("function")}, {"function", fn ? *fn : t}})),
                        false);
            }
            segment("\n", true);
        }
        segment("</tools>\n\nIf you choose to call a function, use exactly this format:\n", true);
        segment("<tool_call>\n", true);
        segment("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</"
                "parameter>\n</function>\n",
                false);
        segment("</tool_call>", true);
    }

    void tool_call(const Value& tc) {
        const auto& nested = field(tc, "function");
        const auto& fn     = nested.is_object() ? nested : tc;
        std::string body   = "<function=" + string_field(fn, "name") + ">\n";
        const auto& raw    = field(fn, "arguments");
        auto append_params = [&](const Value& obj) {
            if (!obj.is_object()) {
                throw std::invalid_argument("tool arguments must contain objects");
            }
            for (const auto& [key, v] : obj.members()) {
                body += "<parameter=" + key + ">\n" + as_text(v) + "\n</parameter>\n";
            }
        };
        if (raw.kind() != Kind::Null) {
            auto args = raw;
            if (raw.is_string()) {
                const auto trimmed = strip(raw.text());
                args = trimmed.empty() ? Value::object() : text::pyjson::parse(trimmed);
            }
            if (args.kind() == Kind::Array) {
                for (const auto& obj : args.items()) { append_params(obj); }
            } else {
                append_params(args);
            }
        }
        segment("<tool_call>\n", true, true);
        segment(body + "</function>\n", false, true);
        segment("</tool_call>", true, true);
    }

    void render(const Value& messages, const Value& tools, EncodeOptions options) {
        if (messages.kind() != Kind::Array ||
            (tools.kind() != Kind::Null && tools.kind() != Kind::Array)) {
            throw std::invalid_argument("expected arrays of messages and tools");
        }
        segment("<|im_start|>system\n", true);
        segment("Reasoning effort is set to " + mode_name(options.reasoning) + ".", false);
        if (!tools.items().empty()) {
            segment("\n\n", true);
            tools_block(tools);
        }
        segment("<|im_end|>\n", true);
        EncodedBoundaries& marks = chat.boundaries;
        marks.system_end         = chat.ids.size();
        const auto& msgs      = messages.items();
        std::size_t last_user = 0;
        for (std::size_t i = 0; i < msgs.size(); ++i) {
            if (field(msgs[i], "role").text() == "user") { last_user = i; }
        }
        for (auto index : message_order(msgs)) {
            const auto& m = msgs[index];
            auto role     = string_field(m, "role");
            if (role == "developer") { role = "system"; }
            bool assistant = role == "assistant";
            if (!assistant && role != "user" && role != "system" && role != "tool") {
                throw std::invalid_argument("unsupported Qwen4 role: " + role);
            }
            segment("<|im_start|>" + role + "\n", true);
            auto parts = content_parts(field(m, "content"));
            if (assistant) {
                const auto* rc = m.find("reasoning_content");
                auto thought   = options.preserve_thinking || index >= last_user
                                     ? strip(reasoning_text(rc ? *rc : field(m, "reasoning")))
                                     : "";
                segment("<think>", true);
                const bool closed_opener = options.reasoning == ReasoningMode::Off && thought.empty();
                if (!closed_opener) { marks.openers.push_back(chat.ids.size()); }
                segment(thought, false, true);
                segment("</think>", true,
                        options.reasoning != ReasoningMode::Off || !thought.empty());
                if (closed_opener) { marks.openers.push_back(chat.ids.size()); }
                for (auto& p : parts) {
                    if (p.scaffold) break;
                    p.bytes = strip(p.bytes, true, false);
                    if (!p.bytes.empty()) break;
                }
                for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
                    if (it->scaffold) break;
                    it->bytes = strip(it->bytes, false, true);
                    if (!it->bytes.empty()) break;
                }
            }
            // A breakpoint on a message's last part sits after the message's close; on an earlier
            // part, at the end of that part's tokens.
            bool close_mark = false;
            for (std::size_t part = 0; part < parts.size(); ++part) {
                const Part& p = parts[part];
                if (p.media) {
                    chat.media.push_back({chat.ids.size() + 1, index, p.index, *p.media});
                }
                segment(p.bytes, p.scaffold, assistant && !p.scaffold);
                if (p.breakpoint && part + 1 == parts.size()) {
                    close_mark = true;
                } else if (p.breakpoint) {
                    mark(chat.ids.size());
                }
            }
            if (assistant) {
                for (const auto& tc : field(m, "tool_calls").items()) { tool_call(tc); }
                segment("<|im_end|>", true, true);
                segment("\n", true);
            } else {
                segment(role == "tool" ? "\n<|im_end|>\n" : "<|im_end|>\n", true);
            }
            marks.final_close = chat.ids.size();
            if (close_mark) { mark(chat.ids.size()); }
        }
        if (options.add_generation_prompt) {
            segment("<|im_start|>assistant\n", true);
            segment("<think>", true);
            if (options.reasoning == ReasoningMode::Off) { segment("</think>", true); }
            marks.generation_prompt = true;
        }
    }

    // Breakpoints arrive in rendering order; two on one depth are one.
    void mark(std::size_t depth) {
        auto& points = chat.boundaries.breakpoints;
        if (depth != 0 && (points.empty() || points.back() < depth)) { points.push_back(depth); }
    }
};
} // namespace

ReasoningMode reasoning_mode(std::optional<ReasoningEffort> effort, bool thinking) {
    if (!effort) return thinking ? ReasoningMode::High : ReasoningMode::Off;
    const auto* level = std::get_if<ReasoningEffort::Level>(&effort->value);
    if (!level) throw std::invalid_argument("Qwen4 does not accept a numeric reasoning effort");
    switch (*level) {
    case ReasoningEffort::None:
    case ReasoningEffort::Minimal:
        return ReasoningMode::Off;
    case ReasoningEffort::Low:
        if (thinking) return ReasoningMode::Low;
        break;
    case ReasoningEffort::Medium:
    case ReasoningEffort::High:
        if (thinking) return ReasoningMode::High;
        break;
    case ReasoningEffort::XHigh:
        if (thinking) return ReasoningMode::XHigh;
        break;
    case ReasoningEffort::Max:
        throw std::invalid_argument("unsupported Qwen4 reasoning effort max");
    }
    throw std::invalid_argument("Qwen4 reasoning effort conflicts with disabled thinking");
}

EncodedChat Qwen4ChatEncoder::render_tokens(const Value& messages, const Value& tools,
                                            EncodeOptions opts) const {
    EncodedChat result;
    Writer{tokenizer_, result, nullptr}.render(messages, tools, opts);
    return result;
}

LabeledChat Qwen4ChatEncoder::render_tokens_and_labels(const Value& messages, const Value& tools,
                                                       EncodeOptions opts) const {
    LabeledChat result;
    Writer{tokenizer_, result.chat, &result.labels}.render(messages, tools, opts);
    return result;
}

EncodedChat Qwen4ChatEncoder::render_tokens(std::span<const ChatMessage> messages,
                                            const PromptOptions& opts) const {
    std::vector<Value> msgs, tools;
    for (const auto& schema : opts.tool_jsons) { tools.push_back(text::pyjson::parse(schema)); }
    for (const auto& m : messages) {
        std::vector<Value> parts, calls;
        for (const auto& p : m.parts) {
            if (p.kind == MessagePartKind::Text && p.cache_breakpoint) {
                parts.push_back(Value::object({{"type", Value::string("text")},
                                               {"text", Value::string(p.text)},
                                               {"cache_breakpoint", Value::boolean(true)}}));
            } else if (p.kind == MessagePartKind::Text) {
                parts.push_back(Value::string(p.text));
            } else {
                parts.push_back(Value::object(
                    {{"type",
                      Value::string(p.media.kind == MediaKind::Image ? "image" : "video")}}));
            }
        }
        for (const auto& c : m.tool_calls) {
            auto call = Value::object(
                {{"name", Value::string(c.name)}, {"arguments", Value::string(c.arguments_json)}});
            if (!c.id.empty()) { call.set("id", Value::string(c.id)); }
            calls.push_back(std::move(call));
        }
        msgs.push_back(Value::object({{"role", Value::string(m.role)},
                                      {"content", Value::array(std::move(parts))},
                                      {"reasoning_content", Value::string(m.reasoning_content)},
                                      {"tool_calls", Value::array(std::move(calls))},
                                      {"tool_call_id", Value::string(m.tool_call_id)}}));
    }
    return render_tokens(Value::array(std::move(msgs)), Value::array(std::move(tools)),
                         {reasoning_mode(opts.reasoning_effort, opts.enable_thinking),
                          opts.add_generation_prompt, opts.preserve_thinking});
}
} // namespace ninfer::targets::qwen4
