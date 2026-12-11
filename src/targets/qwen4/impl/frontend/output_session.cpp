#include "targets/qwen4/impl/frontend/output_session.h"
#include "targets/qwen4/impl/frontend/protocol.h"
#include "runtime/generation/output_stream.h"

#include <algorithm>
#include <charconv>
#include <cmath>

namespace ninfer::targets::qwen4 {
namespace {
using namespace protocol;

std::string lowercase(std::string s) {
    for (auto& c : s) {
        if (c >= 'A' && c <= 'Z') { c += 'a' - 'A'; }
    }
    return s;
}

std::string schema_type(const Value& schema) {
    const auto& type = field(schema, "type");
    if (type.is_string()) return lowercase(type.text());
    if (type.kind() == Kind::Array) {
        for (const auto& t : type.items()) {
            if (t.text() != "null") return lowercase(t.text());
        }
        return "null";
    }
    for (const auto key : {"anyOf", "oneOf"}) {
        const auto& union_type = field(schema, key);
        if (union_type.kind() != Kind::Array) continue;
        for (const auto& choice : union_type.items()) {
            auto t = schema_type(choice);
            if (!t.empty() && t != "null") return t;
        }
        return {};
    }
    if (schema.find("properties")) return "object";
    if (schema.find("items")) return "array";
    const auto& choices = field(schema, "enum");
    if (choices.kind() == Kind::Array) {
        bool str = true, boolean = true, integer = true, number = true, any = false;
        for (const auto& c : choices.items()) {
            if (c.kind() == Kind::Null) continue;
            any = true;
            str &= c.is_string();
            boolean &= c.kind() == Kind::Bool;
            integer &= c.kind() == Kind::Int;
            number &= c.kind() == Kind::Int || c.kind() == Kind::Float;
        }
        if (!any) return "null";
        if (str) return "string";
        if (boolean) return "boolean";
        if (integer) return "integer";
        if (number) return "number";
    }
    return {};
}

Value decode_value(std::string_view raw, const Value& schema) {
    const auto type = schema_type(schema);
    auto string     = [&] { return Value::string(std::string(raw)); };
    if (type == "string") return string();
    Value v;
    try {
        v = text::pyjson::parse(raw);
    } catch (const std::invalid_argument&) { return string(); }
    if (type == "integer") {
        if (v.kind() == Kind::Int) return v;
        if (v.kind() != Kind::Float) return string();
        const auto n = v.as_float();
        if (!std::isfinite(n) || std::trunc(n) != n) return string();
        // Largest finite double has 309 integer digits; int(-0.0) is plain 0.
        char digits[312];
        const auto result = std::to_chars(digits, digits + sizeof(digits), n == 0 ? 0.0 : n,
                                          std::chars_format::fixed, 0);
        return Value::integer(std::string(digits, result.ptr));
    }
    if ((type == "number" && v.kind() != Kind::Float && v.kind() != Kind::Int) ||
        (type == "boolean" && v.kind() != Kind::Bool) || (type == "object" && !v.is_object()) ||
        (type == "array" && v.kind() != Kind::Array) || (type == "null" && v.kind() != Kind::Null))
        return string();
    return v;
}

const Value& properties(std::string_view name, const Value& tools) {
    for (const auto& tool : tools.items()) {
        const auto& fn = field(tool, "function");
        if (field(tool, "type").text() == "function" && field(fn, "name").text() == name)
            return field(field(fn, "parameters"), "properties");
    }
    static const Value empty;
    return empty;
}

// _ARG_RE, after the detector normalizes CRLF in the function body. Only a tag at
// the beginning of a line opens a parameter; the value is deliberately not trimmed.
Value parameters(std::string_view body, const Value& schemas) {
    Value args                           = Value::object();
    constexpr std::string_view parameter = "<parameter=", close = "\n</parameter>";
    std::size_t pos = 0;
    while ((pos = body.find(parameter, pos)) != body.npos) {
        const auto key_start = pos + parameter.size();
        if (pos && body[pos - 1] != '\n') {
            pos = key_start;
            continue;
        }
        const auto key_end = body.find(">\n", key_start);
        if (key_end == body.npos) break;
        const auto end = body.find(close, key_end + 2);
        if (end == body.npos) break;
        const auto key = body.substr(key_start, key_end - key_start);
        args.set(std::string(key),
                 decode_value(body.substr(key_end + 2, end - key_end - 2), field(schemas, key)));
        pos = end + close.size();
    }
    return args;
}
} // namespace

OutputSession::OutputSession(const text::BytePairTokenizer& tok, ReasoningMode mode, Value tools)
    : tokenizer_(tok), tools_(std::move(tools)), end_think_(tok.token_id("</think>")),
      open_call_(tok.token_id("<tool_call>")), end_call_(tok.token_id("</tool_call>")),
      phase_(mode == ReasoningMode::Off ? Phase::Content : Phase::Reasoning) {}

void OutputSession::flush_bytes(ParsedDelta& delta, bool final, DecodeObserver* observer) {
    auto& out              = phase_ == Phase::ToolCall    ? call_body_
                             : phase_ == Phase::Reasoning ? delta.reasoning
                                                          : content_pending_;
    std::string_view ready = utf8_pending_;
    // CPython's incremental decoder waits one more byte for ED A0..BF (the
    // surrogate range). The final replacements are identical, but their delta differs.
    const bool held_surrogate = !final && ready.size() >= 2 &&
                                static_cast<unsigned char>(ready[ready.size() - 2]) == 0xed &&
                                static_cast<unsigned char>(ready.back()) >= 0xa0 &&
                                static_cast<unsigned char>(ready.back()) <= 0xbf;
    if (held_surrogate) ready.remove_suffix(2);
    const std::size_t before = out.size();
    const auto n = runtime::generation::append_lossy_utf8(ready, final || held_surrogate, out);
    utf8_pending_.erase(0, n);
    if (observer != nullptr) {
        const OutputChannel destination = phase_ == Phase::ToolCall    ? OutputChannel::ToolCall
                                          : phase_ == Phase::Reasoning ? OutputChannel::Reasoning
                                                                       : OutputChannel::Content;
        observer->decoded(destination, out.size() - before, utf8_pending_.empty());
    }
    if (phase_ == Phase::Content) {
        // Match the detector's streaming deltas even when an ordinary data token ends in
        // a proper prefix of its opener. Only an actual control id opens a call.
        const auto hold =
            final ? 0 : runtime::generation::longest_suffix_prefix(content_pending_, "<tool_call>");
        const auto ready = content_pending_.size() - hold;
        delta.content.append(content_pending_, 0, ready);
        content_pending_.erase(0, ready);
    }
}

bool OutputSession::close_call(ParsedDelta& delta) {
    // _CALL_RE requires newlines at both control boundaries. Preserve CR inside a
    // (possibly multiline) function name; _decode_call replaces CRLF only in body.
    std::string_view s = call_body_;
    if (s.starts_with("\r")) s.remove_prefix(1);
    constexpr std::string_view prefix = "\n<function=";
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    // Test the suffix first. A stray close in parameter data does not end a match.
    constexpr std::string_view lf_close = "</function>\n", crlf_close = "</function>\r\n";
    if (s.ends_with(lf_close))
        s.remove_suffix(lf_close.size());
    else if (s.ends_with(crlf_close))
        s.remove_suffix(crlf_close.size());
    else
        return false;
    auto end = s.find('>');
    while (end != s.npos && !s.substr(end + 1).starts_with("\n") &&
           !s.substr(end + 1).starts_with("\r\n"))
        end = s.find('>', end + 1);
    if (end == s.npos) return false;
    const auto name = strip(s.substr(0, end));
    if (name.empty()) return true; // detector consumes but does not publish an unnamed call
    s.remove_prefix(end + 1);
    if (s.starts_with("\r")) s.remove_prefix(1);
    s.remove_prefix(1);
    std::string body;
    body.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        body += s[i];
    }
    delta.calls.push_back(
        {call_index_++, name, text::pyjson::dumps(parameters(body, properties(name, tools_)))});
    return true;
}

ParsedDelta OutputSession::push(std::span<const TokenId> ids, DecodeObserver* observer) {
    ParsedDelta delta;
    for (auto id : ids) {
        if (phase_ == Phase::Done) break;
        if (std::ranges::find(kStopIds, id) != kStopIds.end()) {
            flush_bytes(delta, true, observer);
            stop_token_ = id;
            phase_      = Phase::Done;
            call_body_.clear();
            break;
        }
        if (phase_ == Phase::Reasoning && id == end_think_) {
            flush_bytes(delta, true, observer);
            phase_ = Phase::Content;
        } else if (id == open_call_) {
            // The model sometimes opens a call without closing its think block. The reference
            // body parser rejects that turn; NInfer ends the reasoning there and parses the call.
            flush_bytes(delta, true, observer);
            // A malformed opener may be followed by a valid one. Once the function
            // header has started, the detector's DOTALL match owns intervening text.
            if (phase_ == Phase::ToolCall && (call_body_.starts_with("\n<function=") ||
                                              call_body_.starts_with("\r\n<function="))) {
                call_body_ += "<tool_call>";
            } else {
                call_body_.clear();
            }
            phase_ = Phase::ToolCall;
        } else if (phase_ == Phase::ToolCall && id == end_call_) {
            flush_bytes(delta, true, observer);
            if (close_call(delta)) {
                call_body_.clear();
                phase_ = Phase::AfterCall;
            } else {
                call_body_ += "</tool_call>";
            }
        } else if (phase_ != Phase::AfterCall) {
            const std::string bytes = tokenizer_.decode_token_bytes(id);
            if (observer != nullptr && !bytes.empty()) { observer->token(); }
            utf8_pending_ += bytes;
            flush_bytes(delta, false, observer);
        }
    }
    return delta;
}

ParsedDelta OutputSession::finish(DecodeObserver* observer) {
    ParsedDelta delta;
    flush_bytes(delta, true, observer);
    phase_ = Phase::Done;
    call_body_.clear();
    return delta;
}
} // namespace ninfer::targets::qwen4
