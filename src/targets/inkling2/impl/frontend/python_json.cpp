#include "targets/inkling2/impl/frontend/python_json.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace ninfer::targets::inkling2::frontend_internal::pyjson {
namespace {

[[noreturn]] void fail(std::string_view what, std::size_t offset) {
    throw std::invalid_argument("invalid JSON: " + std::string(what) + " at offset " +
                                std::to_string(offset));
}

void append_utf8(std::string& out, std::uint32_t codepoint) {
    if (codepoint < 0x80U) {
        out.push_back(static_cast<char>(codepoint));
    } else if (codepoint < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Value document() {
        Value value = parse_value(0);
        skip_space();
        if (pos_ != text_.size()) { fail("extra data", pos_); }
        return value;
    }

private:
    static constexpr int kMaximumDepth = 512;

    void skip_space() noexcept {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' ||
                                       text_[pos_] == '\n' || text_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool consume(std::string_view literal) noexcept {
        if (text_.substr(pos_, literal.size()) != literal) { return false; }
        pos_ += literal.size();
        return true;
    }

    Value parse_value(int depth) {
        if (depth > kMaximumDepth) { fail("nesting too deep", pos_); }
        skip_space();
        if (pos_ >= text_.size()) { fail("expecting value", pos_); }
        const char c = text_[pos_];
        if (c == '{') { return parse_object(depth); }
        if (c == '[') { return parse_array(depth); }
        if (c == '"') { return Value::string(parse_string()); }
        if (consume("null")) { return Value::null(); }
        if (consume("true")) { return Value::boolean(true); }
        if (consume("false")) { return Value::boolean(false); }
        if (consume("NaN")) { return Value::number(std::numeric_limits<double>::quiet_NaN()); }
        if (consume("Infinity")) { return Value::number(std::numeric_limits<double>::infinity()); }
        if (consume("-Infinity")) {
            return Value::number(-std::numeric_limits<double>::infinity());
        }
        return parse_number();
    }

    Value parse_object(int depth) {
        ++pos_;
        Value object = Value::object();
        skip_space();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return object;
        }
        for (;;) {
            skip_space();
            if (pos_ >= text_.size() || text_[pos_] != '"') {
                fail("expecting property name enclosed in double quotes", pos_);
            }
            std::string key = parse_string();
            skip_space();
            if (pos_ >= text_.size() || text_[pos_] != ':') {
                fail("expecting ':' delimiter", pos_);
            }
            ++pos_;
            Value value = parse_value(depth + 1);
            object.set(std::move(key), std::move(value));
            skip_space();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < text_.size() && text_[pos_] == '}') {
                ++pos_;
                return object;
            }
            fail("expecting ',' delimiter", pos_);
        }
    }

    Value parse_array(int depth) {
        ++pos_;
        std::vector<Value> items;
        skip_space();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return Value::array(std::move(items));
        }
        for (;;) {
            items.push_back(parse_value(depth + 1));
            skip_space();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < text_.size() && text_[pos_] == ']') {
                ++pos_;
                return Value::array(std::move(items));
            }
            fail("expecting ',' delimiter", pos_);
        }
    }

    std::uint32_t parse_hex4() {
        if (pos_ + 4 > text_.size()) { fail("invalid \\uXXXX escape", pos_); }
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            value <<= 4U;
            if (c >= '0' && c <= '9') {
                value |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("invalid \\uXXXX escape", pos_ - 1);
            }
        }
        return value;
    }

    std::string parse_string() {
        ++pos_;
        std::string out;
        for (;;) {
            if (pos_ >= text_.size()) { fail("unterminated string", pos_); }
            const auto c = static_cast<unsigned char>(text_[pos_]);
            if (c == '"') {
                ++pos_;
                return out;
            }
            if (c < 0x20U) { fail("invalid control character", pos_); }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                ++pos_;
                continue;
            }
            ++pos_;
            if (pos_ >= text_.size()) { fail("unterminated string", pos_); }
            const char escape = text_[pos_++];
            switch (escape) {
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '/':
                out.push_back('/');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                std::uint32_t codepoint = parse_hex4();
                if (codepoint >= 0xD800U && codepoint <= 0xDBFFU &&
                    text_.substr(pos_, 2) == "\\u") {
                    const std::size_t save = pos_;
                    pos_ += 2;
                    const std::uint32_t low = parse_hex4();
                    if (low >= 0xDC00U && low <= 0xDFFFU) {
                        codepoint = 0x10000U + ((codepoint - 0xD800U) << 10U) + (low - 0xDC00U);
                    } else {
                        pos_ = save;
                    }
                }
                if (codepoint >= 0xD800U && codepoint <= 0xDFFFU) {
                    // Python keeps a lone surrogate in the str; it has no UTF-8 spelling.
                    fail("lone surrogate escape", pos_);
                }
                append_utf8(out, codepoint);
                break;
            }
            default:
                fail("invalid \\escape", pos_ - 1);
            }
        }
    }

    Value parse_number() {
        const std::size_t begin = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') { ++pos_; }
        const auto digit = [&] {
            return pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9';
        };
        if (!digit()) { fail("expecting value", begin); }
        if (text_[pos_] == '0') {
            ++pos_;
        } else {
            while (digit()) { ++pos_; }
        }
        bool is_float = false;
        if (pos_ + 1 < text_.size() && text_[pos_] == '.' && text_[pos_ + 1] >= '0' &&
            text_[pos_ + 1] <= '9') {
            is_float = true;
            ++pos_;
            while (digit()) { ++pos_; }
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            std::size_t probe = pos_ + 1;
            if (probe < text_.size() && (text_[probe] == '+' || text_[probe] == '-')) { ++probe; }
            if (probe < text_.size() && text_[probe] >= '0' && text_[probe] <= '9') {
                is_float = true;
                pos_     = probe;
                while (digit()) { ++pos_; }
            }
        }
        const std::string_view lexeme = text_.substr(begin, pos_ - begin);
        if (!is_float) {
            return Value::integer(lexeme == "-0" ? std::string("0") : std::string(lexeme));
        }
        double value            = 0.0;
        const auto [end, error] = std::from_chars(lexeme.data(), lexeme.data() + lexeme.size(),
                                                  value, std::chars_format::general);
        if (error == std::errc::result_out_of_range) {
            // float() saturates to infinity or flushes to a signed zero.
            const std::size_t exponent = lexeme.find_first_of("eE");
            const bool tiny =
                exponent != std::string_view::npos && lexeme.substr(exponent + 1, 1) == "-";
            const bool negative = lexeme.front() == '-';
            value               = tiny ? (negative ? -0.0 : 0.0)
                                       : (negative ? -std::numeric_limits<double>::infinity()
                                                   : std::numeric_limits<double>::infinity());
        } else if (error != std::errc{} || end != lexeme.data() + lexeme.size()) {
            fail("invalid number", begin);
        }
        return Value::number(value);
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

} // namespace

Value Value::boolean(bool value) {
    Value result;
    result.kind_ = Kind::Bool;
    result.bool_ = value;
    return result;
}

Value Value::integer(std::string digits) {
    Value result;
    result.kind_ = Kind::Int;
    result.text_ = std::move(digits);
    return result;
}

Value Value::number(double value) {
    Value result;
    result.kind_  = Kind::Float;
    result.float_ = value;
    return result;
}

Value Value::string(std::string value) {
    Value result;
    result.kind_ = Kind::String;
    result.text_ = std::move(value);
    return result;
}

Value Value::array(std::vector<Value> items) {
    Value result;
    result.kind_  = Kind::Array;
    result.items_ = std::move(items);
    return result;
}

Value Value::object(std::vector<Member> members) {
    Value result;
    result.kind_ = Kind::Object;
    for (Member& member : members) {
        result.set(std::move(member.first), std::move(member.second));
    }
    return result;
}

const Value* Value::find(std::string_view key) const noexcept {
    for (const Member& member : members_) {
        if (member.first == key) { return &member.second; }
    }
    return nullptr;
}

void Value::set(std::string key, Value value) {
    for (Member& member : members_) {
        if (member.first == key) {
            member.second = std::move(value);
            return;
        }
    }
    members_.emplace_back(std::move(key), std::move(value));
}

bool Value::truthy() const noexcept {
    switch (kind_) {
    case Kind::Null:
        return false;
    case Kind::Bool:
        return bool_;
    case Kind::Int:
        return text_ != "0";
    case Kind::Float:
        return float_ != 0.0;
    case Kind::String:
        return !text_.empty();
    case Kind::Array:
        return !items_.empty();
    case Kind::Object:
        return !members_.empty();
    }
    return false;
}

Value parse(std::string_view text) { return Parser(text).document(); }

std::string float_repr(double value) {
    if (std::isnan(value)) { return "nan"; }
    if (std::isinf(value)) { return value < 0 ? "-inf" : "inf"; }
    std::array<char, 64> buffer{};
    const auto [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                            std::chars_format::scientific);
    if (error != std::errc{}) { throw std::logic_error("float formatting failed"); }
    const std::string_view scientific(buffer.data(), static_cast<std::size_t>(end - buffer.data()));
    const std::size_t e       = scientific.find('e');
    std::string_view mantissa = scientific.substr(0, e);
    const int exponent        = std::stoi(std::string(scientific.substr(e + 1)));
    std::string out;
    if (!mantissa.empty() && mantissa.front() == '-') {
        out.push_back('-');
        mantissa.remove_prefix(1);
    }
    std::string digits;
    for (const char c : mantissa) {
        if (c != '.') { digits.push_back(c); }
    }
    const int decimal_point = exponent + 1;
    const auto count        = static_cast<int>(digits.size());
    if (decimal_point > -4 && decimal_point <= 16) {
        if (decimal_point <= 0) {
            out += "0.";
            out.append(static_cast<std::size_t>(-decimal_point), '0');
            out += digits;
        } else if (decimal_point >= count) {
            out += digits;
            out.append(static_cast<std::size_t>(decimal_point - count), '0');
            out += ".0";
        } else {
            out.append(digits, 0, static_cast<std::size_t>(decimal_point));
            out.push_back('.');
            out.append(digits, static_cast<std::size_t>(decimal_point));
        }
        return out;
    }
    out.push_back(digits.front());
    if (count > 1) {
        out.push_back('.');
        out.append(digits, 1);
    }
    std::array<char, 16> tail{};
    std::snprintf(tail.data(), tail.size(), "e%c%02d", exponent < 0 ? '-' : '+',
                  exponent < 0 ? -exponent : exponent);
    out += tail.data();
    return out;
}

void dump_string(std::string_view text, std::string& out) {
    out.push_back('"');
    for (const char c : text) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20U) {
                std::array<char, 8> escaped{};
                std::snprintf(escaped.data(), escaped.size(), "\\u%04x",
                              static_cast<unsigned int>(static_cast<unsigned char>(c)));
                out += escaped.data();
            } else {
                out.push_back(c);
            }
        }
    }
    out.push_back('"');
}

void dump(const Value& value, const DumpOptions& options, std::string& out) {
    switch (value.kind()) {
    case Kind::Null:
        out += "null";
        return;
    case Kind::Bool:
        out += value.as_bool() ? "true" : "false";
        return;
    case Kind::Int:
        out += value.text();
        return;
    case Kind::Float: {
        const double number = value.as_float();
        if (std::isnan(number)) {
            out += "NaN";
        } else if (std::isinf(number)) {
            out += number < 0 ? "-Infinity" : "Infinity";
        } else {
            out += float_repr(number);
        }
        return;
    }
    case Kind::String:
        dump_string(value.text(), out);
        return;
    case Kind::Array: {
        out.push_back('[');
        bool first = true;
        for (const Value& item : value.items()) {
            if (!first) { out += options.item_separator; }
            first = false;
            dump(item, options, out);
        }
        out.push_back(']');
        return;
    }
    case Kind::Object: {
        std::vector<const Value::Member*> members;
        members.reserve(value.members().size());
        for (const Value::Member& member : value.members()) { members.push_back(&member); }
        if (options.sort_keys) {
            // Python orders str keys by code point, which is UTF-8 byte order.
            std::sort(members.begin(), members.end(),
                      [](const Value::Member* lhs, const Value::Member* rhs) {
                          return lhs->first < rhs->first;
                      });
        }
        out.push_back('{');
        bool first = true;
        for (const Value::Member* member : members) {
            if (!first) { out += options.item_separator; }
            first = false;
            dump_string(member->first, out);
            out += options.key_separator;
            dump(member->second, options, out);
        }
        out.push_back('}');
        return;
    }
    }
}

std::string dumps(const Value& value, const DumpOptions& options) {
    std::string out;
    dump(value, options, out);
    return out;
}

} // namespace ninfer::targets::inkling2::frontend_internal::pyjson
