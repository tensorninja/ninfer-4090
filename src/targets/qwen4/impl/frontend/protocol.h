#pragma once

#include "text/python_json.h"
#include "text/unicode.h"

#include <stdexcept>

namespace ninfer::targets::qwen4::protocol {
using text::pyjson::Kind;
using text::pyjson::Value;

inline const Value& field(const Value& object, std::string_view key) {
    static const Value missing;
    const auto* v = object.find(key);
    return v ? *v : missing;
}

inline std::string string_field(const Value& object, std::string_view key) {
    const auto* v = object.find(key);
    if (!v) { return {}; }
    if (!v->is_string()) { throw std::invalid_argument(std::string(key) + " must be a string"); }
    return v->text();
}

// Python str.strip includes U+001C..1F and NEXT LINE as well as Unicode separators.
inline std::string strip(std::string_view s, bool left = true, bool right = true) {
    const auto whitespace = [](int c) {
        return text::unicode_internal::is_whitespace(c) || (c >= 0x1c && c <= 0x1f) || c == 0x85;
    };
    const auto points = text::unicode_internal::utf8_codepoints(s, "chat text");
    std::size_t begin = 0, end = points.size();
    while (left && begin < end && whitespace(points[begin].value)) { ++begin; }
    while (right && begin < end && whitespace(points[end - 1].value)) { --end; }
    if (begin == end) { return {}; }
    const auto first = points[begin].offset;
    const auto last  = points[end - 1];
    return std::string(s.substr(first, last.offset + last.length - first));
}
} // namespace ninfer::targets::qwen4::protocol
