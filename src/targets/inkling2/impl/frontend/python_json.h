#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The JSON values the Inkling chat template sees, with CPython's json semantics. The template
// receives parsed Python objects and serializes them through json.dumps, so its bytes depend on
// properties nlohmann::json does not keep: integers of any size, float repr spelling, object key
// order with last-wins duplicates, and NaN/Infinity.
namespace ninfer::targets::inkling2::frontend_internal::pyjson {

enum class Kind : unsigned char { Null, Bool, Int, Float, String, Array, Object };

class Value {
public:
    using Member = std::pair<std::string, Value>;

    Value() = default;

    [[nodiscard]] static Value null() { return {}; }

    [[nodiscard]] static Value boolean(bool value);
    // `digits` is the canonical Python int spelling: optional '-', no leading zeros, no "-0".
    [[nodiscard]] static Value integer(std::string digits);
    [[nodiscard]] static Value number(double value);
    [[nodiscard]] static Value string(std::string value);
    [[nodiscard]] static Value array(std::vector<Value> items = {});
    [[nodiscard]] static Value object(std::vector<Member> members = {});

    [[nodiscard]] Kind kind() const noexcept { return kind_; }

    [[nodiscard]] bool is_object() const noexcept { return kind_ == Kind::Object; }

    [[nodiscard]] bool is_string() const noexcept { return kind_ == Kind::String; }

    [[nodiscard]] bool as_bool() const noexcept { return bool_; }

    [[nodiscard]] double as_float() const noexcept { return float_; }

    // The int digits or the string value.
    [[nodiscard]] const std::string& text() const noexcept { return text_; }

    [[nodiscard]] const std::vector<Value>& items() const noexcept { return items_; }

    [[nodiscard]] const std::vector<Member>& members() const noexcept { return members_; }

    // Python dict semantics: the value of `key`, or nullptr.
    [[nodiscard]] const Value* find(std::string_view key) const noexcept;
    // Python dict assignment: replaces an existing key in place, else appends.
    void set(std::string key, Value value);
    // Python truthiness.
    [[nodiscard]] bool truthy() const noexcept;

private:
    Kind kind_    = Kind::Null;
    bool bool_    = false;
    double float_ = 0.0;
    std::string text_;
    std::vector<Value> items_;
    std::vector<Member> members_;
};

// json.loads: accepts NaN/Infinity/-Infinity, keeps the first position and last value of a
// repeated key, and rejects trailing data. Throws std::invalid_argument on malformed input.
[[nodiscard]] Value parse(std::string_view text);

struct DumpOptions {
    bool sort_keys                  = false;
    std::string_view item_separator = ", ";
    std::string_view key_separator  = ": ";
};

// json.dumps(value, ensure_ascii=False, ...).
void dump(const Value& value, const DumpOptions& options, std::string& out);
[[nodiscard]] std::string dumps(const Value& value, const DumpOptions& options = {});
// json.dumps of one string with ensure_ascii=False.
void dump_string(std::string_view text, std::string& out);
// float.__repr__.
[[nodiscard]] std::string float_repr(double value);

} // namespace ninfer::targets::inkling2::frontend_internal::pyjson
