#pragma once

// Request validation shared by the OpenAI-shaped product surfaces (Decisions and Embeddings): the
// error carrying OpenAI's status, param and code, field checks that name the wire path, the
// request body parse, and image URL sources.

#include "ninfer/types.h"
#include "product/media_acquire/source.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product::openai_request {

using Json = nlohmann::ordered_json;

// The longest string a field accepts unless it names its own limit, in Unicode characters.
inline constexpr std::size_t kStringLimit = 1048576;

class RequestValidationError final : public std::runtime_error {
public:
    RequestValidationError(int status, std::string message, std::string param, std::string code);

    [[nodiscard]] int status() const noexcept { return status_; }

    [[nodiscard]] const std::string& param() const noexcept { return param_; }

    [[nodiscard]] const std::string& code() const noexcept { return code_; }

private:
    int status_;
    std::string param_;
    std::string code_;
};

// A 400 naming `param`.
[[noreturn]] void invalid(std::string_view param, std::string_view message,
                          std::string_view code = "invalid_value");

// Wire paths: `parent.key` (or `key` at the root) and `parent[i]`.
[[nodiscard]] std::string field(std::string_view parent, std::string_view key);
[[nodiscard]] std::string index(std::string_view parent, std::size_t i);

// Rejects a non-object, and any key outside `allowed` and `extra` (when not empty).
void fields(const Json& object, std::string_view param,
            std::initializer_list<std::string_view> allowed, std::string_view extra = {});
[[nodiscard]] const Json& required(const Json& object, std::string_view key,
                                   std::string_view parent);
// The member `key`, or nullptr when it is absent or null.
[[nodiscard]] const Json* present(const Json& object, std::string_view key);
// A string of at most `limit` Unicode characters.
[[nodiscard]] const std::string& text(const Json& value, std::string_view param,
                                      std::size_t limit = kStringLimit);
// An array of `minimum` to `maximum` items.
void array(const Json& value, std::string_view param, std::size_t minimum, std::size_t maximum);
void one_of(const Json& value, std::string_view param,
            std::initializer_list<std::string_view> allowed, std::string_view message);

// Parses a request body as Json::parse does, a repeated key keeping its first position and last
// value, but rejects an integer outside the 64-bit range instead of rounding it to a double.
[[nodiscard]] Json parse_body(std::string_view body);

struct ImageSource {
    media_acquire::Source source;
    // The image URL's wire path, e.g. `input[2].content[0].image_url`.
    std::string param;
};

// An image URL: an inline base64 `data:image/...;base64,` URI or an HTTP(S) URL. Errors name
// `param` with code `invalid_media` (`invalid_type` for a non-string).
[[nodiscard]] ImageSource image_source(const Json& url, std::string param);
// auto, low, high or original.
[[nodiscard]] ImageDetail image_detail(const Json& detail, std::string_view param);

} // namespace ninfer::product::openai_request
