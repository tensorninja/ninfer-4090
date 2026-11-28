#include "product/openai_request/validation.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace ninfer::product::openai_request {
namespace {

// Builds the request as Json::parse does, a repeated key keeping its first position and last
// value, but stops at an integer outside the 64-bit range. nlohmann would keep that integer as a
// rounded double, so input_json would no longer spell the client's number as json.dumps does.
class RequestDom final : public nlohmann::json_sax<Json> {
public:
    explicit RequestDom(Json& root) : root_(root) {}

    bool null() override { return value(nullptr); }

    bool boolean(bool v) override { return value(v); }

    bool number_integer(number_integer_t v) override { return value(v); }

    bool number_unsigned(number_unsigned_t v) override { return value(v); }

    bool number_float(number_float_t v, const string_t& lexeme) override {
        if (lexeme.find_first_of(".eE") == string_t::npos) {
            integer_overflow_ = true;
            return false;
        }
        return value(v);
    }

    bool string(string_t& v) override { return value(std::move(v)); }

    bool binary(binary_t& v) override { return value(std::move(v)); }

    bool start_object(std::size_t) override { return open(Json::object()); }

    bool key(string_t& v) override {
        key_ = std::move(v);
        return true;
    }

    bool end_object() override { return close(); }

    bool start_array(std::size_t) override { return open(Json::array()); }

    bool end_array() override { return close(); }

    bool parse_error(std::size_t, const std::string&, const Json::exception&) override {
        return false;
    }

    [[nodiscard]] bool integer_overflow() const noexcept { return integer_overflow_; }

private:
    // Open containers are ancestors of the next value, so adding to the innermost one never
    // moves another entry of `open_`.
    Json& place(Json v) {
        if (open_.empty()) { return root_ = std::move(v); }
        Json& parent = *open_.back();
        if (parent.is_object()) { return parent[key_] = std::move(v); }
        parent.push_back(std::move(v));
        return parent.back();
    }

    bool value(Json v) {
        place(std::move(v));
        return true;
    }

    bool open(Json v) {
        open_.push_back(&place(std::move(v)));
        return true;
    }

    bool close() {
        open_.pop_back();
        return true;
    }

    Json& root_;
    std::vector<Json*> open_;
    string_t key_;
    bool integer_overflow_ = false;
};

bool base64_character(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' ||
           c == '/';
}

} // namespace

RequestValidationError::RequestValidationError(int status, std::string message, std::string param,
                                               std::string code)
    : std::runtime_error(std::move(message)), status_(status), param_(std::move(param)),
      code_(std::move(code)) {}

void invalid(std::string_view param, std::string_view message, std::string_view code) {
    throw RequestValidationError(400, std::string(message), std::string(param), std::string(code));
}

std::string field(std::string_view parent, std::string_view key) {
    return parent.empty() ? std::string(key) : std::string(parent) + "." + std::string(key);
}

std::string index(std::string_view parent, std::size_t i) {
    return std::string(parent) + "[" + std::to_string(i) + "]";
}

void fields(const Json& object, std::string_view param,
            std::initializer_list<std::string_view> allowed, std::string_view extra) {
    if (!object.is_object()) { invalid(param, "Expected an object.", "invalid_type"); }
    for (const auto& [key, value] : object.items()) {
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end() &&
            (extra.empty() || key != extra)) {
            invalid(field(param, key), "Unknown parameter.", "unknown_parameter");
        }
    }
}

const Json& required(const Json& object, std::string_view key, std::string_view parent) {
    const auto value = object.find(key);
    if (value == object.end()) {
        invalid(field(parent, key), "Missing required parameter.", "missing_required_parameter");
    }
    return *value;
}

const Json* present(const Json& object, std::string_view key) {
    const auto value = object.find(key);
    return value == object.end() || value->is_null() ? nullptr : &*value;
}

const std::string& text(const Json& value, std::string_view param, std::size_t limit) {
    if (!value.is_string()) { invalid(param, "Expected a string.", "invalid_type"); }
    const std::string& string = value.get_ref<const std::string&>();
    std::size_t length        = 0;
    for (const unsigned char byte : string) {
        if ((byte & 0xC0U) != 0x80U && ++length > limit) {
            invalid(param, "String exceeds the maximum of " + std::to_string(limit) +
                               " Unicode characters.");
        }
    }
    return string;
}

void array(const Json& value, std::string_view param, std::size_t minimum, std::size_t maximum) {
    if (!value.is_array()) { invalid(param, "Expected an array.", "invalid_type"); }
    if (value.size() < minimum || value.size() > maximum) {
        invalid(param, "Expected between " + std::to_string(minimum) + " and " +
                           std::to_string(maximum) + " items.");
    }
}

void one_of(const Json& value, std::string_view param,
            std::initializer_list<std::string_view> allowed, std::string_view message) {
    if (std::find(allowed.begin(), allowed.end(), text(value, param)) == allowed.end()) {
        invalid(param, message);
    }
}

Json parse_body(std::string_view body) {
    Json root;
    RequestDom dom(root);
    bool parsed = false;
    try {
        parsed = Json::sax_parse(body.begin(), body.end(), &dom);
    } catch (const Json::exception&) {}
    if (dom.integer_overflow()) { invalid("", "Integers must fit in 64 bits."); }
    if (!parsed) { invalid("", "Invalid JSON body.", "invalid_json"); }
    return root;
}

ImageSource image_source(const Json& url, std::string param) {
    ImageSource image;
    image.param = std::move(param);
    if (!url.is_string()) { invalid(image.param, "Expected a string.", "invalid_type"); }
    const auto& source = url.get_ref<const std::string&>();
    if (source.starts_with("data:")) {
        const std::size_t separator = source.find(";base64,");
        if (!source.starts_with("data:image/") || separator == std::string::npos ||
            separator <= 11 || source.find_first_of(";, \t\r\n", 5) != separator) {
            invalid(image.param, "Expected an inline base64 image data URI.", "invalid_media");
        }
        const std::string_view encoded = std::string_view(source).substr(separator + 8);
        const std::size_t padding = encoded.ends_with("==") ? 2 : encoded.ends_with('=') ? 1 : 0;
        if (encoded.empty() || encoded.size() % 4 != 0 ||
            !std::all_of(encoded.begin(), encoded.end() - static_cast<std::ptrdiff_t>(padding),
                         base64_character)) {
            invalid(image.param, "Invalid base64 image data.", "invalid_media");
        }
        image.source.kind       = media_acquire::SourceKind::Data;
        image.source.media_type = source.substr(5, separator - 5);
    } else if (source.starts_with("http://") || source.starts_with("https://")) {
        image.source.kind = media_acquire::SourceKind::Url;
    } else {
        invalid(image.param, "Expected an inline base64 image data URI or an HTTP(S) URL.",
                "invalid_media");
    }
    image.source.value = source;
    return image;
}

ImageDetail image_detail(const Json& detail, std::string_view param) {
    const std::string& setting = text(detail, param);
    if (setting == "auto") { return ImageDetail::Auto; }
    if (setting == "low") { return ImageDetail::Low; }
    if (setting == "high") { return ImageDetail::High; }
    if (setting == "original") { return ImageDetail::Original; }
    invalid(param, "Expected auto, low, high, or original.");
}

} // namespace ninfer::product::openai_request
