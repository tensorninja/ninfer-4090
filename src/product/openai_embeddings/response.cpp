#include "product/openai_embeddings/response.h"

#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>

namespace ninfer::product::openai_embeddings {
namespace {

constexpr std::string_view kBase64Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

void append_floats(std::string& out, std::span<const float> values) {
    out += '[';
    std::array<char, 32> buffer{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) { out += ','; }
        const std::to_chars_result text =
            std::to_chars(buffer.data(), buffer.data() + buffer.size(), values[i]);
        out.append(buffer.data(), text.ptr);
        // An integral value keeps a fraction, so JSON readers parse it as a float and -0 keeps
        // its sign.
        if (std::string_view(buffer.data(), text.ptr).find_first_of(".e") ==
            std::string_view::npos) {
            out += ".0";
        }
    }
    out += ']';
}

} // namespace

std::string base64_floats(std::span<const float> values) {
    std::string bytes;
    bytes.reserve(values.size() * 4);
    for (const float value : values) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (int shift = 0; shift < 32; shift += 8) {
            bytes += static_cast<char>((bits >> shift) & 0xFFU);
        }
    }
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 3 <= bytes.size(); i += 3) {
        const std::uint32_t group = (static_cast<std::uint8_t>(bytes[i]) << 16U) |
                                    (static_cast<std::uint8_t>(bytes[i + 1]) << 8U) |
                                    static_cast<std::uint8_t>(bytes[i + 2]);
        out += kBase64Alphabet[(group >> 18U) & 63U];
        out += kBase64Alphabet[(group >> 12U) & 63U];
        out += kBase64Alphabet[(group >> 6U) & 63U];
        out += kBase64Alphabet[group & 63U];
    }
    if (const std::size_t rest = bytes.size() - i; rest != 0) {
        std::uint32_t group = static_cast<std::uint8_t>(bytes[i]) << 16U;
        if (rest == 2) { group |= static_cast<std::uint8_t>(bytes[i + 1]) << 8U; }
        out += kBase64Alphabet[(group >> 18U) & 63U];
        out += kBase64Alphabet[(group >> 12U) & 63U];
        out += rest == 2 ? kBase64Alphabet[(group >> 6U) & 63U] : '=';
        out += '=';
    }
    return out;
}

std::string response_body(std::string_view model, const EmbeddingResult& result,
                          EncodingFormat format) {
    std::string out   = R"({"object":"list","data":[)";
    std::size_t width = 0;
    for (const auto& embedding : result.embeddings) { width += embedding.size(); }
    out.reserve(64 + result.embeddings.size() * 48 +
                width * (format == EncodingFormat::Float ? 12 : 6));
    for (std::size_t i = 0; i < result.embeddings.size(); ++i) {
        if (i != 0) { out += ','; }
        out += R"({"object":"embedding","index":)";
        out += std::to_string(i);
        out += R"(,"embedding":)";
        if (format == EncodingFormat::Base64) {
            out += '"';
            out += base64_floats(result.embeddings[i]);
            out += '"';
        } else {
            append_floats(out, result.embeddings[i]);
        }
        out += '}';
    }
    const std::string tokens = std::to_string(result.summary.input_tokens());
    out += R"(],"model":)";
    out += nlohmann::json(std::string(model)).dump();
    out += R"(,"usage":{"prompt_tokens":)";
    out += tokens;
    out += R"(,"total_tokens":)";
    out += tokens;
    out += "}}";
    return out;
}

} // namespace ninfer::product::openai_embeddings
