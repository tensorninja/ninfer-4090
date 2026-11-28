#include "product/openai_embeddings/request.h"
#include "product/openai_embeddings/response.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace api = ninfer::product::openai_embeddings;
using Json    = nlohmann::ordered_json;
using ninfer::ContentPartKind;
using ninfer::ImageDetail;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    ++failures;
    std::cerr << message << '\n';
}

Json body(Json input) { return {{"model", "embedder"}, {"input", std::move(input)}}; }

void rejected(const Json& request, std::string_view param, std::string_view code) {
    try {
        static_cast<void>(api::parse_request(request.dump()));
        check(false, "accepted invalid request at " + std::string(param));
    } catch (const ninfer::product::openai_request::RequestValidationError& error) {
        check(error.status() == 400 && error.param() == param && error.code() == code,
              "wrong validation error at " + std::string(param) + ": " + error.param() + " / " +
                  error.code() + " (" + error.what() + ")");
    }
}

const std::string kPng = "data:image/png;base64,iVBORw0KGgo=";

void test_input_shapes() {
    const api::Request one = api::parse_request(body("hello").dump());
    check(one.model == "embedder" && one.input.embedding.items.size() == 1 &&
              one.input.embedding.items[0].parts.size() == 1 &&
              one.input.embedding.items[0].parts[0].text == "hello" && !one.instruction &&
              !one.dimensions && one.encoding_format == api::EncodingFormat::Float,
          "a string is one text item with the defaults");

    const api::Request many = api::parse_request(body(Json::array({"a", "b", "c"})).dump());
    check(many.input.embedding.items.size() == 3 &&
              many.input.embedding.items[2].parts[0].text == "c",
          "an array of strings is one item per string, in order");

    const Json typed = {
        {"content",
         {{{"type", "text"}, {"text", "red "}},
          {{"type", "image_url"}, {"image_url", {{"url", kPng}, {"detail", "original"}}}},
          {{"type", "text"}, {"text", " square"}}}}};
    const api::Request mixed =
        api::parse_request(body({"first", typed, {{"content", "third"}}}).dump());
    const auto& items = mixed.input.embedding.items;
    check(items.size() == 3 && items[1].parts.size() == 3 &&
              items[1].parts[1].kind == ContentPartKind::Image &&
              items[1].parts[1].detail == ImageDetail::Original &&
              items[1].parts[1].image.bytes.empty() && items[2].parts[0].text == "third",
          "a mixed array keeps strings and typed items in order");
    check(mixed.input.images.size() == 1 &&
              mixed.input.images[0].param == "input[1].content[1].image_url" &&
              mixed.input.images[0].source.media_type == "image/png",
          "image sources carry their wire path and media type");

    const api::Request object = api::parse_request(body(typed).dump());
    check(object.input.embedding.items.size() == 1 && object.input.images.size() == 1 &&
              object.input.images[0].param == "input.content[1].image_url",
          "a bare content object is one item");

    const api::Request url = api::parse_request(
        body({{"content",
               {{{"type", "image_url"}, {"image_url", {{"url", "https://example.com/a.png"}}}}}}})
            .dump());
    check(url.input.images.size() == 1 &&
              url.input.embedding.items[0].parts[0].detail == ImageDetail::Auto,
          "an HTTP(S) image URL defaults to auto detail");

    std::vector<std::string> order;
    const ninfer::EmbeddingInput owned =
        api::to_embedding_input(std::move(mixed.input), [&](const api::ImageSource& source) {
            order.push_back(source.param);
            return ninfer::OwnedMedia{.kind = ninfer::MediaKind::Image, .bytes = {7}};
        });
    check(order.size() == 1 && owned.items[1].parts[1].image.bytes == std::vector<std::uint8_t>{7},
          "to_embedding_input attaches each acquired image to its part");
}

void test_fields() {
    Json request               = body("x");
    request["dimensions"]      = 256;
    request["encoding_format"] = "base64";
    request["user"]            = "someone";
    request["instruction"]     = "";
    const api::Request parsed  = api::parse_request(request.dump());
    check(parsed.dimensions == 256U && parsed.encoding_format == api::EncodingFormat::Base64 &&
              parsed.instruction == std::string(),
          "dimensions, base64, user and an explicit empty instruction parse");
    request["instruction"]     = nullptr;
    request["encoding_format"] = nullptr;
    const api::Request nulls   = api::parse_request(request.dump());
    check(!nulls.instruction && nulls.encoding_format == api::EncodingFormat::Float,
          "null optional fields read as absent");

    ninfer::LoraAdapterInfo adapter{.name                = "embedder",
                                    .kind                = ninfer::LoraAdapterKind::Embedding,
                                    .embedding_dim       = 1024,
                                    .matryoshka_dims     = {64, 256, 1024},
                                    .default_instruction = "Represent this."};
    check(api::resolve_dimensions(parsed, adapter) == 256, "a requested width is kept");
    check(api::resolve_dimensions(api::parse_request(body("x").dump()), adapter) == 1024,
          "the default width is embedding_dim");
    api::Request between = parsed;
    between.dimensions   = 100;
    check(api::resolve_dimensions(between, adapter) == 100,
          "any width between the smallest Matryoshka width and embedding_dim is served");
    for (const std::uint64_t outside : {63ULL, 1025ULL}) {
        between.dimensions = outside;
        try {
            static_cast<void>(api::resolve_dimensions(between, adapter));
            check(false, "served dimensions " + std::to_string(outside));
        } catch (const ninfer::product::openai_request::RequestValidationError& error) {
            check(error.param() == "dimensions" && error.code() == "invalid_value",
                  "out-of-range dimensions name the parameter");
        }
    }
}

void test_rejections() {
    rejected(Json{{"input", "x"}}, "model", "missing_required_parameter");
    rejected(Json{{"model", "embedder"}}, "input", "missing_required_parameter");
    Json unknown     = body("x");
    unknown["extra"] = 1;
    rejected(unknown, "extra", "unknown_parameter");
    rejected(body(""), "input", "invalid_value");
    rejected(body(Json::array({"a", ""})), "input[1]", "invalid_value");
    rejected(body(Json::array()), "input", "invalid_value");
    rejected(body(Json::array({1, 2, 3})), "input", "invalid_type");
    rejected(body(Json::array({Json::array({1, 2}), Json::array({3})})), "input[0]",
             "invalid_type");
    rejected(body(Json::array({"a", 5})), "input[1]", "invalid_type");
    rejected(body(3), "input", "invalid_type");
    rejected(body(Json::array({true})), "input[0]", "invalid_type");
    rejected(body(Json(std::vector<std::string>(ninfer::kMaximumEmbeddingItems + 1, "x"))), "input",
             "invalid_value");
    rejected(body({{"content", "x"}, {"role", "user"}}), "input.role", "unknown_parameter");
    rejected(body({{"content", Json::array()}}), "input.content", "invalid_value");
    rejected(body({{"content", {{{"type", "text"}, {"text", ""}}}}}), "input.content",
             "invalid_value");
    rejected(body({{"content", {{{"type", "input_text"}, {"text", "x"}}}}}),
             "input.content[0].type", "invalid_value");
    rejected(body({{"content", {{{"type", "image_url"}, {"image_url", kPng}}}}}),
             "input.content[0].image_url", "invalid_type");
    rejected(body({{"content", {{{"type", "image_url"}, {"image_url", {{"url", "file:///a"}}}}}}}),
             "input.content[0].image_url", "invalid_media");
    rejected(
        body({{"content",
               {{{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,***="}}}}}}}),
        "input.content[0].image_url", "invalid_media");
    rejected(body({{"content",
                    {{{"type", "image_url"}, {"image_url", {{"url", kPng}, {"detail", "max"}}}}}}}),
             "input.content[0].image_url.detail", "invalid_value");
    Json images = Json::array();
    for (int i = 0; i < 129; ++i) {
        images.push_back({{"type", "image_url"}, {"image_url", {{"url", kPng}}}});
    }
    rejected(body({{"content", images}}), "input.content[128]", "invalid_value");
    for (const Json& dimensions : {Json(0), Json(-3), Json(1.5), Json("256")}) {
        Json request          = body("x");
        request["dimensions"] = dimensions;
        rejected(request, "dimensions",
                 dimensions.is_number_integer() ? "invalid_value" : "invalid_type");
    }
    Json format               = body("x");
    format["encoding_format"] = "binary";
    rejected(format, "encoding_format", "invalid_value");
    Json instruction           = body("x");
    instruction["instruction"] = 1;
    rejected(instruction, "instruction", "invalid_type");
    try {
        static_cast<void>(api::parse_request("{\"model\":"));
        check(false, "accepted a truncated body");
    } catch (const ninfer::product::openai_request::RequestValidationError& error) {
        check(error.code() == "invalid_json", "a truncated body is invalid_json");
    }
}

// Decodes standard base64 back to little-endian FP32.
std::vector<float> decode_base64_floats(std::string_view text) {
    const std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<std::uint8_t> bytes;
    std::uint32_t buffer = 0;
    int bits             = 0;
    for (const char c : text) {
        if (c == '=') { break; }
        buffer = (buffer << 6U) | static_cast<std::uint32_t>(alphabet.find(c));
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(static_cast<std::uint8_t>((buffer >> bits) & 0xFFU));
        }
    }
    std::vector<float> values(bytes.size() / 4);
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::uint32_t word = 0;
        for (int b = 3; b >= 0; --b) { word = (word << 8U) | bytes[4 * i + b]; }
        values[i] = std::bit_cast<float>(word);
    }
    return values;
}

void test_response() {
    check(api::base64_floats(std::vector<float>{1.0F}) == "AACAPw==", "1.0f is 00 00 80 3f");
    check(api::base64_floats(std::vector<float>{1.0F, -2.0F, 0.5F}) == "AACAPwAAAMAAAAA/",
          "three floats encode without padding");

    ninfer::EmbeddingResult result;
    result.embeddings = {{0.1F, -0.2F, 1e-7F, -0.0F, std::numeric_limits<float>::denorm_min()},
                         {0.6F, 0.8F, 0.0F, 0.0F, 0.0F}};
    result.dimensions = 5;
    result.summary.state_tokens = 7;
    result.summary.item_tokens  = 11;
    result.summary.items        = 2;

    const Json floats =
        Json::parse(api::response_body("embedder", result, api::EncodingFormat::Float));
    check(floats.at("object") == "list" && floats.at("model") == "embedder" &&
              floats.at("usage") == Json{{"prompt_tokens", 18}, {"total_tokens", 18}},
          "the list carries the model and the input tokens as both usage counts");
    check(floats.at("data").size() == 2, "one entry per item");
    bool exact = true;
    for (std::size_t i = 0; i < 2; ++i) {
        const Json& entry = floats.at("data").at(i);
        exact             = exact && entry.at("object") == "embedding" && entry.at("index") == i;
        for (std::size_t k = 0; k < 5; ++k) {
            const float read = static_cast<float>(entry.at("embedding").at(k).get<double>());
            exact            = exact && std::bit_cast<std::uint32_t>(read) ==
                                 std::bit_cast<std::uint32_t>(result.embeddings[i][k]);
        }
    }
    check(exact, "float components read back as the same FP32 values, signed zero included");
    check(api::response_body("embedder", result, api::EncodingFormat::Float)
                  .find("[0.1,-0.2,1e-07,-0.0,1e-45]") != std::string::npos,
          "floats print as their shortest round-trip decimals, integral ones with a fraction");

    const Json encoded =
        Json::parse(api::response_body("embedder", result, api::EncodingFormat::Base64));
    bool round_trip = true;
    for (std::size_t i = 0; i < 2; ++i) {
        const std::vector<float> decoded =
            decode_base64_floats(encoded.at("data").at(i).at("embedding").get<std::string>());
        round_trip = round_trip && decoded.size() == 5;
        for (std::size_t k = 0; round_trip && k < 5; ++k) {
            round_trip = std::bit_cast<std::uint32_t>(decoded[k]) ==
                         std::bit_cast<std::uint32_t>(result.embeddings[i][k]);
        }
    }
    check(round_trip, "base64 embeddings decode to the exact FP32 vectors");
}

} // namespace

int main() {
    test_input_shapes();
    test_fields();
    test_rejections();
    test_response();
    if (failures != 0) {
        std::cerr << failures << " OpenAI embeddings product check(s) failed\n";
        return 1;
    }
    std::cout << "OpenAI embeddings product checks passed\n";
    return 0;
}
