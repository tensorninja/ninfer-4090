#include "product/openai_embeddings/request.h"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer::product::openai_embeddings {
namespace {

using openai_request::array;
using openai_request::field;
using openai_request::fields;
using openai_request::index;
using openai_request::invalid;
using openai_request::Json;
using openai_request::one_of;
using openai_request::present;
using openai_request::required;
using openai_request::text;

constexpr std::size_t kInputLimit = 10485760;
constexpr std::size_t kPartLimit  = 16384;
constexpr std::size_t kImageLimit = 128;

bool integer(const Json& value) { return value.is_number_integer(); }

// Token ids are read with the client's tokenizer, which is not this model's.
[[noreturn]] void token_ids(std::string_view param) {
    invalid(param, "Token-id input is not supported; send text.", "invalid_type");
}

const std::string& nonempty_text(const Json& value, std::string_view param) {
    const std::string& string = text(value, param, kInputLimit);
    if (string.empty()) { invalid(param, "Expected a non-empty string."); }
    return string;
}

// `{"type": "image_url", "image_url": {"url": ..., "detail"?: ...}}`. Media errors name the
// part's `image_url`.
ContentPart image_part(Input& input, const Json& part, std::string_view path) {
    fields(part, path, {"type", "image_url"});
    if (input.images.size() == kImageLimit) {
        invalid(path, "Embeddings supports at most 128 images per request.");
    }
    const std::string param = field(path, "image_url");
    const Json& image_url   = required(part, "image_url", path);
    fields(image_url, param, {"url", "detail"});
    input.images.push_back(openai_request::image_source(required(image_url, "url", param), param));
    ContentPart result{.kind = ContentPartKind::Image};
    if (const Json* detail = present(image_url, "detail")) {
        result.detail = openai_request::image_detail(*detail, field(param, "detail"));
    }
    return result;
}

// `{"content": string | [part, ...]}`: one item of text and image parts in order.
EmbeddingItem content_item(Input& input, const Json& item, std::string_view path) {
    fields(item, path, {"content"});
    const std::string param = field(path, "content");
    const Json& content     = required(item, "content", path);
    EmbeddingItem result;
    if (content.is_string()) {
        result.parts.push_back({.text = nonempty_text(content, param)});
        return result;
    }
    array(content, param, 1, kPartLimit);
    bool empty = true;
    for (std::size_t i = 0; i < content.size(); ++i) {
        const Json& part         = content[i];
        const std::string path_i = index(param, i);
        if (!part.is_object()) { invalid(path_i, "Expected an object.", "invalid_type"); }
        const std::string& type = text(required(part, "type", path_i), field(path_i, "type"));
        if (type == "text") {
            fields(part, path_i, {"type", "text"});
            const std::string& value =
                text(required(part, "text", path_i), field(path_i, "text"), kInputLimit);
            empty = empty && value.empty();
            result.parts.push_back({.text = value});
        } else if (type == "image_url") {
            result.parts.push_back(image_part(input, part, path_i));
            empty = false;
        } else {
            invalid(field(path_i, "type"), "Expected text or image_url.");
        }
    }
    if (empty) { invalid(param, "Expected non-empty text or an image."); }
    return result;
}

void parse_input(Input& input, const Json& value) {
    std::vector<EmbeddingItem>& items = input.embedding.items;
    if (value.is_string()) {
        items.push_back({.parts = {{.text = nonempty_text(value, "input")}}});
        return;
    }
    if (value.is_object()) {
        items.push_back(content_item(input, value, "input"));
        return;
    }
    if (!value.is_array()) {
        invalid("input", "Expected a string, an array, or a content object.", "invalid_type");
    }
    if (!value.empty() && integer(value.front())) { token_ids("input"); }
    array(value, "input", 1, kMaximumEmbeddingItems);
    items.reserve(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) {
        const Json& item       = value[i];
        const std::string path = index("input", i);
        if (item.is_string()) {
            items.push_back({.parts = {{.text = nonempty_text(item, path)}}});
        } else if (item.is_object()) {
            items.push_back(content_item(input, item, path));
        } else if (integer(item) || (item.is_array() && (item.empty() || integer(item.front())))) {
            token_ids(path);
        } else {
            invalid(path, "Expected a string or a content object.", "invalid_type");
        }
    }
}

} // namespace

Request parse_request(std::string_view body) {
    const Json root = openai_request::parse_body(body);
    fields(root, "", {"model", "input", "dimensions", "encoding_format", "user", "instruction"});
    Request request;
    request.model = text(required(root, "model", ""), "model");
    if (const Json* user = present(root, "user")) { static_cast<void>(text(*user, "user")); }
    if (const Json* instruction = present(root, "instruction")) {
        request.instruction = text(*instruction, "instruction");
    }
    if (const Json* dimensions = present(root, "dimensions")) {
        if (!dimensions->is_number_integer()) {
            invalid("dimensions", "Expected an integer.", "invalid_type");
        }
        if (dimensions->is_number_unsigned()) {
            request.dimensions = dimensions->get<std::uint64_t>();
        } else if (const std::int64_t signed_value = dimensions->get<std::int64_t>();
                   signed_value > 0) {
            request.dimensions = static_cast<std::uint64_t>(signed_value);
        }
        if (request.dimensions.value_or(0) == 0) {
            invalid("dimensions", "Expected a positive integer.");
        }
    }
    if (const Json* format = present(root, "encoding_format")) {
        one_of(*format, "encoding_format", {"float", "base64"}, "Expected float or base64.");
        request.encoding_format = format->get_ref<const std::string&>() == "base64"
                                      ? EncodingFormat::Base64
                                      : EncodingFormat::Float;
    }
    parse_input(request.input, required(root, "input", ""));
    return request;
}

std::uint32_t resolve_dimensions(const Request& request, const LoraAdapterInfo& adapter) {
    if (adapter.kind != LoraAdapterKind::Embedding || adapter.matryoshka_dims.empty()) {
        throw std::logic_error("adapter '" + adapter.name + "' is not an embedding adapter");
    }
    if (!request.dimensions) { return adapter.embedding_dim; }
    const std::uint32_t smallest = adapter.matryoshka_dims.front();
    if (*request.dimensions < smallest || *request.dimensions > adapter.embedding_dim) {
        invalid("dimensions", "Expected an integer from " + std::to_string(smallest) + " to " +
                                  std::to_string(adapter.embedding_dim) + " for model '" +
                                  adapter.name + "'.");
    }
    return static_cast<std::uint32_t>(*request.dimensions);
}

EmbeddingInput to_embedding_input(Input input,
                                  const std::function<OwnedMedia(const ImageSource&)>& acquire) {
    std::size_t next = 0;
    for (EmbeddingItem& item : input.embedding.items) {
        for (ContentPart& part : item.parts) {
            if (part.kind == ContentPartKind::Image) {
                part.image = acquire(input.images.at(next++));
            }
        }
    }
    if (next != input.images.size()) {
        throw std::logic_error("OpenAI embedding image sources do not match its image parts");
    }
    return std::move(input.embedding);
}

} // namespace ninfer::product::openai_embeddings
