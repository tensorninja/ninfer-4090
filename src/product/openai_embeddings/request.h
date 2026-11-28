#pragma once

// OpenAI `POST /v1/embeddings` requests: `input` as a string, an array of strings, a typed-content
// item `{"content": ...}` (llama.cpp's multimodal shape), or an array mixing strings and items;
// `dimensions`, `encoding_format`, `user`, and NInfer's `instruction`.

#include "ninfer/types.h"
#include "product/openai_request/validation.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::product::openai_embeddings {

using openai_request::ImageSource;

enum class EncodingFormat : std::uint8_t { Float, Base64 };

// A validated embedding whose image parts carry no bytes yet; `images` holds their sources in
// item order, the order DecisionMediaError indexes.
struct Input {
    EmbeddingInput embedding;
    std::vector<ImageSource> images;
};

struct Request {
    std::string model;
    Input input;
    // Absent: the adapter's default instruction. Present and empty: no system turn.
    std::optional<std::string> instruction;
    // Absent: the adapter's embedding_dim. Present: a positive integer, not yet checked against
    // the adapter (see resolve_dimensions).
    std::optional<std::uint64_t> dimensions;
    EncodingFormat encoding_format = EncodingFormat::Float;
};

// Throws openai_request::RequestValidationError.
[[nodiscard]] Request parse_request(std::string_view body);

// The output width the adapter serves for the request: its embedding_dim by default, otherwise
// any width from its smallest Matryoshka width to embedding_dim. Throws a 400 on `dimensions`.
[[nodiscard]] std::uint32_t resolve_dimensions(const Request& request,
                                               const LoraAdapterInfo& adapter);

[[nodiscard]] EmbeddingInput
to_embedding_input(Input input, const std::function<OwnedMedia(const ImageSource&)>& acquire);

} // namespace ninfer::product::openai_embeddings
