#pragma once

#include "ninfer/types.h"
#include "product/openai_embeddings/request.h"

#include <span>
#include <string>
#include <string_view>

namespace ninfer::product::openai_embeddings {

// The FP32 vector as `encoding_format: "base64"` carries it: standard base64 of its little-endian
// IEEE-754 bytes.
[[nodiscard]] std::string base64_floats(std::span<const float> values);

// `{"object": "list", "data": [{"object": "embedding", "index", "embedding"}...], "model",
// "usage": {"prompt_tokens", "total_tokens"}}`. A float embedding prints each component as the
// shortest decimal that reads back as the same FP32 value, with ".0" after an integral one. Both
// token counts are the request's input tokens: the state once, then every item.
[[nodiscard]] std::string response_body(std::string_view model, const EmbeddingResult& result,
                                        EncodingFormat format);

} // namespace ninfer::product::openai_embeddings
