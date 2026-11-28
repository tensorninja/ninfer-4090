#pragma once

#include <array>
#include <string_view>

namespace ninfer::targets::inkling2 {

// Embeddings on the Inkling2 family (runtime/embedding/embedding.h). The state is a system message
// holding the instruction, then the user-message opener; every item ends with `<|end_message|>`
// and the pooling token (EOS 200006), whose final-norm hidden state the embedding head reads. The
// framing is the named tokens in order; text between them is encoded literally.
inline constexpr std::array<std::string_view, 2> kEmbeddingSystemOpen  = {"<|message_system|>",
                                                                          "<|content_text|>"};
inline constexpr std::array<std::string_view, 1> kEmbeddingSystemClose = {"<|end_message|>"};
inline constexpr std::array<std::string_view, 2> kEmbeddingUserOpen    = {"<|message_user|>",
                                                                          "<|content_text|>"};
inline constexpr std::array<std::string_view, 1> kEmbeddingItemClose   = {"<|end_message|>"};
inline constexpr std::string_view kEmbeddingPoolingToken = "<|content_model_end_sampling|>";

} // namespace ninfer::targets::inkling2
