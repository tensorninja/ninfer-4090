#pragma once

#include <string_view>

namespace ninfer::targets::qwen3_8 {

// Embeddings on the Qwen3.8 family (runtime/embedding/embedding.h). The state is the chat
// template's system turn holding the instruction, then the user-turn opener; every item ends with
// `<|im_end|>` and the pooling token, whose final-norm hidden state the embedding head reads. The
// framing texts are encoded with added-token parsing.
inline constexpr std::string_view kEmbeddingSystemOpen   = "<|im_start|>system\n";
inline constexpr std::string_view kEmbeddingSystemClose  = "<|im_end|>\n";
inline constexpr std::string_view kEmbeddingUserOpen     = "<|im_start|>user\n";
inline constexpr std::string_view kEmbeddingItemClose    = "<|im_end|>";
inline constexpr std::string_view kEmbeddingPoolingToken = "<|endoftext|>";

} // namespace ninfer::targets::qwen3_8
