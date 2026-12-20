#pragma once

#include <string_view>

namespace ninfer::targets::muse_glimmer {

// Embeddings on the Muse Glimmer family (runtime/embedding/embedding.h). The state opens with
// `<|begin_of_text|>`, then the instruction's compact system turn, then the user-turn opener.
// Every item ends with `<|eot|>` and the pooling token `<|end_of_text|>` (200001), where the
// embedding head reads the final RMSNorm's output (kEmbeddingReadout). The framing texts are
// encoded with added-token parsing.
inline constexpr std::string_view kEmbeddingPreamble     = "<|begin_of_text|>";
inline constexpr std::string_view kEmbeddingSystemOpen   = "<|start|>system<|message|>";
inline constexpr std::string_view kEmbeddingSystemClose  = "<|eot|>";
inline constexpr std::string_view kEmbeddingUserOpen     = "<|start|>user<|message|>";
inline constexpr std::string_view kEmbeddingItemClose    = "<|eot|>";
inline constexpr std::string_view kEmbeddingPoolingToken = "<|end_of_text|>";

// The hidden state the embedding head reads, as embedding adapter metadata names it: the final
// RMSNorm with its plain gain, the readout decisions use too.
inline constexpr std::string_view kEmbeddingReadout = "final_norm";

} // namespace ninfer::targets::muse_glimmer
