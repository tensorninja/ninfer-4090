#pragma once

#include <string_view>

namespace ninfer::targets::qwen4 {

// Embeddings on the Qwen4 family (runtime/embedding/embedding.h). The state is the native
// encoder's effort-off system turn, then the instruction's own system turn, then the user-turn
// opener. Every
// item ends with `<|im_end|>` and the pooling token `<|endoftext|>` (248044), where the embedding
// head reads the final mixer's output (kEmbeddingReadout). The framing texts are encoded with
// added-token parsing; the preamble comes from the encoder itself.
inline constexpr std::string_view kEmbeddingSystemOpen   = "<|im_start|>system\n";
inline constexpr std::string_view kEmbeddingSystemClose  = "<|im_end|>\n";
inline constexpr std::string_view kEmbeddingUserOpen     = "<|im_start|>user\n";
inline constexpr std::string_view kEmbeddingItemClose    = "<|im_end|>";
inline constexpr std::string_view kEmbeddingPoolingToken = "<|endoftext|>";

// The hidden state the embedding head reads, as embedding adapter metadata names it: the final
// mixer's output gated_residual_read(residual, final_mixer), the readout decisions use too.
inline constexpr std::string_view kEmbeddingReadout = "final_mixer";

} // namespace ninfer::targets::qwen4
