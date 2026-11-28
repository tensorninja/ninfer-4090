#pragma once

#include <string_view>

namespace ninfer::targets::qwen3_8 {

// Embeddings on the Qwen3.8 family. The state is the system turn holding the instruction, then the
// user-turn opener; every item ends with `<|im_end|>` and this pooling token, whose final-norm
// hidden state the embedding head reads.
inline constexpr std::string_view kEmbeddingPoolingToken = "<|endoftext|>";

} // namespace ninfer::targets::qwen3_8
