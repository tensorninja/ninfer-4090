#pragma once

#include <string_view>

namespace ninfer::targets::inkling2 {

// Embeddings on the Inkling2 family. The state is the system message holding the instruction, then
// the user-message opener; every item ends with `<|end_message|>` and this pooling token (EOS
// 200006), whose final-norm hidden state the embedding head reads.
inline constexpr std::string_view kEmbeddingPoolingToken = "<|content_model_end_sampling|>";

} // namespace ninfer::targets::inkling2
