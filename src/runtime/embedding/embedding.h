#pragma once

#include "ninfer/types.h"
#include "runtime/decision/decision.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::runtime::embedding {

// Embedding layout, shared by every family that serves embeddings. An embedding runs on the
// decision route as a prefill-only request: the state row is the family's fixed preamble, the
// system turn holding the escaped instruction (absent for an empty instruction), then the
// user-turn opener; each item is a branch [escaped text and image placeholders in part order, end
// of turn, pooling token] that continues the state alone. Each branch reads out at its last token,
// where a decision reads its decide delimiter. Only the framing tokens are the family's.

// The state row holds at most this many tokens; an item branch at most kMaxItemTokens (the
// adapter's max_item_tokens may lower it); the state plus every item at most kMaxInputTokens.
inline constexpr std::uint32_t kMaxStateTokens = 8192;
inline constexpr std::uint32_t kMaxItemTokens  = 32768;
inline constexpr std::uint64_t kMaxInputTokens = 262144;
// Image parts of one embedding request, each occurrence counted.
inline constexpr std::size_t kMaxImages = 128;
// Items of one embedding branch pass: its readout columns bound the Program's head scratch.
inline constexpr std::uint32_t kMaxReadoutsPerPass = 512;

// The family's turn framing as token ids.
struct Framing {
    // Opens every state ahead of the instruction turn: Qwen4's effort-off system turn, which its
    // native encoder renders first in every chat. Empty for the other families.
    std::vector<TokenId> preamble;
    std::vector<TokenId> system_open;
    std::vector<TokenId> system_close;
    std::vector<TokenId> user_open;
    // Closes an item's user turn, before the pooling token.
    std::vector<TokenId> item_close;
    TokenId pooling = -1;
};

[[nodiscard]] std::size_t count_images(const EmbeddingInput& input) noexcept;

// The state row: the preamble, then [system_open, escaped instruction, system_close] when the
// instruction is not empty, then user_open. Throws DecisionInputError beyond kMaxStateTokens.
[[nodiscard]] std::vector<TokenId> layout_state(const decision::TextEncoder& encode,
                                                const Framing& framing,
                                                std::string_view instruction);

// Lays out every item's branch after a state of `state_tokens` tokens, escaping and encoding each
// run of adjacent text parts as one string and rendering images through `image` (request-wide
// image indices in item order). Throws std::invalid_argument for an empty request or item and
// DecisionInputError for an item or request over its token limit. Fills the layout's summary as a
// decision's: one question per item and no options.
void layout_items(const decision::TextEncoder& encode, const decision::ImageEncoder& image,
                  const Framing& framing, const EmbeddingInput& input, std::size_t state_tokens,
                  decision::DecisionLayout& layout);

[[nodiscard]] EmbeddingSummary summarize(const decision::DecisionLayout& layout) noexcept;

// The output width an adapter serves for a requested width: zero selects embedding_dim; any other
// width must lie in [the smallest Matryoshka width, embedding_dim]. Throws std::invalid_argument.
[[nodiscard]] std::uint32_t resolve_dimensions(const LoraAdapterInfo& adapter,
                                               std::uint32_t requested);

// The first `dimensions` components of one head output divided by their Euclidean norm, evaluated
// in FP64 and rounded to FP32. A zero vector stays zero.
[[nodiscard]] std::vector<float> normalize(std::span<const float> head_output,
                                           std::uint32_t dimensions);

} // namespace ninfer::runtime::embedding
