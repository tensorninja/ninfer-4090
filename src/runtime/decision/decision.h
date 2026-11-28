#pragma once

#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime::decision {

// System One decision layout (kev model.encode with its serving limits), shared by every family
// that serves decisions. A decision is the state row [state delimiter, state...] followed, per
// question in request order, by the branch [question delimiter, instructions..., (option open,
// option..., option close)..., decide delimiter]. Every branch sees the state and itself only.
// Readouts are the final-norm hidden states at each option close and at the decide delimiter.
// The delimiter tokens are the family's: only their roles and order are shared.

// The state row holds at most this many tokens including its delimiter. A state plus one branch
// holds at most kMaxRowTokens.
inline constexpr std::uint32_t kMaxStateTokens = 65536;
inline constexpr std::uint32_t kMaxRowTokens   = kMaxStateTokens + 8192;
inline constexpr DecisionLimits kLimits{kMaxStateTokens, kMaxRowTokens};
// Image parts of one decision: the state's and every question's, each occurrence counted.
inline constexpr std::size_t kMaxImages = 128;

// Apply the limit to the encoded state, including its delimiter. Return the number discarded.
[[nodiscard]] std::size_t admit_state(std::vector<TokenId>& tokens, DecisionStateOverflow overflow,
                                      bool has_images);

// Delimiter token names in kev's order: state, question, option open, option close, decide.
using DelimiterNames = std::array<std::string_view, 5>;

struct Delimiters {
    TokenId state        = -1;
    TokenId question     = -1;
    TokenId option_open  = -1;
    TokenId option_close = -1;
    TokenId decide       = -1;
};

// The branch tape of a prepared decision and its accounting. The state itself is the family's
// prepared prompt, held beside this by DecisionPrompt.
struct DecisionLayout {
    std::vector<TokenId> branch_tokens;
    std::vector<DecisionBranch> branches;
    DecisionSummary summary;

    [[nodiscard]] std::uint32_t state_tokens() const noexcept { return summary.state_tokens; }
};

// `branch_media` holds the family's distinct question images that DecisionBranch::images name.
template <class State, class BranchMedia>
struct DecisionPrompt : DecisionLayout {
    State state;
    // State depths (delimiter included) at the client's explicit cache breakpoints: ascending,
    // distinct, past the delimiter and within the state. A text part's breakpoint snaps back to
    // the last token boundary at or before the part's end; an image part's follows the image's
    // last token.
    std::vector<std::uint32_t> cache_breakpoints;
    // DecisionInput::cache_key and cache_mode; prompt_cache.h derives the cache boundaries.
    std::string cache_key;
    PromptCacheMode cache_mode = PromptCacheMode::Implicit;
    BranchMedia branch_media;
    double prepare_seconds = 0.0;
};

// What one completed decision produced.
struct DecisionOutcome {
    // Per question in request order, the option probabilities in option order.
    std::vector<std::vector<float>> probabilities;
    // Embedding readout instead: per branch in request order, the leading
    // ResolvedDecisionOptions::embedding_dimensions rows of the head output, before normalization.
    std::vector<std::vector<float>> embeddings;
    // State tokens restored from the lane instead of computed.
    std::uint32_t reused_state_tokens = 0;
    std::uint32_t branch_passes       = 0;
    std::uint32_t long_branch_chunks  = 0;
    double state_seconds              = 0.0;
    double vision_seconds             = 0.0;
    double branch_seconds             = 0.0;
};

// Context a decision occupies: every branch continues the state at positions state, state + 1,
// ..., so the lane must hold the state plus its longest branch.
[[nodiscard]] std::uint64_t decision_context_tokens(const DecisionLayout& layout) noexcept;

// kev's user-text rule: every `<|name|>` whose name is one or more ASCII word characters is
// rewritten to `<¦name¦>` (U+00A6) before tokenization, so caller text can never produce the
// delimiters or any other `<|...|>` control token.
[[nodiscard]] std::string escape_decision_text(std::string_view text);

// escape_decision_text of the concatenation of `texts`, and the byte offset in it at which each
// text ends. An end inside a `<|name|>` that spans two texts maps to the start of its escape.
struct EscapedTexts {
    std::string text;
    std::vector<std::size_t> ends;
};

[[nodiscard]] EscapedTexts escape_decision_texts(std::span<const std::string_view> texts);

// The family tokenizer seen by the layout: token ids of one already-escaped text, and the id of
// one named added token (throwing std::out_of_range when it is absent).
using TextEncoder = std::function<std::vector<TokenId>(std::string_view)>;
using TokenLookup = std::function<TokenId(std::string_view)>;

[[nodiscard]] Delimiters resolve_delimiters(const DelimiterNames& names,
                                            const TokenLookup& token_id);

// A state of only User items as one part sequence: each item's parts in order, with a "\n\n"
// Text part between items. Families concatenate adjacent Text parts into one escaped run. Nullopt
// when the state holds any other item kind.
[[nodiscard]] std::optional<std::vector<const ContentPart*>>
user_state_parts(std::span<const DecisionItem> state);

// Image parts of the state and of every question.
[[nodiscard]] std::size_t count_images(const DecisionInput& input) noexcept;

// Whether any branch of a laid-out decision shows a question image.
[[nodiscard]] bool has_branch_images(const DecisionLayout& layout) noexcept;

// Appends the branches of `from`, laid out after the same state as `into`, to `into` and returns
// the index of the first appended branch. Neither layout may show a branch image: an image names
// its prompt's own branch media. The summary keeps `into`'s state and media facts.
std::uint32_t append_branches(DecisionLayout& into, const DecisionLayout& from);

// One question image as the family renders it: `tokens` in the branch, of which
// [first, first + count) take the Vision rows of the family's distinct question image `item`.
struct BranchImage {
    std::vector<TokenId> tokens;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
    std::uint32_t item  = 0;
};

// Prepares the question image `part` whose request-wide image index (state images first, as
// DecisionMediaError reports it) is `index`, registering it with the family's branch media.
using ImageEncoder = std::function<BranchImage(const ContentPart& part, std::size_t index)>;

// Lays out every question's branch after a state of `state_tokens` tokens holding
// `state_images` images: escapes and encodes the texts (adjacent text parts as one run),
// renders the images through `image`, records the option and decide readouts and image spans,
// and rejects a branch that does not fit kMaxRowTokens with the state. Fills every summary
// member except the state's own media and truncation facts, adding the question images to the
// state's media counts.
void layout_decision_branches(const TextEncoder& encode, const ImageEncoder& image,
                              const Delimiters& delimiters, const DecisionInput& input,
                              std::size_t state_tokens, std::size_t state_images,
                              DecisionLayout& layout);

} // namespace ninfer::runtime::decision
