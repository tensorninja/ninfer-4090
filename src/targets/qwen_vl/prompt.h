#pragma once

// Prompt structure shared by every Qwen-VL family: token ids with their modality types, the
// Vision items whose placeholder runs the ids hold, and the three-axis MRoPE positions those
// runs take. Families wrap PromptData in their own opaque prepared prompt.

#include "media/qwen_vl/preprocess.h"
#include "runtime/cache/continuation_cache.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::text {
class BytePairTokenizer;
}

namespace ninfer::targets::qwen_vl {

using PromptModality = media::qwen_vl::Modality;
using VisionGrid     = media::qwen_vl::PatchGrid;

// The Vision delimiter and placeholder ids of every Qwen-VL vocabulary.
struct VisionTokenIds {
    TokenId vision_start = 248053;
    TokenId vision_end   = 248054;
    TokenId image_pad    = 248056;
    TokenId video_pad    = 248057;
};

inline constexpr VisionTokenIds kVisionTokenIds{};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct VisionItem {
    PromptModality modality = PromptModality::Image;
    VisionGrid grid;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    // SHA-256 of the owned encoded media bytes. Grid/modality/span identity is carried
    // separately so this digest binds the content without retaining the request payload.
    std::array<std::uint8_t, 32> content_digest{};
    std::array<std::uint8_t, 32> preprocessing_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

// A content-addressed prefix boundary. Every boundary names a continuation alias that any
// later prompt sharing the exact tokens through `depth` can restore from; the ones marked
// `publish` are captured during prefill and published under that alias.
enum class PromptBoundaryKind : std::uint8_t {
    // End of the initial system/tools block: the prefix independent conversations share.
    SystemTools,
    // An assistant-turn opener. Every one is a lookup candidate; the one that equals the
    // turn-rewrite frontier publishes.
    TurnOpener,
    // A client breakpoint. Always looked up and always published.
    Explicit,
};

struct PromptBoundary {
    std::uint32_t depth     = 0;
    PromptBoundaryKind kind = PromptBoundaryKind::SystemTools;
    bool publish            = false;
};

struct PromptIdentity {
    bool reusable = true;
    // The policy-selected rewrite frontier: the lane ends the request holding its turn
    // checkpoint here.
    std::optional<std::uint32_t> turn_rewrite_boundary;
    // Opener of the last real user query; sits before that message's content so it survives a
    // client rewriting the message tail (floating synthetic reminders).
    std::optional<std::uint32_t> user_turn_boundary;
    // Strictly ascending by depth. None lies past `turn_rewrite_boundary` when it exists.
    std::vector<PromptBoundary> boundaries;
};

struct PrepareStats : media::qwen_vl::PreprocessStats {
    double seconds = 0.0;
};

struct PromptData {
    std::vector<TokenId> token_ids;
    // Per token: 0 for text, else the PromptModality of the placeholder it is.
    std::vector<std::uint8_t> token_types;
    // Axis-major [3, token_ids.size()] in temporal, height, width order.
    std::vector<std::int32_t> positions;
    // The next text position after the prompt, minus its token count.
    std::int32_t rope_delta = 0;
    // Row-major [sum(patch_count), media::qwen_vl::kPatchFeatures], in merger order.
    std::vector<float> patches;
    std::vector<VisionItem> vision_items;
    PromptIdentity identity;
    PrepareStats prepare;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    void release_media_payload() noexcept { std::vector<float>().swap(patches); }
};

// One prompt boundary with its content-addressed continuation alias. Every entry is a lookup
// candidate. A `publish` entry below the rewrite frontier is captured during prefill by the
// request that builds it; the entry at the rewrite frontier is where the lane keeps its turn
// checkpoint through decode, so its image is the completed lane's image and nothing is captured
// for it during prefill.
struct PromptBoundaryAlias {
    std::uint32_t depth     = 0;
    PromptBoundaryKind kind = PromptBoundaryKind::SystemTools;
    bool publish            = false;
    bool rewrite_frontier   = false;
    std::string alias;
};

// A complete continuation image captured at one prompt boundary during prefill.
struct CapturedContinuation {
    std::uint32_t depth = 0;
    cache::ContinuationImage image;
};

// The rendered text of one item's placeholder: an image is its merged-token run of
// <|image_pad|>; a video is, per temporal patch, `<t seconds>` and its <|video_pad|> run between
// <|vision_start|> and <|vision_end|>.
[[nodiscard]] std::string placeholder_text(const VisionItem& item);
// The same placeholder as token ids; the timestamps encode as ordinary text.
[[nodiscard]] std::vector<TokenId> placeholder_ids(const VisionItem& item,
                                                   const text::BytePairTokenizer& tokenizer);

// Appends a preprocessed item and its patches; `bytes` are the owned encoded media it came from.
void append_media(PromptData& prompt, media::qwen_vl::PreparedMedia media,
                  std::span<const std::uint8_t> bytes);

// Token types from the placeholder ids, the final budget check with the prompt's token count,
// and the MRoPE positions. `stats` holds every media charge.
void finish_prompt(PromptData& prompt, media::qwen_vl::PreprocessStats stats,
                   const media::qwen_vl::PreprocessOptions& options);

// Qwen-VL get_rope_index: text runs advance all three axes together, a placeholder run takes its
// item's (t, h, w) grid at the current position and advances by its larger spatial extent. Fills
// every item's token spans and the rope delta.
void assign_mrope(PromptData& prompt);

// Text-only positions: index on every axis, rope delta 0, all token types text.
void assign_text_positions(PromptData& prompt);

} // namespace ninfer::targets::qwen_vl
