#include "targets/qwen_vl/prefix_identity.h"

#include "artifact/sha256.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::qwen_vl {
namespace {

bool same_grid(const VisionGrid& left, const VisionGrid& right) {
    return left.temporal == right.temporal && left.height == right.height &&
           left.width == right.width;
}

bool same_spans(const std::vector<TokenSpan>& left, const std::vector<TokenSpan>& right) {
    return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin(),
                                                     [](const TokenSpan& a, const TokenSpan& b) {
                                                         return a.begin == b.begin &&
                                                                a.count == b.count;
                                                     });
}

bool same_item(const VisionItem& left, const VisionItem& right) {
    return left.modality == right.modality && same_grid(left.grid, right.grid) &&
           left.patch_begin == right.patch_begin && left.patch_count == right.patch_count &&
           left.content_digest == right.content_digest && left.timestamps == right.timestamps &&
           left.preprocessing_digest == right.preprocessing_digest &&
           same_spans(left.token_spans, right.token_spans);
}

bool prefix_item_count(const std::vector<VisionItem>& items, std::size_t tokens,
                       std::size_t* count) {
    *count          = 0;
    bool saw_suffix = false;
    for (const VisionItem& item : items) {
        if (item.token_spans.empty()) { return false; }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (first.count == 0 || last.count == 0 ||
            last.begin > std::numeric_limits<std::size_t>::max() - last.count) {
            return false;
        }
        const std::size_t end = last.begin + last.count;
        if (end <= tokens) {
            if (saw_suffix) { return false; }
            ++*count;
        } else if (first.begin >= tokens) {
            saw_suffix = true;
        } else {
            // A reusable frontier may not divide the consumers of one Vision item.
            return false;
        }
    }
    return true;
}

} // namespace

void ResidentPrefixIdentity::reserve(std::size_t tokens) {
    token_types_.reserve(tokens);
    for (auto& axis : positions_) { axis.reserve(tokens); }
}

void ResidentPrefixIdentity::clear() noexcept {
    token_types_.clear();
    for (auto& axis : positions_) { axis.clear(); }
    vision_items_.clear();
}

void ResidentPrefixIdentity::assign(const PromptData& prompt) {
    const std::size_t tokens = prompt.token_ids.size();
    if (prompt.token_types.size() != tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("prepared prompt identity metadata has an invalid shape");
    }
    token_types_ = prompt.token_types;
    for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
        const auto begin = prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * tokens);
        positions_[axis].assign(begin, begin + static_cast<std::ptrdiff_t>(tokens));
    }
    vision_items_ = prompt.vision_items;
}

void ResidentPrefixIdentity::append_generated(std::size_t count, std::int32_t rope_delta) {
    const std::size_t begin = size();
    if (count > std::numeric_limits<std::size_t>::max() - begin) {
        throw std::overflow_error("generated prefix identity length overflows size_t");
    }
    for (std::size_t offset = 0; offset < count; ++offset) {
        const std::size_t index = begin + offset;
        if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error("generated prefix position exceeds int32");
        }
        const std::int64_t position = static_cast<std::int64_t>(index) + rope_delta;
        if (position < std::numeric_limits<std::int32_t>::min() ||
            position > std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error("generated MRoPE position exceeds int32");
        }
        token_types_.push_back(0);
        for (auto& axis : positions_) { axis.push_back(static_cast<std::int32_t>(position)); }
    }
}

void ResidentPrefixIdentity::restore(std::vector<std::uint8_t> token_types,
                                     std::array<std::vector<std::int32_t>, 3> positions,
                                     std::vector<VisionItem> vision_items) {
    const std::size_t tokens = token_types.size();
    for (const auto& axis : positions) {
        if (axis.size() != tokens) {
            throw std::invalid_argument("restored prefix identity axes have inconsistent shapes");
        }
    }
    std::size_t prefix_items = 0;
    if (!prefix_item_count(vision_items, tokens, &prefix_items) ||
        prefix_items != vision_items.size()) {
        throw std::invalid_argument("restored prefix identity vision items exceed its tokens");
    }
    token_types_ = std::move(token_types);
    for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
        positions_[axis] = std::move(positions[axis]);
    }
    vision_items_ = std::move(vision_items);
}

void ResidentPrefixIdentity::truncate(std::size_t tokens) {
    if (tokens > size()) {
        throw std::out_of_range("cannot extend resident prefix identity by truncation");
    }
    std::size_t retained_items = 0;
    if (!prefix_item_count(vision_items_, tokens, &retained_items)) {
        throw std::logic_error("resident prefix truncation divides a Vision item");
    }
    token_types_.resize(tokens);
    for (auto& axis : positions_) { axis.resize(tokens); }
    vision_items_.resize(retained_items);
}

ResidentPrefixIdentitySnapshot ResidentPrefixIdentity::export_prefix(std::size_t tokens) const {
    if (tokens > size()) {
        throw std::out_of_range("cannot export beyond resident prefix identity");
    }

    ResidentPrefixIdentitySnapshot snapshot;
    snapshot.token_types.assign(token_types_.begin(),
                                token_types_.begin() + static_cast<std::ptrdiff_t>(tokens));
    for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
        snapshot.positions[axis].assign(positions_[axis].begin(),
                                        positions_[axis].begin() +
                                            static_cast<std::ptrdiff_t>(tokens));
    }
    // Keep complete items, including suffix and frontier-crossing items. prefix_matches uses them
    // to decide whether a frontier is reusable, so pruning here would duplicate that policy.
    snapshot.vision_items = vision_items_;
    return snapshot;
}

void ResidentPrefixIdentity::restore(ResidentPrefixIdentitySnapshot snapshot) {
    for (const auto& axis : snapshot.positions) {
        if (axis.size() != snapshot.token_types.size()) {
            throw std::invalid_argument("resident prefix identity snapshot has an invalid shape");
        }
    }
    token_types_  = std::move(snapshot.token_types);
    positions_    = std::move(snapshot.positions);
    vision_items_ = std::move(snapshot.vision_items);
}

bool ResidentPrefixIdentity::matches(const PromptData& prompt, std::size_t count) const {
    const std::size_t prompt_tokens = prompt.token_ids.size();
    if (count > prompt_tokens || count > size() || prompt.token_types.size() != prompt_tokens ||
        prompt.positions.size() != 3 * prompt_tokens) {
        return false;
    }
    if (!std::equal(prompt.token_types.begin(),
                    prompt.token_types.begin() + static_cast<std::ptrdiff_t>(count),
                    token_types_.begin())) {
        return false;
    }
    for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
        const auto begin =
            prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * prompt_tokens);
        if (!std::equal(begin, begin + static_cast<std::ptrdiff_t>(count),
                        positions_[axis].begin())) {
            return false;
        }
    }

    std::size_t incoming_items = 0;
    std::size_t resident_items = 0;
    if (!prefix_item_count(prompt.vision_items, count, &incoming_items) ||
        !prefix_item_count(vision_items_, count, &resident_items) ||
        incoming_items != resident_items) {
        return false;
    }
    for (std::size_t i = 0; i < incoming_items; ++i) {
        if (!same_item(prompt.vision_items[i], vision_items_[i])) { return false; }
    }
    return true;
}

bool prefix_matches(const PromptData& prompt, const std::vector<TokenId>& resident_tokens,
                    const ResidentPrefixIdentity& resident_identity, std::size_t count) {
    if (count > prompt.token_ids.size() || count > resident_tokens.size()) { return false; }
    return std::equal(prompt.token_ids.begin(),
                      prompt.token_ids.begin() + static_cast<std::ptrdiff_t>(count),
                      resident_tokens.begin()) &&
           resident_identity.matches(prompt, count);
}

std::uint32_t prefix_divergence_tokens(const PromptData& prompt,
                                       const std::vector<TokenId>& resident_tokens) {
    const std::size_t limit = std::min(prompt.token_ids.size(), resident_tokens.size());
    const auto mismatch     = std::mismatch(
        prompt.token_ids.begin(), prompt.token_ids.begin() + static_cast<std::ptrdiff_t>(limit),
        resident_tokens.begin());
    return static_cast<std::uint32_t>(mismatch.first - prompt.token_ids.begin());
}

std::uint32_t continuation_reuse_depth(const PromptData& prompt,
                                       const std::vector<TokenId>& resident_tokens,
                                       const ResidentPrefixIdentity& resident_identity,
                                       std::uint32_t frontier,
                                       std::optional<std::uint32_t> boundary) {
    const bool frontier_matches =
        prefix_matches(prompt, resident_tokens, resident_identity, frontier);
    const bool boundary_matches =
        boundary && *boundary < prompt.token_ids.size() &&
        prefix_matches(prompt, resident_tokens, resident_identity, *boundary);
    if (!frontier_matches && !boundary_matches) return 0;

    const std::uint32_t depth = frontier_matches ? frontier : *boundary;
    const auto desired        = prompt.identity.turn_rewrite_boundary;
    const bool can_keep_checkpoint =
        desired && boundary && *boundary == *desired &&
        prefix_matches(prompt, resident_tokens, resident_identity, *desired);
    return desired && *desired <= depth && !can_keep_checkpoint ? 0 : depth;
}

state_image::Bytes encode_prefix(const state_image::Codec& codec,
                                 const std::vector<TokenId>& ledger,
                                 const ResidentPrefixIdentitySnapshot& identity) {
    state_image::Writer out;
    codec.write_header(out, "qwen-prefix");
    state_image::write_i32_vector(out, ledger);
    out.u64(identity.token_types.size());
    out.raw(identity.token_types);
    for (const auto& axis : identity.positions) { state_image::write_i32_vector(out, axis); }
    out.u64(identity.vision_items.size());
    for (const VisionItem& item : identity.vision_items) {
        out.u8(static_cast<std::uint8_t>(item.modality));
        out.i32(item.grid.temporal);
        out.i32(item.grid.height);
        out.i32(item.grid.width);
        out.u64(item.patch_begin);
        out.u64(item.patch_count);
        out.raw(item.content_digest);
        out.raw(item.preprocessing_digest);
        out.u64(item.timestamps.size());
        for (const double timestamp : item.timestamps) { out.f64(timestamp); }
        out.u64(item.token_spans.size());
        for (const TokenSpan& span : item.token_spans) {
            out.u64(span.begin);
            out.u64(span.count);
        }
    }
    return std::move(out).finish();
}

PrefixData decode_prefix(const state_image::Codec& codec, std::span<const std::uint8_t> bytes,
                         std::size_t maximum_tokens) {
    state_image::Reader in(bytes);
    codec.read_header(in, "qwen-prefix");
    PrefixData out;
    out.ledger                    = state_image::read_i32_vector<TokenId>(in, maximum_tokens);
    const std::size_t token_types = in.count(maximum_tokens);
    out.identity.token_types.resize(token_types);
    for (std::uint8_t& type : out.identity.token_types) { type = in.u8(); }
    for (auto& axis : out.identity.positions) {
        axis = state_image::read_i32_vector<std::int32_t>(in, maximum_tokens);
    }
    const std::size_t item_count = in.count(maximum_tokens);
    out.identity.vision_items.resize(item_count);
    for (VisionItem& item : out.identity.vision_items) {
        const std::uint8_t modality = in.u8();
        if (modality != static_cast<std::uint8_t>(PromptModality::Image) &&
            modality != static_cast<std::uint8_t>(PromptModality::Video)) {
            throw std::invalid_argument("continuation prefix has an invalid modality");
        }
        item.modality      = static_cast<PromptModality>(modality);
        item.grid.temporal = in.i32();
        item.grid.height   = in.i32();
        item.grid.width    = in.i32();
        item.patch_begin   = in.u64();
        item.patch_count   = in.u64();
        for (std::uint8_t& byte : item.content_digest) { byte = in.u8(); }
        for (std::uint8_t& byte : item.preprocessing_digest) { byte = in.u8(); }
        item.timestamps.resize(in.count(maximum_tokens, sizeof(double)));
        for (double& timestamp : item.timestamps) { timestamp = in.f64(); }
        item.token_spans.resize(in.count(maximum_tokens, 2 * sizeof(std::uint64_t)));
        for (TokenSpan& span : item.token_spans) {
            span.begin = in.u64();
            span.count = in.u64();
        }
    }
    in.finish();
    if (out.identity.token_types.size() != out.ledger.size()) {
        throw std::invalid_argument("continuation prefix ledger and identity differ in size");
    }
    for (const auto& axis : out.identity.positions) {
        if (axis.size() != out.ledger.size()) {
            throw std::invalid_argument("continuation prefix positions have an invalid shape");
        }
    }
    return out;
}

state_image::Bytes prefix_filter_digest(const state_image::Codec& codec,
                                        const std::vector<TokenId>& ledger,
                                        ResidentPrefixIdentitySnapshot identity,
                                        std::uint32_t depth) {
    if (depth == 0 || depth > ledger.size()) {
        throw std::invalid_argument("continuation prefix filter depth is out of bounds");
    }
    ResidentPrefixIdentity resident;
    resident.restore(std::move(identity));
    resident.truncate(depth);
    std::vector<TokenId> tokens(ledger.begin(),
                                ledger.begin() + static_cast<std::ptrdiff_t>(depth));
    const state_image::Bytes exact = encode_prefix(codec, tokens, resident.export_prefix(depth));
    artifact::Sha256 hash;
    hash.update(std::as_bytes(std::span(exact)));
    const artifact::Sha256Digest digest = hash.finish();
    return state_image::Bytes(digest.begin(), digest.end());
}

state_image::Bytes prefix_filter_digest(const state_image::Codec& codec, const PromptData& prompt,
                                        std::uint32_t depth) {
    if (depth == 0 || depth > prompt.token_ids.size()) {
        throw std::invalid_argument("prompt prefix filter depth is out of bounds");
    }
    ResidentPrefixIdentity identity;
    identity.assign(prompt);
    return prefix_filter_digest(codec, prompt.token_ids,
                                identity.export_prefix(prompt.token_ids.size()), depth);
}

std::optional<std::string> boundary_alias(const state_image::Codec& codec,
                                          std::span<const std::uint8_t> compatibility_key,
                                          const PromptData& prompt, std::uint32_t depth) {
    if (!prompt.identity.reusable || depth == 0 || depth > prompt.token_ids.size() ||
        prompt.token_types.size() != prompt.token_ids.size() ||
        prompt.positions.size() != 3 * prompt.token_ids.size()) {
        return std::nullopt;
    }

    ResidentPrefixIdentity identity;
    identity.assign(prompt);
    identity.truncate(depth);
    std::vector<TokenId> tokens(prompt.token_ids.begin(),
                                prompt.token_ids.begin() + static_cast<std::ptrdiff_t>(depth));
    const state_image::Bytes exact = encode_prefix(codec, tokens, identity.export_prefix(depth));
    state_image::Writer canonical;
    canonical.string("ninfer/qwen3.8/stable-prefix-alias");
    canonical.u32(2);
    canonical.blob(compatibility_key);
    canonical.u32(depth);
    canonical.blob(exact);
    const state_image::Bytes bytes = std::move(canonical).finish();
    artifact::Sha256 hash;
    hash.update(std::as_bytes(std::span(bytes)));
    const artifact::Sha256Digest digest = hash.finish();
    constexpr char hex[]                = "0123456789abcdef";
    // The cache treats an alias name as opaque and carries what it means in AliasKind, so this
    // namespace exists only to keep the target's own alias space distinct from a routing hint.
    std::string alias("@stable/v2/");
    alias.reserve(alias.size() + 64);
    for (const std::uint8_t byte : digest) {
        alias.push_back(hex[byte >> 4]);
        alias.push_back(hex[byte & 0x0f]);
    }
    return alias;
}

std::vector<PromptBoundaryAlias> boundary_aliases(const state_image::Codec& codec,
                                                  std::span<const std::uint8_t> compatibility_key,
                                                  const PromptData& prompt) {
    std::vector<PromptBoundaryAlias> result;
    if (!prompt.identity.reusable) return result;
    std::size_t openers = 0;
    for (const PromptBoundary& boundary : prompt.identity.boundaries) {
        if (boundary.kind == PromptBoundaryKind::TurnOpener) ++openers;
    }
    const std::size_t skipped_openers =
        openers > kTurnOpenerLookupWindow ? openers - kTurnOpenerLookupWindow : 0;
    std::size_t opener_index = 0;
    result.reserve(prompt.identity.boundaries.size());
    for (const PromptBoundary& boundary : prompt.identity.boundaries) {
        if (boundary.kind == PromptBoundaryKind::TurnOpener && opener_index++ < skipped_openers) {
            continue;
        }
        std::optional<std::string> alias =
            boundary_alias(codec, compatibility_key, prompt, boundary.depth);
        if (!alias) continue;
        result.push_back(PromptBoundaryAlias{
            .depth            = boundary.depth,
            .kind             = boundary.kind,
            .publish          = boundary.publish,
            .rewrite_frontier = prompt.identity.turn_rewrite_boundary == boundary.depth,
            .alias            = std::move(*alias)});
    }
    return result;
}

std::optional<std::uint32_t>
next_prefill_checkpoint(std::uint32_t cursor, std::span<const std::uint32_t> boundaries,
                        std::optional<std::uint32_t> turn,
                        std::optional<std::uint32_t> user_turn) noexcept {
    std::optional<std::uint32_t> next;
    for (const std::uint32_t boundary : boundaries) {
        if (boundary > cursor) {
            next = boundary;
            break;
        }
    }
    if (user_turn && *user_turn > cursor && (!next || *user_turn < *next)) next = user_turn;
    if (turn && *turn > cursor && (!next || *turn < *next)) next = turn;
    return next;
}

} // namespace ninfer::targets::qwen_vl
