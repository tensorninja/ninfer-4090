#pragma once

// The Inkling2 continuation-image codec: the canonical exact prefix, the compatibility key, the
// stable-prefix alias, the frontier/boundary metadata and the paged-KV segments. Everything here
// is host-only byte work; the device side of an image (which bytes of which lane) belongs to the
// Program.
//
// An image at frontier F holds the global-visit KV [0, F) in logical page order, the lane state
// at F and, when the retained lane holds a turn checkpoint at C <= F, the lane state at C. The KV
// below C is a prefix of the KV below F, so the checkpoint needs only its lane state. With DSpark
// the global KV carries the global draft layer's context K and V as two more BF16 planes.
//
// Lane state at frontier F: for every sliding visit, then (with DSpark) for draft layers 0 and 2,
// K then V as BF16 [head_dim, n, kv_heads] holding absolute positions [F - n, F) in order,
// n = min(F, sliding_window); then every visit's four conv streams (K, V, attention, MoE) as BF16
// [channels, kernel - 1] of the committed slot. The ring rows are stored by absolute position, so
// an image restores into any lane. The compatibility key's DSpark flag separates the two layouts.
// The frontier metadata names the LoRA adapter the state was produced under.

#include "artifact/sha256.h"
#include "core/paged_kv_cache.h"
#include "runtime/cache/continuation_cache.h"
#include "runtime/lora/bank_view.h"
#include <ninfer/targets/inkling2/frontend.h>
#include <ninfer/targets/inkling2/runtime.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2 {

// The host-side product of decoding an image: owned, pointer-free, decoded from startup-fixed
// geometry only, so the executor may produce it on a preparation thread.
struct DecodedContinuation {
    PagedKVLogicalImage global_kv;
    cache::Bytes lane;
    std::optional<cache::Bytes> checkpoint;

    [[nodiscard]] std::uint64_t host_bytes() const noexcept {
        std::uint64_t total = lane.size() + (checkpoint ? checkpoint->size() : 0U);
        for (const auto& payload : global_kv.payloads) { total += payload.size(); }
        return total;
    }
};

} // namespace ninfer::targets::inkling2

namespace ninfer::targets::inkling2::detail::image {

// ContinuationImage::format_version of every Inkling2 image.
inline constexpr std::uint32_t kImageVersion = 4;

// Message-boundary aliases older than this many are not looked up: each costs a prefix hash and
// a cache probe, and a conversation's reusable state sits at its recent turns.
inline constexpr std::size_t kMessageLookupWindow = 8;

inline constexpr std::string_view kLaneSegment       = "main.lane";
inline constexpr std::string_view kCheckpointSegment = "checkpoint.lane";
inline constexpr std::string_view kGlobalKvSegment   = "main.global_kv";

class Writer {
public:
    void u8(std::uint8_t value) { bytes_.push_back(value); }

    void u32(std::uint32_t value) {
        for (unsigned shift = 0; shift != 32; shift += 8) {
            u8(static_cast<std::uint8_t>(value >> shift));
        }
    }

    void u64(std::uint64_t value) {
        for (unsigned shift = 0; shift != 64; shift += 8) {
            u8(static_cast<std::uint8_t>(value >> shift));
        }
    }

    void i32(std::int32_t value) { u32(std::bit_cast<std::uint32_t>(value)); }

    void blob(std::span<const std::uint8_t> bytes) {
        u64(bytes.size());
        bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
    }

    void string(std::string_view value) {
        blob(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(value.data()),
                                           value.size()));
    }

    [[nodiscard]] cache::Bytes finish() && { return std::move(bytes_); }

private:
    cache::Bytes bytes_;
};

class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::uint8_t u8() {
        require(1);
        return bytes_[cursor_++];
    }

    [[nodiscard]] std::uint32_t u32() {
        std::uint32_t value = 0;
        for (unsigned shift = 0; shift != 32; shift += 8) {
            value |= static_cast<std::uint32_t>(u8()) << shift;
        }
        return value;
    }

    [[nodiscard]] std::uint64_t u64() {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift != 64; shift += 8) {
            value |= static_cast<std::uint64_t>(u8()) << shift;
        }
        return value;
    }

    [[nodiscard]] std::int32_t i32() { return std::bit_cast<std::int32_t>(u32()); }

    [[nodiscard]] std::span<const std::uint8_t> blob(std::size_t maximum) {
        const std::uint64_t size = u64();
        if (size > maximum || size > bytes_.size() - cursor_) {
            throw std::invalid_argument("continuation image field is out of bounds");
        }
        const auto out = bytes_.subspan(cursor_, static_cast<std::size_t>(size));
        cursor_ += static_cast<std::size_t>(size);
        return out;
    }

    void finish() const {
        if (cursor_ != bytes_.size()) {
            throw std::invalid_argument("continuation image field has trailing bytes");
        }
    }

private:
    void require(std::size_t size) const {
        if (size > bytes_.size() - cursor_) {
            throw std::invalid_argument("continuation image field is truncated");
        }
    }

    std::span<const std::uint8_t> bytes_;
    std::size_t cursor_ = 0;
};

inline void write_header(Writer& out, std::string_view kind) {
    out.string(kind);
    out.u32(kImageVersion);
}

inline void read_header(Reader& in, std::string_view kind) {
    const auto encoded = in.blob(kind.size());
    if (!std::equal(encoded.begin(), encoded.end(), kind.begin(), kind.end()) ||
        in.u32() != kImageVersion) {
        throw std::invalid_argument("continuation image field has an incompatible header");
    }
}

[[nodiscard]] inline cache::Bytes sha256(std::span<const std::uint8_t> bytes) {
    artifact::Sha256 hash;
    hash.update(std::as_bytes(bytes));
    const artifact::Sha256Digest digest = hash.finish();
    return cache::Bytes(digest.begin(), digest.end());
}

// --------------------------------------------------------------------------- exact prefixes

// The first replaced row makes its image digest part of this and every deeper prefix.
using Media = std::span<const ImageIdentity>;

inline Media prefix_media(Media media, std::size_t depth) {
    return media.first(std::ranges::lower_bound(media, depth, {}, &ImageIdentity::first_pad) -
                       media.begin());
}

[[nodiscard]] inline cache::Bytes encode_prefix(std::span<const TokenId> tokens, Media media) {
    Writer out;
    write_header(out, "inkling-prefix");
    out.u64(tokens.size());
    for (const TokenId token : tokens) { out.i32(token); }
    media = prefix_media(media, tokens.size());
    out.u32(static_cast<std::uint32_t>(media.size()));
    for (const auto& item : media) {
        out.u32(item.first_pad);
        out.blob(item.digest);
    }
    return std::move(out).finish();
}

[[nodiscard]] inline std::vector<TokenId> decode_prefix(std::span<const std::uint8_t> bytes,
                                                        std::size_t maximum_tokens,
                                                        std::vector<ImageIdentity>& media) {
    Reader in(bytes);
    read_header(in, "inkling-prefix");
    const std::uint64_t count = in.u64();
    if (count > maximum_tokens) {
        throw std::invalid_argument("continuation prefix exceeds the context capacity");
    }
    std::vector<TokenId> out(static_cast<std::size_t>(count));
    for (TokenId& token : out) { token = in.i32(); }
    const auto images = in.u32();
    if (images > count) { throw std::invalid_argument("invalid continuation image count"); }
    for (std::uint32_t i = 0; i < images; ++i) {
        ImageIdentity item{.first_pad = in.u32()};
        const auto bytes = in.blob(item.digest.size());
        if (bytes.size() != item.digest.size() || item.first_pad >= count || item.first_pad == 0 ||
            out[item.first_pad - 1] != 200005 || out[item.first_pad] != 200054 ||
            (!media.empty() && item.first_pad <= media.back().first_pad)) {
            throw std::invalid_argument("invalid continuation image identity");
        }
        std::ranges::copy(bytes, item.digest.begin());
        media.push_back(item);
    }
    in.finish();
    return out;
}

// SHA-256 of the canonical prefix [0, depth): the negative filter the cache carries per depth.
[[nodiscard]] inline cache::Bytes prefix_digest(std::span<const TokenId> tokens, Media media,
                                                std::uint32_t depth) {
    if (depth == 0 || depth > tokens.size()) {
        throw std::invalid_argument("continuation prefix digest depth is out of bounds");
    }
    return sha256(encode_prefix(tokens.first(depth), media));
}

// Number of leading tokens two rows share.
[[nodiscard]] inline std::uint32_t common_prefix(std::span<const TokenId> a,
                                                 std::span<const TokenId> b, Media a_media,
                                                 Media b_media) noexcept {
    const auto end = std::mismatch(
        a.begin(), a.begin() + static_cast<std::ptrdiff_t>(std::min(a.size(), b.size())),
        b.begin());
    auto depth          = static_cast<std::uint32_t>(end.first - a.begin());
    const auto mismatch = std::ranges::mismatch(a_media, b_media);
    if (mismatch.in1 != a_media.end()) { depth = std::min(depth, mismatch.in1->first_pad); }
    if (mismatch.in2 != b_media.end()) { depth = std::min(depth, mismatch.in2->first_pad); }
    return depth;
}

// Whether a lane's state at `depth` continues `prompt`: the prompt must extend strictly past the
// depth, since the next prefill needs at least one token to produce logits.
[[nodiscard]] inline bool continues(std::span<const TokenId> prompt,
                                    std::span<const TokenId> ledger, std::uint32_t depth,
                                    Media prompt_media, Media ledger_media) noexcept {
    return depth != 0 && depth < prompt.size() && depth <= ledger.size() &&
           std::equal(ledger.begin(), ledger.begin() + depth, prompt.begin()) &&
           std::ranges::equal(prefix_media(prompt_media, depth), prefix_media(ledger_media, depth));
}

// FNV-1a 64 over the ledger's token bytes as 16 hex characters: the session digest slot
// endpoints show and compare.
[[nodiscard]] inline std::string ledger_digest(std::span<const TokenId> ledger, Media media) {
    std::uint64_t hash      = 1469598103934665603ULL;
    const auto* bytes       = reinterpret_cast<const unsigned char*>(ledger.data());
    const std::size_t count = ledger.size() * sizeof(TokenId);
    for (std::size_t index = 0; index < count; ++index) {
        hash = (hash ^ bytes[index]) * 1099511628211ULL;
    }
    for (const auto& item : prefix_media(media, ledger.size())) {
        hash = (hash ^ item.first_pad) * 1099511628211ULL;
        for (const auto byte : item.digest) { hash = (hash ^ byte) * 1099511628211ULL; }
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

// ------------------------------------------------------------------- identity and aliases

// Everything a continuation's bytes depend on besides its tokens.
struct KeyInputs {
    std::string_view model_id;
    std::string_view weights_id;
    std::span<const std::uint8_t> artifact_fingerprint;
    std::uint8_t kv_storage    = 0;
    std::uint32_t page_tokens  = 0;
    std::uint32_t window       = 0;
    std::uint32_t ring_rows    = 0;
    std::uint32_t sliding      = 0;
    std::uint32_t global       = 0;
    std::uint32_t kv_heads     = 0;
    std::uint32_t head_dim     = 0;
    std::uint64_t conv_bytes   = 0;
    std::uint32_t token_domain = 0;
    bool dspark                = false;
};

[[nodiscard]] inline cache::Bytes compatibility_key(const KeyInputs& in) {
    Writer out;
    write_header(out, "ninfer/inkling2/continuation");
    out.string(in.model_id);
    out.string(in.weights_id);
    out.blob(in.artifact_fingerprint);
    out.u8(in.kv_storage);
    out.u32(in.page_tokens);
    out.u32(in.window);
    out.u32(in.ring_rows);
    out.u32(in.sliding);
    out.u32(in.global);
    out.u32(in.kv_heads);
    out.u32(in.head_dim);
    out.u64(in.conv_bytes);
    out.u32(in.token_domain);
    out.u8(in.dspark ? 1 : 0);
    return std::move(out).finish();
}

// Content-addressed alias of the exact prefix [0, depth) under one compatibility key: any prompt
// rendering that prefix derives the same name.
[[nodiscard]] inline std::string stable_alias(std::span<const std::uint8_t> key,
                                              std::span<const TokenId> tokens, Media media,
                                              std::uint32_t depth) {
    Writer canonical;
    canonical.string("ninfer/inkling2/stable-prefix-alias");
    canonical.u32(kImageVersion);
    canonical.blob(key);
    canonical.u32(depth);
    canonical.blob(encode_prefix(tokens.first(depth), media));
    const cache::Bytes digest = sha256(std::move(canonical).finish());
    constexpr char hex[]      = "0123456789abcdef";
    std::string alias("@stable/inkling2/v2/");
    for (const std::uint8_t byte : digest) {
        alias.push_back(hex[byte >> 4]);
        alias.push_back(hex[byte & 0x0f]);
    }
    return alias;
}

// The prompt's boundary aliases: the shared preamble (published by the first request that builds
// it), the recent message boundaries (looked up only) and the prompt end, which is the lane's
// turn checkpoint and is published with the completed continuation.
[[nodiscard]] inline std::vector<PromptBoundaryAlias>
boundary_aliases(std::span<const std::uint8_t> key, const PreparedPrompt& prompt) {
    std::vector<PromptBoundaryAlias> out;
    if (!prompt.reusable) { return out; }
    const std::span<const TokenId> tokens(prompt.token_ids);
    const auto size        = static_cast<std::uint32_t>(tokens.size());
    const std::size_t skip = prompt.boundaries.size() > kMessageLookupWindow
                                 ? prompt.boundaries.size() - kMessageLookupWindow
                                 : 0;
    for (std::size_t index = 0; index < prompt.boundaries.size(); ++index) {
        const PromptBoundary& boundary = prompt.boundaries[index];
        if (boundary.depth == 0 || boundary.depth > size) { continue; }
        const bool end = boundary.depth == size;
        if (!boundary.publish && !end && index < skip) { continue; }
        // A completed image turn checkpoints just before its closing token. Look up that
        // same depth when this message is repeated inside a longer conversation.
        const auto depth = boundary.depth - !prefix_media(prompt.media, boundary.depth).empty();
        out.push_back(PromptBoundaryAlias{.depth            = depth,
                                          .publish          = boundary.publish || end,
                                          .rewrite_frontier = end,
                                          .alias = stable_alias(key, tokens, prompt.media, depth)});
    }
    return out;
}

// -------------------------------------------------------------------------------- metadata

// `adapter` is the content fingerprint of the LoRA adapter the state was produced under, all zero
// for the base weights: the state encodes those weights, so it continues no other adapter.
struct FrontierMetadata {
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    runtime::lora::Fingerprint adapter{};
};

inline constexpr runtime::lora::Fingerprint kBaseAdapter{};

[[nodiscard]] inline cache::Bytes encode_frontier(const FrontierMetadata& metadata) {
    Writer out;
    write_header(out, "inkling-frontier");
    out.u32(metadata.execution_frontier);
    out.u32(metadata.ledger_frontier);
    for (const std::uint8_t byte : metadata.adapter) { out.u8(byte); }
    return std::move(out).finish();
}

[[nodiscard]] inline FrontierMetadata decode_frontier(std::span<const std::uint8_t> bytes) {
    Reader in(bytes);
    read_header(in, "inkling-frontier");
    FrontierMetadata out{.execution_frontier = in.u32(), .ledger_frontier = in.u32()};
    for (std::uint8_t& byte : out.adapter) { byte = in.u8(); }
    in.finish();
    // A prefix-only image ends at its frontier; a session image also carries the sampled token
    // its next round executes.
    if (out.execution_frontier == 0 || (out.ledger_frontier != out.execution_frontier &&
                                        out.ledger_frontier != out.execution_frontier + 1U)) {
        throw std::invalid_argument("continuation frontier metadata is inconsistent");
    }
    return out;
}

[[nodiscard]] inline cache::Bytes encode_boundary(std::optional<std::uint32_t> frontier) {
    Writer out;
    write_header(out, "inkling-boundary");
    out.u8(frontier ? 1 : 0);
    out.u32(frontier.value_or(0));
    return std::move(out).finish();
}

[[nodiscard]] inline std::optional<std::uint32_t>
decode_boundary(std::span<const std::uint8_t> bytes) {
    Reader in(bytes);
    read_header(in, "inkling-boundary");
    const std::uint8_t valid     = in.u8();
    const std::uint32_t frontier = in.u32();
    in.finish();
    if (valid > 1 || (valid == 0 && frontier != 0) || (valid == 1 && frontier == 0)) {
        throw std::invalid_argument("continuation boundary metadata is inconsistent");
    }
    return valid != 0 ? std::optional<std::uint32_t>(frontier) : std::nullopt;
}

// ------------------------------------------------------------------------- decision states

// Image kind `decision_state`: one System One decision state prefix of d tokens, where d is the
// whole state S or a prompt-cache breakpoint inside it: the global KV [0, d) and the lane state at
// d over the sliding visits only (no draft layers), with no sampled token or turn checkpoint. Its
// key extends the chat key, so an image of either kind fails the other kind's first identity
// comparison. The frontier digest and the alias cover the canonical prefix [0, d) of the state row
// (tokens, and the identity and first pad of every image inside it) and, for the whole state, the
// frontend's preprocessing digest; the metadata names the decision adapter whose weights the state
// encodes.
[[nodiscard]] inline cache::Bytes
decision_state_compatibility_key(std::span<const std::uint8_t> continuation_key,
                                 std::size_t target_planes) {
    Writer out;
    write_header(out, "inkling-decision-state-abi");
    out.blob(continuation_key);
    out.u64(target_planes);
    return std::move(out).finish();
}

[[nodiscard]] inline cache::Bytes decision_state_prefix(const PreparedPrompt& state,
                                                        std::uint32_t depth) {
    if (depth == 0 || depth > state.token_ids.size()) {
        throw std::invalid_argument("decision state prefix depth is out of bounds");
    }
    return encode_prefix(std::span<const TokenId>(state.token_ids).first(depth), state.media);
}

[[nodiscard]] inline cache::Bytes decision_state_prefix(const PreparedPrompt& state) {
    return decision_state_prefix(state, static_cast<std::uint32_t>(state.token_ids.size()));
}

// The preprocessing digest an image of the state prefix [0, d) is named and verified with. The
// frontend's digest covers the whole state row, so only the whole state carries it; a prefix
// inside the state is identified by its canonical prefix alone, under the build's one decision
// image preprocessing profile.
[[nodiscard]] inline artifact::Sha256Digest
decision_state_preprocessing(const PreparedPrompt& state, std::uint32_t depth) {
    return depth == state.token_ids.size() ? state.preprocessing_digest : artifact::Sha256Digest{};
}

[[nodiscard]] inline cache::Bytes
decision_state_digest(std::span<const std::uint8_t> prefix,
                      const artifact::Sha256Digest& preprocessing) {
    Writer canonical;
    canonical.blob(prefix);
    canonical.blob(preprocessing);
    return sha256(std::move(canonical).finish());
}

[[nodiscard]] inline std::string decision_state_alias(std::span<const std::uint8_t> decision_key,
                                                      const PreparedPrompt& state,
                                                      std::uint32_t depth) {
    if (state.token_ids.empty() ||
        state.token_ids.size() > std::numeric_limits<std::uint32_t>::max() || depth == 0 ||
        depth > state.token_ids.size()) {
        throw std::invalid_argument("decision state alias needs a state row prefix");
    }
    Writer canonical;
    canonical.string("ninfer/inkling2/decision-state-alias");
    canonical.u32(kImageVersion);
    canonical.blob(decision_key);
    canonical.u32(depth);
    canonical.blob(decision_state_digest(decision_state_prefix(state, depth),
                                         decision_state_preprocessing(state, depth)));
    const cache::Bytes digest = sha256(std::move(canonical).finish());
    constexpr char hex[]      = "0123456789abcdef";
    std::string alias("@decision/inkling2/v1/");
    for (const std::uint8_t byte : digest) {
        alias.push_back(hex[byte >> 4]);
        alias.push_back(hex[byte & 0x0f]);
    }
    return alias;
}

struct DecisionStateMetadata {
    std::uint32_t state_tokens = 0;
    runtime::lora::Fingerprint adapter{};
    artifact::Sha256Digest preprocessing{};
};

[[nodiscard]] inline cache::Bytes encode_decision_state(const DecisionStateMetadata& metadata) {
    Writer out;
    write_header(out, "inkling-decision-state");
    out.u32(metadata.state_tokens);
    for (const std::uint8_t byte : metadata.adapter) { out.u8(byte); }
    for (const std::uint8_t byte : metadata.preprocessing) { out.u8(byte); }
    return std::move(out).finish();
}

[[nodiscard]] inline DecisionStateMetadata
decode_decision_state(std::span<const std::uint8_t> bytes) {
    Reader in(bytes);
    read_header(in, "inkling-decision-state");
    DecisionStateMetadata out{.state_tokens = in.u32()};
    for (std::uint8_t& byte : out.adapter) { byte = in.u8(); }
    for (std::uint8_t& byte : out.preprocessing) { byte = in.u8(); }
    in.finish();
    if (out.state_tokens == 0) {
        throw std::invalid_argument("decision state metadata names an empty state");
    }
    return out;
}

// ------------------------------------------------------------------------------- paged KV

// One descriptor segment plus one segment per plane: a PageMajor plane payload is dense in
// logical page order, so the cache's content-addressed chunking shares every unchanged page
// prefix with the image published one turn earlier.
[[nodiscard]] inline std::string paged_plane_segment(std::size_t plane) {
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), ".p%03zu", plane);
    return std::string(kGlobalKvSegment) + suffix;
}

[[nodiscard]] inline std::string paged_descriptor_segment() {
    return std::string(kGlobalKvSegment) + ".kv";
}

inline void emit_paged(std::map<std::string, cache::Bytes>& segments, PagedKVLogicalImage&& image) {
    Writer out;
    write_header(out, "paged-kv");
    out.u32(image.valid_tokens);
    out.u64(image.planes.size());
    for (const PagedKVPlaneSpec& spec : image.planes) {
        out.u8(static_cast<std::uint8_t>(spec.dtype));
        out.i32(spec.leading_extent);
        out.i32(spec.head_extent);
        out.u64(spec.alignment);
    }
    segments.emplace(paged_descriptor_segment(), std::move(out).finish());
    for (std::size_t index = 0; index < image.payloads.size(); ++index) {
        segments.emplace(paged_plane_segment(index), std::move(image.payloads[index]));
    }
}

[[nodiscard]] inline PagedKVLogicalImage
decode_paged(const std::map<std::string, cache::Bytes>& segments, const PagedKVPool& pool,
             std::uint32_t valid_tokens, std::size_t planes) {
    const auto descriptor = segments.find(paged_descriptor_segment());
    if (descriptor == segments.end()) {
        throw std::invalid_argument("paged KV image is missing its descriptor");
    }
    Reader in(descriptor->second);
    read_header(in, "paged-kv");
    PagedKVLogicalImage out;
    out.valid_tokens = in.u32();
    out.plane_order  = PagedKVPlaneOrder::PageMajor;
    if (out.valid_tokens != valid_tokens || pool.plane_order() != PagedKVPlaneOrder::PageMajor) {
        throw std::invalid_argument("paged KV image has an incompatible token extent");
    }
    if (planes > pool.plane_count() || in.u64() != planes) {
        throw std::invalid_argument("paged KV image has an incompatible plane inventory");
    }
    out.planes.resize(planes);
    for (std::size_t index = 0; index < out.planes.size(); ++index) {
        PagedKVPlaneSpec& spec           = out.planes[index];
        spec.dtype                       = static_cast<DType>(in.u8());
        spec.leading_extent              = in.i32();
        spec.head_extent                 = in.i32();
        spec.alignment                   = static_cast<std::size_t>(in.u64());
        const PagedKVPlaneSpec& expected = pool.plane_spec(index);
        if (spec.dtype != expected.dtype || spec.leading_extent != expected.leading_extent ||
            spec.head_extent != expected.head_extent || spec.alignment != expected.alignment) {
            throw std::invalid_argument("paged KV image plane geometry differs from the pool");
        }
    }
    in.finish();
    const std::size_t pages = valid_tokens == 0 ? 0U : 1U + (valid_tokens - 1U) / kPagedKVPageSize;
    out.payloads.resize(planes);
    for (std::size_t index = 0; index < out.payloads.size(); ++index) {
        const std::size_t expected = static_cast<std::size_t>(pool.plane(index).nb[3]) * pages;
        const auto payload         = segments.find(paged_plane_segment(index));
        if (payload == segments.end() || payload->second.size() != expected) {
            throw std::invalid_argument("paged KV plane payload is missing or missized");
        }
        out.payloads[index] = payload->second;
    }
    return out;
}

// The exact segment inventory of an image over a pool of `planes` planes.
[[nodiscard]] inline std::set<std::string> segment_inventory(std::size_t planes, bool boundary) {
    std::set<std::string> names{std::string(kLaneSegment), paged_descriptor_segment()};
    for (std::size_t index = 0; index < planes; ++index) {
        names.emplace(paged_plane_segment(index));
    }
    if (boundary) { names.emplace(kCheckpointSegment); }
    return names;
}

[[nodiscard]] inline bool has_inventory(const cache::ContinuationImage& image,
                                        const std::set<std::string>& expected) {
    if (image.segments.size() != expected.size()) { return false; }
    return std::all_of(image.segments.begin(), image.segments.end(),
                       [&](const auto& entry) { return expected.contains(entry.first); });
}

// ------------------------------------------------------------------------ slot snapshots

inline constexpr std::string_view kSnapshotKind = "ninfer/inkling2/session-snapshot";
inline constexpr std::size_t kMaximumBinding    = 4096;

[[nodiscard]] inline cache::Bytes encode_snapshot(std::string_view binding,
                                                  const cache::ContinuationImage& image) {
    Writer out;
    write_header(out, kSnapshotKind);
    out.string(binding);
    out.blob(cache::encode_continuation_image(image));
    return std::move(out).finish();
}

[[nodiscard]] inline cache::ContinuationImage decode_snapshot(std::span<const std::uint8_t> bytes,
                                                              std::string_view binding) {
    Reader in(bytes);
    try {
        read_header(in, kSnapshotKind);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("file is not an Inkling2 session snapshot");
    }
    const auto saved = in.blob(kMaximumBinding);
    if (!std::equal(saved.begin(), saved.end(), binding.begin(), binding.end(),
                    [](std::uint8_t a, char b) { return a == static_cast<unsigned char>(b); })) {
        throw std::invalid_argument("session snapshot was saved for a different model");
    }
    const auto payload = in.blob(std::numeric_limits<std::size_t>::max());
    in.finish();
    return cache::decode_continuation_image(payload);
}

} // namespace ninfer::targets::inkling2::detail::image
