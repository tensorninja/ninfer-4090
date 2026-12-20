#pragma once

// The Muse Glimmer continuation-image codec: the canonical exact prefix, the compatibility key,
// the stable-prefix alias, the frontier/boundary metadata and the paged-KV segments. Everything
// here is host-only byte work; the device side of an image (which bytes of which lane) belongs to
// the Program.
//
// An image at frontier F holds the global-layer KV [0, F) in logical page order, the lane state at
// F and, when the retained lane holds a turn checkpoint at C <= F, the lane state at C. The KV
// below C is a prefix of the KV below F, so the checkpoint needs only its lane state.
//
// Lane state at frontier F: for every sliding layer, K then V as BF16 [head_dim, n, kv_heads]
// holding absolute positions [F - n, F) in order, n = min(F, 2047) (the rows a query at F reads).
// The ring rows are stored by absolute position, so an image restores into any lane.

#include "artifact/sha256.h"
#include "core/paged_kv_cache.h"
#include "runtime/cache/continuation_cache.h"
#include <ninfer/targets/muse_glimmer/frontend.h>
#include <ninfer/targets/muse_glimmer/runtime.h>

#include <algorithm>
#include <array>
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

namespace ninfer::targets::muse_glimmer {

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

} // namespace ninfer::targets::muse_glimmer

namespace ninfer::targets::muse_glimmer::detail::image {

// ContinuationImage::format_version of every Muse Glimmer image.
inline constexpr std::uint32_t kImageVersion = 3;

// The content fingerprint of the LoRA adapter whose weights produced a state; all zero for the
// base weights.
using AdapterFingerprint = std::array<std::uint8_t, 32>;

// Message-boundary aliases older than this many are not looked up: each costs a prefix hash and
// a cache probe, and a conversation's reusable state sits at its recent turns.
inline constexpr std::size_t kMessageLookupWindow = 8;

inline constexpr std::string_view kLaneSegment       = "main.lane";
inline constexpr std::string_view kCheckpointSegment = "checkpoint.lane";
inline constexpr std::string_view kGlobalKvSegment   = "main.global_kv";
// The DFlash-2 assistant's context rings at the frontier and at the turn checkpoint.
inline constexpr std::string_view kAssistantLaneSegment       = "assistant.lane";
inline constexpr std::string_view kAssistantCheckpointSegment = "assistant.checkpoint";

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

[[nodiscard]] inline std::string hex_alias(std::string_view prefix, const cache::Bytes& digest) {
    constexpr char hex[] = "0123456789abcdef";
    std::string alias(prefix);
    for (const std::uint8_t byte : digest) {
        alias.push_back(hex[byte >> 4]);
        alias.push_back(hex[byte & 0x0f]);
    }
    return alias;
}

// --------------------------------------------------------------------------- exact prefixes

// Processor identity includes modality, grid, sampling indices, rate and both RGB frames.
// Timestamp text and delimiters are already in the token stream. Never hash a later group
// into a prefix just because it belongs to the same video.
struct MediaRun {
    std::uint32_t span_begin, begin, count, feature_row, group;
    artifact::Sha256Digest identity;
    bool operator==(const MediaRun&) const = default;
};

using MediaIdentity = std::vector<MediaRun>;

[[nodiscard]] inline MediaIdentity media_identity(const PreparedPrompt& prompt) {
    MediaIdentity out;
    for (const auto& span : prompt.media) {
        for (const auto& run : span.runs) {
            out.push_back({span.first_token, run.token_begin, run.count, run.feature_row, run.group,
                           span.item.groups[run.group].identity});
        }
    }
    return out;
}

[[nodiscard]] inline cache::Bytes encode_prefix(std::span<const TokenId> tokens,
                                                const MediaIdentity& media) {
    Writer out;
    write_header(out, "muse-glimmer-prefix");
    out.u64(tokens.size());
    for (const TokenId token : tokens) { out.i32(token); }
    const auto end = std::find_if(media.begin(), media.end(),
                                  [&](const MediaRun& run) { return run.begin >= tokens.size(); });
    out.u64(end - media.begin());
    for (auto it = media.begin(); it != end; ++it) {
        out.u32(it->span_begin);
        out.u32(it->begin);
        out.u32(it->count);
        out.u32(it->feature_row);
        out.u32(it->group);
        out.blob(it->identity);
    }
    return std::move(out).finish();
}

[[nodiscard]] inline std::vector<TokenId> decode_prefix(std::span<const std::uint8_t> bytes,
                                                        std::size_t maximum_tokens,
                                                        MediaIdentity& media) {
    Reader in(bytes);
    read_header(in, "muse-glimmer-prefix");
    const std::uint64_t count = in.u64();
    if (count > maximum_tokens) {
        throw std::invalid_argument("continuation prefix exceeds the context capacity");
    }
    std::vector<TokenId> out(static_cast<std::size_t>(count));
    for (TokenId& token : out) { token = in.i32(); }
    const auto runs = in.u64();
    if (runs > count) { throw std::invalid_argument("invalid continuation media count"); }
    std::uint64_t previous_end = 0;
    for (std::uint64_t i = 0; i < runs; ++i) {
        MediaRun run{in.u32(), in.u32(), in.u32(), in.u32(), in.u32(), {}};
        const auto digest = in.blob(run.identity.size());
        if (digest.size() != run.identity.size() || run.begin < previous_end ||
            run.begin >= count || run.span_begin > run.begin || !run.count) {
            throw std::invalid_argument("invalid continuation media run");
        }
        std::copy(digest.begin(), digest.end(), run.identity.begin());
        previous_end = std::uint64_t(run.begin) + run.count;
        media.push_back(run);
    }
    in.finish();
    return out;
}

// SHA-256 of the canonical prefix [0, depth): the negative filter the cache carries per depth.
[[nodiscard]] inline cache::Bytes prefix_digest(std::span<const TokenId> tokens,
                                                std::uint32_t depth, const MediaIdentity& media) {
    if (depth == 0 || depth > tokens.size()) {
        throw std::invalid_argument("continuation prefix digest depth is out of bounds");
    }
    return sha256(encode_prefix(tokens.first(depth), media));
}

// Number of leading tokens two rows share.
[[nodiscard]] inline std::uint32_t common_prefix(std::span<const TokenId> a,
                                                 std::span<const TokenId> b,
                                                 const MediaIdentity& left,
                                                 const MediaIdentity& right) noexcept {
    const auto end = std::mismatch(
        a.begin(), a.begin() + static_cast<std::ptrdiff_t>(std::min(a.size(), b.size())),
        b.begin());
    auto depth          = static_cast<std::uint32_t>(end.first - a.begin());
    const auto mismatch = std::mismatch(left.begin(), left.end(), right.begin(), right.end());
    if (mismatch.first != left.end()) { depth = std::min(depth, mismatch.first->begin); }
    if (mismatch.second != right.end()) { depth = std::min(depth, mismatch.second->begin); }
    return depth;
}

// Whether a lane's state at `depth` continues `prompt`: the prompt must extend strictly past the
// depth, since the next prefill needs at least one token to produce logits.
[[nodiscard]] inline bool continues(std::span<const TokenId> prompt,
                                    std::span<const TokenId> ledger, std::uint32_t depth,
                                    const MediaIdentity& left,
                                    const MediaIdentity& right) noexcept {
    return depth != 0 && depth < prompt.size() && depth <= ledger.size() &&
           common_prefix(prompt.first(depth), ledger, left, right) == depth;
}

// Slot digests are 16 hex characters: FNV-1a for plain text and the first eight bytes of the
// canonical prefix hash when the ledger includes visual rows.
[[nodiscard]] inline std::string ledger_digest(std::span<const TokenId> ledger,
                                               const MediaIdentity& media) {
    if (!media.empty() && media.front().begin < ledger.size()) {
        auto digest = sha256(encode_prefix(ledger, media));
        digest.resize(8);
        return hex_alias("", digest);
    }
    std::uint64_t hash      = 1469598103934665603ULL;
    const auto* bytes       = reinterpret_cast<const unsigned char*>(ledger.data());
    const std::size_t count = ledger.size() * sizeof(TokenId);
    for (std::size_t index = 0; index < count; ++index) {
        hash = (hash ^ bytes[index]) * 1099511628211ULL;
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
    std::uint32_t ring_rows    = 0;
    std::uint32_t window_rows  = 0;
    std::uint32_t sliding      = 0;
    std::uint32_t global       = 0;
    std::uint32_t kv_heads     = 0;
    std::uint32_t head_dim     = 0;
    std::uint32_t token_domain = 0;
};

[[nodiscard]] inline cache::Bytes compatibility_key(const KeyInputs& in) {
    Writer out;
    write_header(out, "ninfer/muse_glimmer/continuation");
    out.string(in.model_id);
    out.string(in.weights_id);
    out.blob(in.artifact_fingerprint);
    out.u8(in.kv_storage);
    out.u32(in.page_tokens);
    out.u32(in.ring_rows);
    out.u32(in.window_rows);
    out.u32(in.sliding);
    out.u32(in.global);
    out.u32(in.kv_heads);
    out.u32(in.head_dim);
    out.u32(in.token_domain);
    return std::move(out).finish();
}

// Content-addressed alias of the exact prefix [0, depth) under one compatibility key: any prompt
// rendering that prefix derives the same name.
[[nodiscard]] inline std::string stable_alias(std::span<const std::uint8_t> key,
                                              std::span<const TokenId> tokens, std::uint32_t depth,
                                              const MediaIdentity& media) {
    Writer canonical;
    canonical.string("ninfer/muse_glimmer/stable-prefix-alias");
    canonical.u32(kImageVersion);
    canonical.blob(key);
    canonical.u32(depth);
    canonical.blob(encode_prefix(tokens.first(depth), media));
    return hex_alias("@stable/muse_glimmer/v2/", sha256(std::move(canonical).finish()));
}

// The prompt's boundary aliases: the shared preamble (published by the first request that builds
// it), the recent message boundaries (looked up only) and the prompt end, which is the lane's
// turn checkpoint and is published with the completed continuation.
[[nodiscard]] inline std::vector<PromptBoundaryAlias>
boundary_aliases(std::span<const std::uint8_t> key, const PreparedPrompt& prompt) {
    std::vector<PromptBoundaryAlias> out;
    if (!prompt.reusable) { return out; }
    const std::span<const TokenId> tokens(prompt.token_ids);
    const auto media       = media_identity(prompt);
    const auto size        = static_cast<std::uint32_t>(tokens.size());
    const std::size_t skip = prompt.boundaries.size() > kMessageLookupWindow
                                 ? prompt.boundaries.size() - kMessageLookupWindow
                                 : 0;
    for (std::size_t index = 0; index < prompt.boundaries.size(); ++index) {
        const PromptBoundary& boundary = prompt.boundaries[index];
        if (boundary.depth == 0 || boundary.depth > size) { continue; }
        const bool end = boundary.depth == size;
        if (!boundary.publish && !end && index < skip) { continue; }
        out.push_back(
            PromptBoundaryAlias{.depth            = boundary.depth,
                                .publish          = boundary.publish || end,
                                .rewrite_frontier = end,
                                .alias = stable_alias(key, tokens, boundary.depth, media)});
    }
    return out;
}

// -------------------------------------------------------------------------------- metadata

struct FrontierMetadata {
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    AdapterFingerprint adapter{};
};

[[nodiscard]] inline cache::Bytes encode_frontier(const FrontierMetadata& metadata) {
    Writer out;
    write_header(out, "muse-glimmer-frontier");
    out.u32(metadata.execution_frontier);
    out.u32(metadata.ledger_frontier);
    for (const std::uint8_t byte : metadata.adapter) { out.u8(byte); }
    return std::move(out).finish();
}

[[nodiscard]] inline FrontierMetadata decode_frontier(std::span<const std::uint8_t> bytes) {
    Reader in(bytes);
    read_header(in, "muse-glimmer-frontier");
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
    write_header(out, "muse-glimmer-boundary");
    out.u8(frontier ? 1 : 0);
    out.u32(frontier.value_or(0));
    return std::move(out).finish();
}

[[nodiscard]] inline std::optional<std::uint32_t>
decode_boundary(std::span<const std::uint8_t> bytes) {
    Reader in(bytes);
    read_header(in, "muse-glimmer-boundary");
    const std::uint8_t valid     = in.u8();
    const std::uint32_t frontier = in.u32();
    in.finish();
    if (valid > 1 || (valid == 0 && frontier != 0) || (valid == 1 && frontier == 0)) {
        throw std::invalid_argument("continuation boundary metadata is inconsistent");
    }
    return valid != 0 ? std::optional<std::uint32_t>(frontier) : std::nullopt;
}

// ------------------------------------------------------------------------- decision states

// Image kind `decision_state`: one decision state prefix of d tokens, where d is the whole state
// or a prompt-cache breakpoint inside it: the global KV [0, d) and the target rings at d (no
// assistant context), with no sampled token or turn checkpoint. Its key extends the chat key with
// the delimiter profile, so an image of either kind fails the other kind's first identity
// comparison. The frontier digest and the alias cover the canonical prefix [0, d) (tokens and the
// processor identity of every image run inside it); the metadata names the decision adapter
// whose weights the state encodes.
[[nodiscard]] inline cache::Bytes
decision_state_compatibility_key(std::span<const std::uint8_t> continuation_key) {
    Writer out;
    write_header(out, "muse-glimmer-decision-state-abi");
    out.blob(continuation_key);
    for (const std::string_view name : kDecisionDelimiterNames) { out.string(name); }
    return std::move(out).finish();
}

[[nodiscard]] inline cache::Bytes decision_state_prefix(const PreparedPrompt& state,
                                                        std::uint32_t depth) {
    if (depth == 0 || depth > state.token_ids.size()) {
        throw std::invalid_argument("decision state prefix depth is out of bounds");
    }
    return encode_prefix(std::span<const TokenId>(state.token_ids).first(depth),
                         media_identity(state));
}

[[nodiscard]] inline std::string decision_state_alias(std::span<const std::uint8_t> decision_key,
                                                      const PreparedPrompt& state,
                                                      std::uint32_t depth) {
    Writer canonical;
    canonical.string("ninfer/muse_glimmer/decision-state-alias");
    canonical.u32(kImageVersion);
    canonical.blob(decision_key);
    canonical.u32(depth);
    canonical.blob(decision_state_prefix(state, depth));
    return hex_alias("@decision/muse_glimmer/v1/", sha256(std::move(canonical).finish()));
}

struct DecisionStateMetadata {
    std::uint32_t state_tokens = 0;
    AdapterFingerprint adapter{};
};

[[nodiscard]] inline cache::Bytes encode_decision_state(const DecisionStateMetadata& metadata) {
    Writer out;
    write_header(out, "muse-glimmer-decision-state");
    out.u32(metadata.state_tokens);
    for (const std::uint8_t byte : metadata.adapter) { out.u8(byte); }
    return std::move(out).finish();
}

[[nodiscard]] inline DecisionStateMetadata
decode_decision_state(std::span<const std::uint8_t> bytes) {
    Reader in(bytes);
    read_header(in, "muse-glimmer-decision-state");
    DecisionStateMetadata out{.state_tokens = in.u32()};
    for (std::uint8_t& byte : out.adapter) { byte = in.u8(); }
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
             std::uint32_t valid_tokens) {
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
    const std::size_t planes = pool.plane_count();
    if (in.u64() != planes) {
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

// The exact segment inventory of an image over `planes` global KV planes, with a turn checkpoint
// when `boundary` and the assistant's context segments when `assistant`.
[[nodiscard]] inline std::set<std::string> segment_inventory(std::size_t planes, bool boundary,
                                                             bool assistant) {
    std::set<std::string> names{std::string(kLaneSegment), paged_descriptor_segment()};
    for (std::size_t index = 0; index < planes; ++index) {
        names.emplace(paged_plane_segment(index));
    }
    if (boundary) { names.emplace(kCheckpointSegment); }
    if (assistant) {
        names.emplace(kAssistantLaneSegment);
        if (boundary) { names.emplace(kAssistantCheckpointSegment); }
    }
    return names;
}

[[nodiscard]] inline bool has_inventory(const cache::ContinuationImage& image,
                                        const std::set<std::string>& expected) {
    if (image.segments.size() != expected.size()) { return false; }
    return std::all_of(image.segments.begin(), image.segments.end(),
                       [&](const auto& entry) { return expected.contains(entry.first); });
}

// ------------------------------------------------------------------------ slot snapshots

inline constexpr std::string_view kSnapshotKind = "ninfer/muse_glimmer/session-snapshot";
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
        throw std::invalid_argument("file is not a Muse Glimmer session snapshot");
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

} // namespace ninfer::targets::muse_glimmer::detail::image
