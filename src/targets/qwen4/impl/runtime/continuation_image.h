#pragma once

// The Qwen4 continuation image: the complete Text state of one lane at an execution frontier F,
// in segments the cache moves as opaque bytes.
//
//   main.text_kv.kv / .pNNN  the paged QSA KV [0, F) in the configured codec: every QSA layer's
//                            K and V planes (and codec scales), then its BF16 index-key plane of
//                            one record per 4 positions. A partial final record is zeroed; the
//                            lane's QSA tail rebuilds it.
//   main.lane                the fixed lane state at F (lane_state layout below)
//   checkpoint.lane          the same at the turn checkpoint C <= F, when the lane holds one
//
// Lane state, in order: per GDN layer the BF16 convolution window [conv_dim * 3], then per GDN
// layer the FP32 recurrent state [128 * 128, v_heads], then per QSA layer the index tail
// [kQsaTailWords] BF16 (the raw keys of positions [4 floor(F/4), F) and their group start),
// then the PLE n-gram history (2 I32 ids) and the PLE mix history BF16 [residual, 9]. With MTP
// then the draft layer's index tail [kQsaTailWords] BF16 and the tail hidden BF16 [residual], the
// main model's pre-mixer residual at position M - 1, where M (the draft layer's frontier, F or
// F - 1, in the frontier metadata) is the first position the draft layer has not run; the turn
// checkpoint's is C - 1. The draft layer's QSA KV is the paged pool's last layer. No other HC
// state persists across tokens. Positions are text positions; the image's MRoPE delta is kept in
// its frontier metadata for Vision prompts.
//
// The prefix identity is the Qwen-VL canonical prefix (ids, token types, MRoPE positions and
// Vision items) of the ledger: the executed tokens, plus the sampled, unexecuted last token of a
// completed turn.

#include "core/paged_kv_cache.h"
#include "core/state_image_codec.h"
#include "runtime/cache/continuation_cache.h"
#include "targets/qwen_vl/prefix_identity.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::targets::qwen4::detail::image {

// The image format. Version 2 added the draft layer's frontier to the frontier metadata and, for
// an MTP Engine, its KV layer and lane state. Version 3 admits Vision items in the prefix identity
// (their content digests, grids and MRoPE positions) with the state their merged embeddings
// produced. Version 4 records the producing LoRA adapter's content fingerprint (all zero for the
// base weights) in the frontier metadata: KV, GDN, PLE and index state encode that adapter's
// weights, so an image restores only into a request of the same adapter. Older images never
// restore.
inline constexpr std::uint32_t kImageVersion = 4;

// The arithmetic that produced cached KV, GDN and PLE state. Bump it whenever a change moves the
// prefill output of an Op that writes cached state, so older images miss instead of restoring.
inline constexpr std::uint32_t kPrefillNumericsRevision = 1;

inline constexpr state_image::Codec kCodec{kImageVersion};

inline constexpr std::string_view kTextKvSegment     = "main.text_kv";
inline constexpr std::string_view kLaneSegment       = "main.lane";
inline constexpr std::string_view kCheckpointSegment = "checkpoint.lane";
inline constexpr std::string_view kBoundaryKind      = "qwen4-boundary";

// Everything a continuation's bytes depend on besides its tokens.
struct KeyInputs {
    std::string_view model_id;
    std::string_view weights_id;
    std::span<const std::uint8_t> artifact_fingerprint;
    std::uint8_t kv_storage    = 0;
    const PagedKVPool* pool    = nullptr;
    std::uint32_t qsa_layers   = 0;
    std::uint32_t gdn_layers   = 0;
    std::uint64_t lane_bytes   = 0;
    std::uint32_t token_domain = 0;
};

[[nodiscard]] inline cache::Bytes compatibility_key(const KeyInputs& in) {
    if (in.model_id.empty() || in.weights_id.empty() || in.pool == nullptr) {
        throw std::invalid_argument("Qwen4 continuation compatibility requires its identity");
    }
    state_image::Writer out;
    kCodec.write_header(out, "qwen4-continuation-abi");
    out.u32(kPrefillNumericsRevision);
    out.string(in.model_id);
    out.string(in.weights_id);
    out.blob(in.artifact_fingerprint);
    out.u8(in.kv_storage);
    out.u32(static_cast<std::uint32_t>(kPagedKVPageSize));
    out.u8(static_cast<std::uint8_t>(in.pool->plane_order()));
    out.u64(in.pool->plane_count());
    for (std::size_t plane = 0; plane < in.pool->plane_count(); ++plane) {
        state_image::write_plane_spec(out, in.pool->plane_spec(plane));
    }
    out.u32(in.qsa_layers);
    out.u32(in.gdn_layers);
    out.u64(in.lane_bytes);
    out.u32(in.token_domain);
    return std::move(out).finish();
}

// A LoRA adapter's 32-byte artifact content fingerprint; all zero names the base weights.
using AdapterFingerprint = std::array<std::uint8_t, 32>;

// Image kind `decision_state`: one System One decision state prefix [0, d) of the state row
// [<|fim_prefix|>, state...], where d is the whole state or a prompt-cache breakpoint inside it.
// Segments: main.text_kv (the paged KV [0, d); with MTP the draft layer's rows are never written
// by a decision and never read) and decision.lane (the lane state at d in the main.lane layout,
// whose draft-layer tail and tail hidden are likewise unused). It carries no ledger, sampled
// token, draft frontier or turn checkpoint, so it is a different state ABI from a chat
// continuation of the same Engine: its key extends the chat key, so an image of either kind fails
// the other kind's first identity comparison. Decision state chunks run the prefill arithmetic,
// so kPrefillNumericsRevision covers them through the chat key.
inline constexpr std::string_view kDecisionLaneSegment      = "decision.lane";
inline constexpr std::string_view kDecisionStateAliasDomain = "ninfer/qwen4/decision-state-alias";
inline constexpr std::string_view kDecisionStateKind        = "qwen4-decision-state";

[[nodiscard]] inline cache::Bytes
decision_state_compatibility_key(std::span<const std::uint8_t> continuation_key) {
    state_image::Writer out;
    kCodec.write_header(out, "qwen4-decision-state-abi");
    out.blob(continuation_key);
    return std::move(out).finish();
}

// The exact segment inventory of a decision-state image whose paged KV has `planes` planes.
[[nodiscard]] inline std::set<std::string> decision_state_inventory(std::size_t planes) {
    std::set<std::string> names{std::string(kDecisionLaneSegment)};
    state_image::paged_segment_names(kTextKvSegment, planes, names);
    return names;
}

struct FrontierMetadata {
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::int32_t rope_delta          = 0;
    std::uint32_t mtp_frontier       = 0; // the draft layer's frontier; 0 without MTP
    AdapterFingerprint adapter{};       // the adapter whose weights produced the state
};

[[nodiscard]] inline cache::Bytes encode_frontier(const FrontierMetadata& metadata) {
    state_image::Writer out;
    kCodec.write_header(out, "qwen4-frontier");
    out.u32(metadata.execution_frontier);
    out.u32(metadata.ledger_frontier);
    out.i32(metadata.rope_delta);
    out.u32(metadata.mtp_frontier);
    out.raw(metadata.adapter);
    return std::move(out).finish();
}

[[nodiscard]] inline FrontierMetadata decode_frontier(std::span<const std::uint8_t> bytes) {
    state_image::Reader in(bytes);
    kCodec.read_header(in, "qwen4-frontier");
    FrontierMetadata out;
    out.execution_frontier = in.u32();
    out.ledger_frontier    = in.u32();
    out.rope_delta         = in.i32();
    out.mtp_frontier       = in.u32();
    for (std::uint8_t& byte : out.adapter) { byte = in.u8(); }
    in.finish();
    if (out.ledger_frontier != out.execution_frontier &&
        out.ledger_frontier != out.execution_frontier + 1U) {
        throw std::invalid_argument("Qwen4 continuation frontiers are inconsistent");
    }
    return out;
}

[[nodiscard]] inline cache::Bytes encode_boundary(std::optional<std::uint32_t> boundary) {
    return kCodec.encode_boundary(kBoundaryKind, state_image::BoundaryMetadata{
                                                     .valid    = boundary.has_value(),
                                                     .frontier = boundary.value_or(0)});
}

[[nodiscard]] inline std::optional<std::uint32_t>
decode_boundary(std::span<const std::uint8_t> bytes) {
    const state_image::BoundaryMetadata metadata = kCodec.decode_boundary(kBoundaryKind, bytes);
    return metadata.valid ? std::optional(metadata.frontier) : std::nullopt;
}

// The exact segment inventory of an image whose paged KV has `planes` planes.
[[nodiscard]] inline std::set<std::string> segment_inventory(std::size_t planes, bool boundary) {
    std::set<std::string> names{std::string(kLaneSegment)};
    state_image::paged_segment_names(kTextKvSegment, planes, names);
    if (boundary) { names.emplace(kCheckpointSegment); }
    return names;
}

[[nodiscard]] inline bool has_inventory(const cache::ContinuationImage& image,
                                        const std::set<std::string>& expected) {
    if (image.segments.size() != expected.size()) { return false; }
    for (const auto& entry : image.segments) {
        if (!expected.contains(entry.first)) { return false; }
    }
    return true;
}

// FNV-1a 64 over the ledger's token bytes as 16 hex characters: the session digest slot
// endpoints show and compare.
[[nodiscard]] inline std::string ledger_digest(std::span<const TokenId> ledger) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto* bytes  = reinterpret_cast<const unsigned char*>(ledger.data());
    for (std::size_t index = 0; index < ledger.size_bytes(); ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ULL;
    }
    constexpr char hex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int nibble = 15; nibble >= 0; --nibble) {
        out[static_cast<std::size_t>(nibble)] = hex[hash & 0x0f];
        hash >>= 4;
    }
    return out;
}

// ------------------------------------------------------------------------ slot snapshots

inline constexpr std::string_view kSnapshotKind = "ninfer/qwen4/session-snapshot";
inline constexpr std::size_t kMaximumBinding    = 4096;

[[nodiscard]] inline cache::Bytes encode_snapshot(std::string_view binding,
                                                  const cache::ContinuationImage& image) {
    state_image::Writer out;
    kCodec.write_header(out, kSnapshotKind);
    out.string(binding);
    out.blob(cache::encode_continuation_image(image));
    return std::move(out).finish();
}

[[nodiscard]] inline cache::ContinuationImage decode_snapshot(std::span<const std::uint8_t> bytes,
                                                              std::string_view binding) {
    state_image::Reader in(bytes);
    try {
        kCodec.read_header(in, kSnapshotKind);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("file is not a Qwen4 session snapshot");
    }
    const cache::Bytes saved = in.blob(kMaximumBinding);
    if (!std::equal(saved.begin(), saved.end(), binding.begin(), binding.end(),
                    [](std::uint8_t a, char b) { return a == static_cast<unsigned char>(b); })) {
        throw std::invalid_argument("session snapshot was saved for a different model");
    }
    const cache::Bytes payload = in.blob(std::numeric_limits<std::size_t>::max());
    in.finish();
    return cache::decode_continuation_image(payload);
}

} // namespace ninfer::targets::qwen4::detail::image
