#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/state_image_codec.h"
#include "runtime/cache/continuation_cache.h"
#include "targets/qwen_vl/decision_state.h"
#include "targets/qwen_vl/prefix_identity.h"
#include <ninfer/targets/qwen3_8/runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8::detail::continuation {

// Version 6: paged plane descriptors carry the plane's record granularity.
inline constexpr std::uint32_t kTargetImageVersion = 6;

// The arithmetic that produced a continuation image's KV and GDN state, separate from its format.
// It is folded into the runtime compatibility key, and through it into the decision-state key and
// both alias kinds, so state from a build whose prefill numerics differ misses instead of
// restoring. Bump it whenever a change moves the prefill output of an Op that writes cached state.
// Revision 2: every A8 activation catalog is one INT8 route over every width.
inline constexpr std::uint32_t kPrefillNumericsRevision = 2;

// This family's segment codecs: the core codec owns the byte layout, the version is this family's.
inline constexpr state_image::Codec kCodec{kTargetImageVersion};

inline constexpr std::string_view kBoundaryKind = "qwen-boundary";

// Image kind `decision_state`: one System One decision state prefix [0, d) of the state row
// [<|fim_prefix|>, state...], where d is the whole state Ls or a prompt-cache breakpoint inside it:
// the main-text KV [0, d) and the GDN state at d. It carries no MTP or
// DFlash state, tail hidden state, sampled token or turn checkpoint, so it is a different state ABI
// from a chat continuation over the same engine identity: its key extends the chat key and an image
// of either kind fails the other kind's first identity comparison. kDecisionStateNumericsRevision
// names the activation profile its state chunks ran, so a state computed under another profile
// misses instead of restoring.
inline constexpr std::uint32_t kDecisionStateNumericsRevision = 2;

inline cache::Bytes
decision_state_compatibility_key(std::span<const std::uint8_t> continuation_key) {
    state_image::Writer out;
    kCodec.write_header(out, "qwen-decision-state-abi");
    out.u32(kDecisionStateNumericsRevision);
    out.blob(continuation_key);
    return std::move(out).finish();
}

// Decision-state identity (targets/qwen_vl/decision_state.h) under this family's codec, alias
// domain and metadata kind.
inline constexpr std::string_view kDecisionStateAliasDomain = "ninfer/qwen3.8/decision-state-alias";
inline constexpr std::string_view kDecisionStateKind        = "qwen-decision-state";

using DecisionStateMetadata = qwen_vl::DecisionStateMetadata;
using qwen_vl::decision_state_digest;
using qwen_vl::decision_state_rope_delta;

inline cache::Bytes decision_state_prefix(const std::vector<TokenId>& ledger,
                                          qwen_vl::ResidentPrefixIdentity identity,
                                          std::uint32_t depth) {
    return qwen_vl::decision_state_prefix(kCodec, ledger, std::move(identity), depth);
}

inline cache::Bytes decision_state_prefix(const PreparedPromptData& state, std::uint32_t depth) {
    return qwen_vl::decision_state_prefix(kCodec, state, depth);
}

inline cache::Bytes decision_state_prefix(const PreparedPromptData& state) {
    return decision_state_prefix(state, static_cast<std::uint32_t>(state.token_ids.size()));
}

inline std::string decision_state_alias(std::span<const std::uint8_t> decision_key,
                                        const PreparedPromptData& state, std::uint32_t depth) {
    return qwen_vl::decision_state_alias(kCodec, kDecisionStateAliasDomain, decision_key, state,
                                         depth);
}

inline cache::Bytes encode_decision_state(const DecisionStateMetadata& metadata) {
    return qwen_vl::encode_decision_state(kCodec, kDecisionStateKind, metadata);
}

inline DecisionStateMetadata decode_decision_state(std::span<const std::uint8_t> bytes) {
    return qwen_vl::decode_decision_state(kCodec, kDecisionStateKind, bytes);
}

struct FrontierMetadata {
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier = 0;
    std::int32_t rope_delta = 0;
    std::uint32_t text_kv_valid = 0;
    std::uint32_t backend_kv_valid = 0;
    std::vector<TokenId> mtp_drafts;
};

inline bool valid_ledger_frontier(std::uint32_t execution_frontier,
                                  std::uint32_t ledger_frontier) noexcept {
    return execution_frontier != 0 &&
           (ledger_frontier == execution_frontier ||
            (execution_frontier != std::numeric_limits<std::uint32_t>::max() &&
             ledger_frontier == execution_frontier + 1U));
}

inline cache::Bytes encode_frontier(const FrontierMetadata& metadata) {
    state_image::Writer out;
    kCodec.write_header(out, "qwen-frontier");
    out.u32(metadata.execution_frontier);
    out.u32(metadata.ledger_frontier);
    out.i32(metadata.rope_delta);
    out.u32(metadata.text_kv_valid);
    out.u32(metadata.backend_kv_valid);
    state_image::write_i32_vector(out, metadata.mtp_drafts);
    return std::move(out).finish();
}

inline FrontierMetadata decode_frontier(std::span<const std::uint8_t> bytes) {
    state_image::Reader in(bytes);
    kCodec.read_header(in, "qwen-frontier");
    FrontierMetadata out;
    out.execution_frontier = in.u32();
    out.ledger_frontier    = in.u32();
    out.rope_delta         = in.i32();
    out.text_kv_valid      = in.u32();
    out.backend_kv_valid   = in.u32();
    out.mtp_drafts = state_image::read_i32_vector<TokenId>(in, qwen3_8::kMtpDecodeMaximumDrafts);
    in.finish();
    return out;
}


} // namespace ninfer::targets::qwen3_8::detail::continuation

namespace ninfer::targets::qwen3_8 {

// The host-side product of decoding a continuation image, owned and pointer-free.
//
// Decoding materialises the whole image on the host and is the largest CPU term in a restore. It
// reads only startup-fixed pool geometry, touches no lane state, no device memory and no CUDA API,
// so it is separated from the import step and may be produced on a preparation thread while the
// GPU executor runs. Everything that follows decoding - the KV reservation, the device transfers
// and the sequence-state writes - remains the executor's exclusive work.
struct DecodedContinuation {
    PagedKVLogicalImage text_kv;
    LinearAttentionStateImage current_gdn;
    cache::Bytes tail_hidden;
    std::optional<LinearAttentionStateImage> checkpoint_gdn;
    std::optional<cache::Bytes> checkpoint_hidden;
    std::optional<PagedKVLogicalImage> backend_kv;
    std::optional<CyclicKVCacheImage> dflash_local;
    std::optional<CyclicKVCacheImage> dflash_checkpoint_local;

    // Resident host cost, used by the engine to bound how much decoding it runs ahead.
    [[nodiscard]] std::uint64_t host_bytes() const noexcept {
        std::uint64_t total = tail_hidden.size();
        const auto paged = [](const PagedKVLogicalImage& image) {
            std::uint64_t bytes = 0;
            for (const auto& payload : image.payloads) { bytes += payload.size(); }
            return bytes;
        };
        const auto linear = [](const LinearAttentionStateImage& image) {
            std::uint64_t bytes = 0;
            for (const auto& layer : image.conv) { bytes += layer.size(); }
            for (const auto& layer : image.recurrent) { bytes += layer.size(); }
            return bytes;
        };
        const auto cyclic = [](const CyclicKVCacheImage& image) {
            std::uint64_t bytes = 0;
            for (const auto& layer : image.k) { bytes += layer.size(); }
            for (const auto& layer : image.v) { bytes += layer.size(); }
            return bytes;
        };
        total += paged(text_kv) + linear(current_gdn);
        if (checkpoint_gdn) { total += linear(*checkpoint_gdn); }
        if (checkpoint_hidden) { total += checkpoint_hidden->size(); }
        if (backend_kv) { total += paged(*backend_kv); }
        if (dflash_local) { total += cyclic(*dflash_local); }
        if (dflash_checkpoint_local) { total += cyclic(*dflash_checkpoint_local); }
        return total;
    }
};

} // namespace ninfer::targets::qwen3_8
