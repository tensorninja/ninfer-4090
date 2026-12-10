#include "targets/qwen_vl/decision_state.h"

#include "artifact/sha256.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::qwen_vl {

state_image::Bytes decision_state_prefix(const state_image::Codec& codec,
                                         const std::vector<TokenId>& ledger,
                                         ResidentPrefixIdentity identity, std::uint32_t depth) {
    if (depth == 0 || depth > ledger.size() || depth > identity.size()) {
        throw std::invalid_argument("decision state prefix depth is out of bounds");
    }
    identity.truncate(depth);
    const std::vector<TokenId> tokens(ledger.begin(),
                                      ledger.begin() + static_cast<std::ptrdiff_t>(depth));
    return encode_prefix(codec, tokens, identity.export_prefix(depth));
}

state_image::Bytes decision_state_prefix(const state_image::Codec& codec, const PromptData& state,
                                         std::uint32_t depth) {
    ResidentPrefixIdentity identity;
    identity.assign(state);
    return decision_state_prefix(codec, state.token_ids, std::move(identity), depth);
}

std::int32_t decision_state_rope_delta(const PromptData& state, std::uint32_t depth) {
    std::int32_t maximum = -1;
    for (int axis = 0; axis < 3; ++axis) {
        for (const std::int32_t position : state.position_axis(axis).first(depth)) {
            maximum = std::max(maximum, position);
        }
    }
    return maximum + 1 - static_cast<std::int32_t>(depth);
}

state_image::Bytes decision_state_digest(std::span<const std::uint8_t> prefix,
                                         std::int32_t rope_delta) {
    state_image::Writer canonical;
    canonical.blob(prefix);
    canonical.i32(rope_delta);
    const auto bytes = std::move(canonical).finish();
    artifact::Sha256 hash;
    hash.update(std::as_bytes(std::span(bytes)));
    const artifact::Sha256Digest digest = hash.finish();
    return state_image::Bytes(digest.begin(), digest.end());
}

std::string decision_state_alias(const state_image::Codec& codec, std::string_view domain,
                                 std::span<const std::uint8_t> decision_key,
                                 const PromptData& state, std::uint32_t depth) {
    if (state.token_ids.empty() ||
        state.token_ids.size() > std::numeric_limits<std::uint32_t>::max() || depth == 0 ||
        depth > state.token_ids.size()) {
        throw std::invalid_argument("decision state alias needs a state row prefix");
    }
    state_image::Writer canonical;
    canonical.string(domain);
    canonical.u32(2);
    canonical.blob(decision_key);
    canonical.u32(depth);
    canonical.i32(decision_state_rope_delta(state, depth));
    canonical.blob(decision_state_prefix(codec, state, depth));
    const state_image::Bytes bytes = std::move(canonical).finish();
    artifact::Sha256 hash;
    hash.update(std::as_bytes(std::span(bytes)));
    const artifact::Sha256Digest digest = hash.finish();
    constexpr char hex[]                = "0123456789abcdef";
    std::string alias("@decision/v2/");
    alias.reserve(alias.size() + 64);
    for (const std::uint8_t byte : digest) {
        alias.push_back(hex[byte >> 4]);
        alias.push_back(hex[byte & 0x0f]);
    }
    return alias;
}

state_image::Bytes encode_decision_state(const state_image::Codec& codec, std::string_view kind,
                                         const DecisionStateMetadata& metadata) {
    state_image::Writer out;
    codec.write_header(out, kind);
    out.u32(metadata.state_tokens);
    out.i32(metadata.rope_delta);
    out.raw(metadata.adapter);
    return std::move(out).finish();
}

DecisionStateMetadata decode_decision_state(const state_image::Codec& codec, std::string_view kind,
                                            std::span<const std::uint8_t> bytes) {
    state_image::Reader in(bytes);
    codec.read_header(in, kind);
    DecisionStateMetadata out;
    out.state_tokens = in.u32();
    out.rope_delta   = in.i32();
    for (std::uint8_t& byte : out.adapter) { byte = in.u8(); }
    in.finish();
    return out;
}

} // namespace ninfer::targets::qwen_vl
