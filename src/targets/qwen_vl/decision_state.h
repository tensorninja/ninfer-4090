#pragma once

// System One decision-state identity over a Qwen-VL state row, shared by the Qwen families. A
// decision state prefix [0, d) is named by its exact canonical prefix (tokens, token types, MRoPE
// positions and Vision items) and its MRoPE delta, under the family's decision-state key. Each
// family binds its own image codec, alias domain and metadata kind; the state segments it stores
// are its own.

#include "core/state_image_codec.h"
#include "targets/qwen_vl/prefix_identity.h"
#include "targets/qwen_vl/prompt.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen_vl {

// The canonical exact prefix [0, depth) of a decision state row, under `codec`. A prefix inside
// the state keeps only the Vision items it contains; a cache boundary never divides one.
[[nodiscard]] state_image::Bytes decision_state_prefix(const state_image::Codec& codec,
                                                       const std::vector<TokenId>& ledger,
                                                       ResidentPrefixIdentity identity,
                                                       std::uint32_t depth);
[[nodiscard]] state_image::Bytes decision_state_prefix(const state_image::Codec& codec,
                                                       const PromptData& state,
                                                       std::uint32_t depth);

// The MRoPE delta of the state prefix [0, depth): the next position after the prefix, minus
// `depth`. It depends on the prefix alone, so one prefix has one alias whether it is a whole state
// or lies inside a longer one, and at the whole state it is the state's own delta, where branches
// continue.
[[nodiscard]] std::int32_t decision_state_rope_delta(const PromptData& state, std::uint32_t depth);

// SHA-256 of a canonical prefix with its MRoPE delta: a decision-state image's frontier digest.
[[nodiscard]] state_image::Bytes decision_state_digest(std::span<const std::uint8_t> prefix,
                                                       std::int32_t rope_delta);

// Content-addressed alias of the decision state prefix [0, depth) under `decision_key`, in the
// family's alias `domain`.
[[nodiscard]] std::string decision_state_alias(const state_image::Codec& codec,
                                               std::string_view domain,
                                               std::span<const std::uint8_t> decision_key,
                                               const PromptData& state, std::uint32_t depth);

// The frontier metadata of a decision-state image: the state extent, its MRoPE delta and the
// content fingerprint of the decision adapter whose weights the state encodes. `kind` is the
// family's metadata header.
struct DecisionStateMetadata {
    std::uint32_t state_tokens = 0;
    std::int32_t rope_delta    = 0;
    std::array<std::uint8_t, 32> adapter{};
};

[[nodiscard]] state_image::Bytes encode_decision_state(const state_image::Codec& codec,
                                                       std::string_view kind,
                                                       const DecisionStateMetadata& metadata);
[[nodiscard]] DecisionStateMetadata decode_decision_state(const state_image::Codec& codec,
                                                          std::string_view kind,
                                                          std::span<const std::uint8_t> bytes);

} // namespace ninfer::targets::qwen_vl
