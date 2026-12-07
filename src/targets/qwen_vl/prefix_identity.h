#pragma once

// Compact host identity for the model inputs licensed by resident model state, and the
// content-addressed names of prompt prefixes: the canonical prefix encoding, its filter digest,
// and the stable-prefix aliases a prompt's boundaries publish and look up.

#include "core/state_image_codec.h"
#include "targets/qwen_vl/prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::qwen_vl {

struct ResidentPrefixIdentitySnapshot {
    std::vector<std::uint8_t> token_types;
    std::array<std::vector<std::int32_t>, 3> positions;
    std::vector<VisionItem> vision_items;
};

class ResidentPrefixIdentity {
public:
    void reserve(std::size_t tokens);
    void clear() noexcept;
    void assign(const PromptData& prompt);
    void append_generated(std::size_t count, std::int32_t rope_delta);
    void truncate(std::size_t tokens);

    [[nodiscard]] ResidentPrefixIdentitySnapshot export_prefix(std::size_t tokens) const;
    void restore(ResidentPrefixIdentitySnapshot snapshot);

    [[nodiscard]] std::size_t size() const noexcept { return token_types_.size(); }

    [[nodiscard]] bool matches(const PromptData& prompt, std::size_t count) const;

    // Snapshot access for session persistence: expose the exact identity image and rebuild it
    // from a saved one. restore() validates only shape consistency; content fidelity is the
    // snapshot format's contract.
    [[nodiscard]] const std::vector<std::uint8_t>& token_types() const noexcept {
        return token_types_;
    }

    [[nodiscard]] const std::vector<std::int32_t>& position_axis(std::size_t axis) const {
        return positions_.at(axis);
    }

    [[nodiscard]] const std::vector<VisionItem>& vision_items() const noexcept {
        return vision_items_;
    }

    void restore(std::vector<std::uint8_t> token_types,
                 std::array<std::vector<std::int32_t>, 3> positions,
                 std::vector<VisionItem> vision_items);

private:
    std::vector<std::uint8_t> token_types_;
    std::array<std::vector<std::int32_t>, 3> positions_;
    std::vector<VisionItem> vision_items_;
};

[[nodiscard]] bool prefix_matches(const PromptData& prompt,
                                  const std::vector<TokenId>& resident_tokens,
                                  const ResidentPrefixIdentity& resident_identity,
                                  std::size_t count);

// Leading tokens on which the prompt and a resident/decoded ledger agree. This is the point at
// which the two token streams first differ, which is what distinguishes "the client rewrote its
// tail" from "the client rewrote its system block": the reuse ladder can only ever recover the
// former, so the offset is what decides where checkpoints are worth holding.
[[nodiscard]] std::uint32_t prefix_divergence_tokens(const PromptData& prompt,
                                                     const std::vector<TokenId>& resident_tokens);

// Returns the deepest planner-usable exact match in a complete continuation image.
[[nodiscard]] std::uint32_t
continuation_reuse_depth(const PromptData& prompt, const std::vector<TokenId>& resident_tokens,
                         const ResidentPrefixIdentity& resident_identity, std::uint32_t frontier,
                         std::optional<std::uint32_t> boundary);

// The canonical "qwen-prefix" segment: the ledger with its token types, MRoPE positions and
// Vision items, under the image format version of `codec`.
[[nodiscard]] state_image::Bytes encode_prefix(const state_image::Codec& codec,
                                               const std::vector<TokenId>& ledger,
                                               const ResidentPrefixIdentitySnapshot& identity);

struct PrefixData {
    std::vector<TokenId> ledger;
    ResidentPrefixIdentitySnapshot identity;
};

[[nodiscard]] PrefixData
decode_prefix(const state_image::Codec& codec, std::span<const std::uint8_t> bytes,
              std::size_t maximum_tokens = std::numeric_limits<std::size_t>::max());

// SHA-256 of the canonical prefix [0, depth).
[[nodiscard]] state_image::Bytes prefix_filter_digest(const state_image::Codec& codec,
                                                      const std::vector<TokenId>& ledger,
                                                      ResidentPrefixIdentitySnapshot identity,
                                                      std::uint32_t depth);
[[nodiscard]] state_image::Bytes prefix_filter_digest(const state_image::Codec& codec,
                                                      const PromptData& prompt,
                                                      std::uint32_t depth);

// Content-addressed alias of the exact prompt prefix through `depth`: the tokens, their
// types and MRoPE positions, under one compatibility key. Any prompt sharing that prefix
// derives the same name, which is what lets a boundary published by one conversation serve
// another. The canonical form is versioned; bumping it retires every alias derived before.
[[nodiscard]] std::optional<std::string>
boundary_alias(const state_image::Codec& codec, std::span<const std::uint8_t> compatibility_key,
               const PromptData& prompt, std::uint32_t depth);

// Turn openers older than this many are not looked up: each lookup hashes the prefix through
// its depth and costs a cache probe, and a conversation's reusable state is at its recent
// openers. System/tools and explicit boundaries are always looked up.
inline constexpr std::size_t kTurnOpenerLookupWindow = 8;

[[nodiscard]] std::vector<PromptBoundaryAlias>
boundary_aliases(const state_image::Codec& codec, std::span<const std::uint8_t> compatibility_key,
                 const PromptData& prompt);

// The nearest frontier past the cursor among the lane's capture points, so every prefill chunk
// ends exactly on a frontier the lane must snapshot. `boundaries` is ascending.
[[nodiscard]] std::optional<std::uint32_t>
next_prefill_checkpoint(std::uint32_t cursor, std::span<const std::uint32_t> boundaries,
                        std::optional<std::uint32_t> turn,
                        std::optional<std::uint32_t> user_turn) noexcept;

} // namespace ninfer::targets::qwen_vl
