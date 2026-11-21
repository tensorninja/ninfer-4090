#pragma once

#include <ninfer/targets/inkling2/schedule.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::inkling2 {

// Byte geometry of the fixed state one lane owns, independent of its context length. Global
// visits keep their KV in the shared paged pool and are accounted per page, not here.
//
// Sliding ring: absolute position p lives at row p % ring_rows, padded to a multiple of 128 rows.
// A round writes at most `verify_columns` columns, so the ring holds the window plus that many
// rows and a rejected draft never overwrites a row a later query reads.
//
// Conv state: BF16 [C,kernel-1] per stream per visit, for the four streams attn (hidden),
// k and v (kv_heads * head_dim) and mlp (hidden). A lane holds one committed slot plus one slot
// per verify column; committing a round selects a slot, it never copies state.
template <class Text>
struct LaneStateGeometry {
    static constexpr std::uint32_t ring_rows =
        static_cast<std::uint32_t>(Text::sliding_window + Text::verify_columns);
    static constexpr std::uint32_t ring_padded_rows = (ring_rows + 127U) / 128U * 128U;
    static constexpr std::size_t kv_row_bytes =
        static_cast<std::size_t>(Text::kv_heads) * Text::head_dim * 2U;
    static constexpr std::size_t ring_visit_bytes = 2U * ring_padded_rows * kv_row_bytes;
    static constexpr std::size_t ring_bytes       = ring_visit_bytes * kSlidingVisits<Text>;

    static constexpr int conv_state_width = Text::conv_kernel - 1;
    static constexpr int conv_channels    = 2 * Text::hidden + 2 * Text::kv_heads * Text::head_dim;
    static constexpr std::size_t conv_slot_bytes =
        static_cast<std::size_t>(conv_channels) * conv_state_width * 2U * kVisits<Text>;
    static constexpr std::uint32_t conv_slots = 1U + Text::verify_columns;
    static constexpr std::size_t conv_bytes   = conv_slot_bytes * conv_slots;

    static constexpr std::size_t bytes = ring_bytes + conv_bytes;
};

} // namespace ninfer::targets::inkling2
