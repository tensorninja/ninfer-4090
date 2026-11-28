#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace ninfer::runtime::branch_pack {

// Branches that continue one resident state independently, packed into prefill units. Short
// branches are packed first-fit in request order into passes of at most `pass_columns` columns and
// `max_branches_per_pass` branches; each pass is one weight stream in which every branch continues
// the state on its own and attends only its own columns, so a pass writes no state. A branch longer
// than a pass runs alone as a long branch, chunk by chunk, over a scratch copy of the state's
// recurrent slots, with its KV above the state.
struct Pass {
    // Branch indices in pass column order, and the columns they occupy together.
    std::vector<std::uint32_t> branches;
    std::uint32_t columns = 0;
};

struct Packing {
    std::vector<Pass> passes;
    // Branch indices in request order.
    std::vector<std::uint32_t> long_branches;
    std::uint32_t pass_columns = 0;
    // KV tokens a lane holds above the state for its longest long branch (zero without one);
    // never interpreted afterwards.
    std::uint32_t scratch_extent = 0;
    // Passes plus long-branch chunks: every unit after the state.
    std::uint64_t branch_units = 0;
};

inline constexpr std::uint32_t kUnboundedBranches = std::numeric_limits<std::uint32_t>::max();

// Packs branches of the given lengths (each at least one column) in request order.
[[nodiscard]] Packing pack(std::span<const std::uint32_t> lengths, std::uint32_t pass_columns,
                           std::uint32_t max_branches_per_pass = kUnboundedBranches);

// One packed branch inside a pass: the pass columns [column, column + length), which continue the
// resident state on their own at positions state, state + 1, ...
struct Segment {
    std::int32_t column = 0;
    std::int32_t length = 0;
};

} // namespace ninfer::runtime::branch_pack
