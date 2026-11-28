#include "runtime/branch_pack/branch_pack.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace ninfer::runtime::branch_pack {

Packing pack(std::span<const std::uint32_t> lengths, std::uint32_t pass_columns,
             std::uint32_t max_branches_per_pass) {
    if (pass_columns == 0 || max_branches_per_pass == 0) {
        throw std::invalid_argument(
            "branch packing needs a pass of at least one column and branch");
    }
    Packing packing;
    packing.pass_columns = pass_columns;
    for (std::uint32_t index = 0; index < lengths.size(); ++index) {
        const std::uint32_t length = lengths[index];
        if (length == 0) {
            throw std::invalid_argument("a packed branch needs at least one column");
        }
        if (length > pass_columns) {
            packing.long_branches.push_back(index);
            packing.branch_units +=
                1ULL + (static_cast<std::uint64_t>(length) - 1ULL) / pass_columns;
            packing.scratch_extent = std::max(packing.scratch_extent, length);
            continue;
        }
        auto pass = std::ranges::find_if(packing.passes, [&](const Pass& candidate) {
            return candidate.columns + length <= pass_columns &&
                   candidate.branches.size() < max_branches_per_pass;
        });
        if (pass == packing.passes.end()) {
            packing.passes.emplace_back();
            pass = std::prev(packing.passes.end());
            ++packing.branch_units;
        }
        pass->branches.push_back(index);
        pass->columns += length;
    }
    return packing;
}

} // namespace ninfer::runtime::branch_pack
