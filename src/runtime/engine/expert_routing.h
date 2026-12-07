#pragma once

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Folds a Program's raw device counters into the cumulative totals ExpertRouting reports. The
// device counts are uint32 and wrap; the difference between two reads does not, as long as no
// counter advances by 2^32 between them, which the executor's read cadence guarantees.
class ExpertRoutingTally {
public:
    // `layout` carries the rows, experts and top_k; its counts are replaced by zeros.
    explicit ExpertRoutingTally(ExpertRouting layout) : totals_(std::move(layout)) {
        const std::size_t cells = totals_.rows.size() * totals_.experts;
        totals_.prefill.assign(cells, 0);
        totals_.decode.assign(cells, 0);
        seen_.assign(2 * cells, 0);
    }

    // `raw` is the device layout [phase][row][expert], prefill first.
    void fold(std::span<const std::uint32_t> raw) {
        if (raw.size() != seen_.size()) {
            throw std::logic_error("expert routing counters changed shape");
        }
        const std::size_t cells = totals_.prefill.size();
        for (std::size_t index = 0; index < raw.size(); ++index) {
            const std::uint32_t delta = raw[index] - seen_[index];
            seen_[index]              = raw[index];
            (index < cells ? totals_.prefill[index] : totals_.decode[index - cells]) += delta;
        }
    }

    [[nodiscard]] const ExpertRouting& totals() const noexcept { return totals_; }

private:
    ExpertRouting totals_;
    std::vector<std::uint32_t> seen_;
};

} // namespace ninfer::runtime
