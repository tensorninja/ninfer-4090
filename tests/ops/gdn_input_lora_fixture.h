#pragma once

// Banked BF16 LoRA factors for the two registered GDN input-projection sites at their real shapes
// (q/k/value channels [10240] and z [6144] over the [5120] input), shared by the snapshot and
// record tests. The FP64 delta decodes the represented factors directly and shares nothing with
// the kernel.

#include "ninfer/ops/gdn_input_proj.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ninfer::test {

class GdnInputLoraFixture {
public:
    static constexpr std::int32_t kHidden = 5120;
    static constexpr std::array<std::int32_t, 2> kRows{10240, 6144};

    // `adapters` banked adapters stored at `stored_rank`, of which the call evaluates the leading
    // `rank`; the stored remainder is zero, as the bank stages a lower-rank adapter. `selectors`
    // routes the B*W aggregate columns as lora_delta_add does. An inactive site carries no
    // factors and contributes no correction.
    GdnInputLoraFixture(std::int32_t adapters, std::int32_t rank, std::int32_t stored_rank,
                        std::vector<std::int32_t> selectors, std::uint32_t seed,
                        std::array<bool, 2> active = {true, true})
        : rank_(rank), stored_rank_(stored_rank), selectors_(std::move(selectors)),
          active_(active) {
        lora_.group.rank          = rank;
        lora_.group.stored_rank   = stored_rank;
        lora_.group.adapter_count = adapters;
        lora_.group.site_count    = 2;
        for (std::size_t site = 0; site < 2; ++site) {
            if (!active_[site]) { continue; }
            const std::int32_t rows = kRows[site];
            a_[site].assign(static_cast<std::size_t>(adapters) * stored_rank * kHidden, 0.0F);
            b_[site].assign(static_cast<std::size_t>(adapters) * rows * stored_rank, 0.0F);
            std::vector<float> a(static_cast<std::size_t>(kHidden)),
                b(static_cast<std::size_t>(rows));
            // Large enough that the correction rivals the base projection, so a dropped or
            // misrouted correction fails every output rather than hiding inside the tolerance.
            for (std::int32_t adapter = 0; adapter < adapters; ++adapter) {
                for (std::int32_t r = 0; r < rank; ++r) {
                    fill_uniform(a, seed++, -0.1F, 0.1F);
                    round_to_bf16(a);
                    std::copy(a.begin(), a.end(), a_[site].begin() + a_index(adapter, r, 0));
                    fill_uniform(b, seed++, -1.0F, 1.0F);
                    round_to_bf16(b);
                    for (std::int32_t row = 0; row < rows; ++row) {
                        b_[site][b_index(site, adapter, row, r)] = b[static_cast<std::size_t>(row)];
                    }
                }
            }
            device_a_[site]         = to_device_bf16(a_[site]);
            device_b_[site]         = to_device_bf16(b_[site]);
            lora_.group.sites[site] = ops::LoraSite{
                .a                = device_a_[site].p,
                .b                = device_b_[site].p,
                .n                = rows,
                .k                = kHidden,
                .a_adapter_stride = static_cast<std::size_t>(stored_rank) * kHidden * 2U,
                .b_adapter_stride = static_cast<std::size_t>(rows) * stored_rank * 2U,
            };
        }
        device_index_ = to_device(selectors_);
        lora_.adapter_index =
            Tensor(device_index_.p, DType::I32, {static_cast<std::int32_t>(selectors_.size())});
    }

    [[nodiscard]] const ops::GdnInputLora& lora() const noexcept { return lora_; }

    // The FP64 correction of output `row` of `site` for aggregate column `column` of `columns`.
    [[nodiscard]] double delta(std::size_t site, std::int32_t row, std::int32_t column,
                               std::int32_t columns, const float* x) const {
        const std::int32_t span    = columns / static_cast<std::int32_t>(selectors_.size());
        const std::int32_t adapter = selectors_[static_cast<std::size_t>(column / span)];
        if (adapter < 0 || !active_[site]) { return 0.0; }
        double sum = 0.0;
        for (std::int32_t r = 0; r < rank_; ++r) {
            double low             = 0.0;
            const std::size_t base = a_index(adapter, r, 0);
            for (std::int32_t k = 0; k < kHidden; ++k) {
                low += static_cast<double>(a_[site][base + static_cast<std::size_t>(k)]) *
                       static_cast<double>(x[k]);
            }
            sum += static_cast<double>(b_[site][b_index(site, adapter, row, r)]) * low;
        }
        return sum;
    }

private:
    [[nodiscard]] std::size_t a_index(std::int32_t adapter, std::int32_t r, std::int32_t k) const {
        return (static_cast<std::size_t>(adapter) * stored_rank_ + static_cast<std::size_t>(r)) *
                   kHidden +
               static_cast<std::size_t>(k);
    }

    [[nodiscard]] std::size_t b_index(std::size_t site, std::int32_t adapter, std::int32_t row,
                                      std::int32_t r) const {
        return (static_cast<std::size_t>(adapter) * kRows[site] + static_cast<std::size_t>(row)) *
                   stored_rank_ +
               static_cast<std::size_t>(r);
    }

    std::int32_t rank_        = 0;
    std::int32_t stored_rank_ = 0;
    std::vector<std::int32_t> selectors_;
    std::array<bool, 2> active_;
    std::array<std::vector<float>, 2> a_;
    std::array<std::vector<float>, 2> b_;
    std::array<DeviceBuffer, 2> device_a_;
    std::array<DeviceBuffer, 2> device_b_;
    DeviceBuffer device_index_;
    ops::GdnInputLora lora_;
};

} // namespace ninfer::test
