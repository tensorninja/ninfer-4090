#include "ninfer/ops/block_dynamic_conv.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// out is one BF16 rounding (relative 2^-8) of an FP32 sum of at most three terms of magnitude
// below 8; the absolute floor covers FP32 association error near cancellation.
constexpr PointwiseCriterion conv_criterion() { return {1.0e-4, 3.95e-3}; }

std::vector<float> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

// coefficient_rows is the row count of the packed projection the coefficients are a view of
// (4G for the [pre|post] layout the DFlash 2 drafter produces); half selects its first or second
// [2G] half.
int run_case(std::int32_t H, std::int32_t block, std::int32_t B, std::int32_t coefficient_rows,
             std::int32_t half, bool accumulate, std::uint32_t seed) {
    const std::int32_t G       = H / 16;
    const std::int32_t columns = block * B;
    const std::string label    = "block_dynamic_conv H=" + std::to_string(H) +
                              " block=" + std::to_string(block) + " B=" + std::to_string(B) +
                              " rows=" + std::to_string(coefficient_rows) +
                              " half=" + std::to_string(half) + (accumulate ? " accumulate" : "");
    const std::size_t plane    = static_cast<std::size_t>(H) * columns;
    const std::vector<float> x = random_bf16(plane, seed, -4.0F, 4.0F);
    const std::vector<float> base =
        random_bf16(static_cast<std::size_t>(H) * 2, seed + 1, -1.0F, 1.0F);
    const std::vector<float> coeff =
        random_bf16(static_cast<std::size_t>(coefficient_rows) * columns, seed + 2, -0.5F, 0.5F);
    const std::vector<float> prior = random_bf16(plane, seed + 3, -4.0F, 4.0F);

    std::vector<double> ref(plane);
    for (std::int32_t t = 0; t < columns; ++t) {
        const bool first = t % block == 0;
        for (std::int32_t c = 0; c < H; ++c) {
            double acc = 0.0;
            for (std::int32_t o = 0; o < 2; ++o) {
                if (o == 1 && first) continue;
                const double w = static_cast<double>(base[static_cast<std::size_t>(o) * H + c]) +
                                 coeff[static_cast<std::size_t>(t) * coefficient_rows +
                                       static_cast<std::size_t>(half) * 2 * G +
                                       static_cast<std::size_t>(o) * G + c / 16];
                acc += w * x[static_cast<std::size_t>(t - o) * H + c];
            }
            const std::size_t i = static_cast<std::size_t>(t) * H + c;
            ref[i]              = accumulate ? static_cast<double>(prior[i]) + acc : acc;
        }
    }

    DeviceBuffer d_x     = to_device_bf16(x);
    DeviceBuffer d_base  = to_device_bf16(base);
    DeviceBuffer d_coeff = to_device_bf16(coeff);
    GuardedDeviceBuffer d_out(plane * 2);
    if (accumulate) {
        std::vector<std::uint16_t> bits(plane);
        for (std::size_t i = 0; i < plane; ++i) bits[i] = f32_to_bf16(prior[i]);
        d_out.copy_from_host(bits.data(), plane * 2);
    } else {
        d_out.fill(0xff);
    }
    const Tensor x_t(d_x.p, DType::BF16, {H, columns});
    const Tensor packed(d_coeff.p, DType::BF16, {coefficient_rows, columns});
    const Tensor coefficients = packed.slice(0, half * 2 * G, 2 * G);
    const Tensor base_t(d_base.p, DType::BF16, {H, 2});
    Tensor out(d_out.data(), DType::BF16, {H, columns});
    ops::block_dynamic_conv(x_t, coefficients, base_t, block, accumulate, out, nullptr);
    cuda_synchronize();

    int failures =
        verify_pointwise(label, from_device_bf16(d_out.data(), plane), ref, conv_criterion());
    failures += d_out.verify_guards(label + " out");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 7300U;
    // Qwen3.8-27B DFlash 2 drafter: H=5120, block 8, B in {1,3,8}; coefficients are halves of the
    // packed [4G, columns] kernel projection.
    for (const std::int32_t B : {1, 3, 8}) {
        for (const std::int32_t half : {0, 1}) {
            for (const bool accumulate : {false, true}) {
                failures += run_case(5120, 8, B, 4 * 320, half, accumulate, seed++);
            }
        }
    }
    // A contiguous coefficient matrix and a different block length.
    failures += run_case(5120, 8, 2, 2 * 320, 0, false, seed++);
    failures += run_case(256, 5, 4, 2 * 16 + 8, 0, true, seed++);
    failures += run_case(128, 1, 3, 2 * 8, 0, false, seed++);
    std::cout << (failures ? "FAIL" : "OK") << " block_dynamic_conv\n";
    return failures ? 1 : 0;
}
