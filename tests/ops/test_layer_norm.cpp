#include "ninfer/ops/layer_norm.h"
#include "ops/norm_test_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {



constexpr ReductionCriterion layer_norm_bf16_criterion() {
    return {/*relative_l2*/ 1.9e-3, /*gross_absolute*/ 2.0e-4,
            /*gross_relative_to_max_reference*/ 2.7e-3};
}

template <int kVisionWidth>
std::vector<double> layer_norm_oracle(const std::vector<float>& x, const std::vector<float>& weight,
                                      const std::vector<float>& bias, std::int32_t rows,
                                      float kEps) {
    std::vector<double> output(x.size());
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * kVisionWidth;
        double mean            = 0.0;
        for (std::int32_t column = 0; column < kVisionWidth; ++column) {
            mean += static_cast<double>(x[base + column]);
        }
        mean /= static_cast<double>(kVisionWidth);

        double squared_deviation = 0.0;
        for (std::int32_t column = 0; column < kVisionWidth; ++column) {
            const double centered = static_cast<double>(x[base + column]) - mean;
            squared_deviation += centered * centered;
        }
        const double inverse =
            1.0 / std::sqrt(squared_deviation / static_cast<double>(kVisionWidth) + kEps);
        for (std::int32_t column = 0; column < kVisionWidth; ++column) {
            output[base + column] = (static_cast<double>(x[base + column]) - mean) * inverse *
                                        static_cast<double>(weight[column]) +
                                    static_cast<double>(bias[column]);
        }
    }
    return output;
}

template <int kVisionWidth = 1152>
int run_case(const char* label, std::int32_t rows, std::uint32_t seed, bool near_constant = false,
             bool bf16x2_unaligned = false, float kEps = 1e-6f) {
    const std::size_t n = static_cast<std::size_t>(kVisionWidth) * rows;
    std::vector<float> x(n), weight(kVisionWidth), bias(kVisionWidth);
    fill_uniform(x, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    fill_uniform(bias, seed + 2U, -1.0F, 1.0F);
    if (near_constant) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::size_t base = static_cast<std::size_t>(row) * kVisionWidth;
            for (std::int32_t column = 0; column < kVisionWidth; ++column) {
                x[base + column] = 1.0F + static_cast<float>((column % 5) - 2) / 128.0F;
            }
        }
    }
    round_to_bf16(x);
    round_to_bf16(weight);
    round_to_bf16(bias);
    const std::vector<double> reference =
        layer_norm_oracle<kVisionWidth>(x, weight, bias, rows, kEps);

    norm::DeviceInput device_x      = norm::make_input(x, bf16x2_unaligned);
    norm::DeviceInput device_weight = norm::make_input(weight, bf16x2_unaligned);
    norm::DeviceInput device_bias   = norm::make_input(bias, bf16x2_unaligned);
    const std::size_t leading       = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + n * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor tx(device_x.data, DType::BF16, {kVisionWidth, rows});
    Tensor tw(device_weight.data, DType::BF16, {kVisionWidth});
    Tensor tb(device_bias.data, DType::BF16, {kVisionWidth});
    Tensor tout(output_data, DType::BF16, {kVisionWidth, rows});
    ops::layer_norm(tx, tw, tb, kEps, tout, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(output_data, n), reference,
                                    layer_norm_bf16_criterion());
    failures +=
        norm::verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    failures += norm::verify_preserved(std::string(label) + " preserves x", device_x);
    failures += norm::verify_preserved(std::string(label) + " preserves weight", device_weight);
    failures += norm::verify_preserved(std::string(label) + " preserves bias", device_bias);
    return failures;
}

int run_residual(bool init) {
    constexpr int width = 1536, rows = 1024, n = width * rows;
    std::vector<float> state(n), delta(n), weight(width), bias(width);
    fill_uniform(state, 291, -16.f, 16.f);
    fill_uniform(delta, 292, -1.f, 1.f);
    fill_uniform(weight, 293, -.75f, .75f);
    fill_uniform(bias, 294, -.25f, .25f);
    round_to_bf16(delta);
    round_to_bf16(weight);
    round_to_bf16(bias);
    auto r = to_device_f32(state), x = to_device_bf16(delta), w = to_device_bf16(weight),
         b = to_device_bf16(bias);
    Tensor tr(r.p, DType::FP32, {width, rows}), tx(x.p, DType::BF16, {width, rows}),
        tw(w.p, DType::BF16, {width}), tb(b.p, DType::BF16, {width});
    ops::residual_layer_norm(tr, tx, init, tw, tb, 1.e-5f, tx, nullptr);
    for (int i = 0; i < n; ++i) { state[i] = init ? delta[i] : state[i] + delta[i]; }
    const auto reference = layer_norm_oracle<width>(state, weight, bias, rows, 1.e-5f);
    return verify_exact("FP32 residual", from_device<float>(r.p, n), state) +
           verify_reduction("residual_layer_norm", from_device_bf16(x, n), reference,
                            layer_norm_bf16_criterion());
}
} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = run_residual(true) + run_residual(false);
    failures += run_case<1536>("layer_norm [1536,1024]", 1024, 4201U, false, false, 1e-5f);
    failures += run_case("layer_norm vision [1152,1]", 1, 3101U);
    failures += run_case("layer_norm vision [1152,256]", 256, 3102U);
    failures += run_case("layer_norm vision [1152,4096]", 4096, 3103U);
    failures += run_case("layer_norm near-constant [1152,4]", 4, 3201U, true);

    failures += run_case<1024>("layer_norm [1024,3073]", 3073, 4391u, false, false, 1e-5f);

    // Alignment is not part of the public contract; this exercises the scalar fallback at the
    // registered width rather than adding a fictitious model shape.
    failures += run_case("layer_norm unaligned [1152,7]", 7, 3202U, false, true);

    std::cout << (failures ? "FAIL" : "OK") << " layer_norm correctness\n";
    return failures ? 1 : 0;
}
