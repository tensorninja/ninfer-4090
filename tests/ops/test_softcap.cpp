#include "ninfer/ops/softcap.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// FP32 division by the cap, an FP32 tanh of a few ulp, one FP32 product.
constexpr PointwiseCriterion softcap_fp32_criterion() { return {1.0e-7, 8.0e-7}; }

int run_case(std::int32_t physical, std::int32_t rows, std::int32_t cols, float cap, bool in_place,
             std::uint32_t seed) {
    const std::string label = "tanh_softcap rows=" + std::to_string(rows) + "/" +
                              std::to_string(physical) + " B=" + std::to_string(cols) +
                              (in_place ? " in-place" : "");
    const std::size_t n = static_cast<std::size_t>(physical) * cols;
    std::vector<float> x(n);
    fill_uniform(x, seed, -60.0F, 60.0F);
    for (std::size_t i = 0; i < n; i += 7) x[i] *= 1.0e-3F;  // small-magnitude region
    for (std::size_t i = 3; i < n; i += 101) x[i] *= 40.0F;  // deep saturation
    std::vector<double> ref;
    std::vector<double> got;
    std::vector<float> expected_pad;
    for (std::int32_t c = 0; c < cols; ++c) {
        for (std::int32_t r = 0; r < rows; ++r) {
            ref.push_back(cap * std::tanh(static_cast<double>(x[static_cast<std::size_t>(c) * physical + r]) / cap));
        }
    }
    DeviceBuffer d_x = to_device_f32(x);
    DeviceBuffer d_out(n * 4);
    const std::vector<float> poison(n, -12345.0F);
    d_out.copy_from_host(poison.data(), n * 4);
    Tensor full_x(d_x.p, DType::FP32, {physical, cols});
    Tensor full_out(in_place ? d_x.p : d_out.p, DType::FP32, {physical, cols});
    Tensor view_x   = full_x.slice(0, 0, rows);
    Tensor view_out = full_out.slice(0, 0, rows);
    ops::tanh_softcap(view_x, cap, view_out, nullptr);
    cuda_synchronize();

    const std::vector<float> result = from_device<float>(in_place ? d_x : d_out, n);
    int failures                    = 0;
    for (std::int32_t c = 0; c < cols; ++c) {
        for (std::int32_t r = 0; r < physical; ++r) {
            const std::size_t i = static_cast<std::size_t>(c) * physical + r;
            if (r < rows) {
                got.push_back(result[i]);
            } else if (result[i] != (in_place ? x[i] : -12345.0F)) {
                std::cerr << label << ": padding row " << r << " was written\n";
                return 1;
            }
        }
    }
    failures += verify_pointwise(label, got, ref, softcap_fp32_criterion());
    if (!in_place) {
        failures += verify_exact((label + " preserves x").c_str(), from_device<float>(d_x, n), x);
    }
    return failures;
}

// A logit's output bits do not depend on the call width or on the column it occupies.
int run_call_invariance(std::int32_t physical, std::int32_t rows, std::int32_t total,
                        std::initializer_list<std::int32_t> widths, std::uint32_t seed) {
    const std::string label = "tanh_softcap invariance rows=" + std::to_string(rows) + "/" +
                              std::to_string(physical);
    const std::size_t n = static_cast<std::size_t>(physical) * total;
    std::vector<float> x(n);
    fill_uniform(x, seed, -60.0F, 60.0F);
    DeviceBuffer d_x = to_device_f32(x);
    DeviceBuffer d_full(n * 4);
    Tensor all_x(d_x.p, DType::FP32, {physical, total});
    Tensor all_out(d_full.p, DType::FP32, {physical, total});
    Tensor full_out = all_out.slice(0, 0, rows);
    ops::tanh_softcap(all_x.slice(0, 0, rows), 30.0F, full_out, nullptr);
    cuda_synchronize();
    const std::vector<std::uint32_t> full = from_device<std::uint32_t>(d_full, n);
    for (const std::int32_t width : widths) {
        for (const std::int32_t offset : {0, 5, 601}) {
            if (offset + width > total) continue;
            DeviceBuffer d_part(static_cast<std::size_t>(physical) * width * 4);
            Tensor part_out =
                Tensor(d_part.p, DType::FP32, {physical, width}).slice(0, 0, rows);
            ops::tanh_softcap(all_x.slice(1, offset, width).slice(0, 0, rows), 30.0F,
                              part_out, nullptr);
            cuda_synchronize();
            const std::vector<std::uint32_t> part =
                from_device<std::uint32_t>(d_part, static_cast<std::size_t>(physical) * width);
            for (std::int32_t c = 0; c < width; ++c) {
                for (std::int32_t r = 0; r < rows; ++r) {
                    if (part[static_cast<std::size_t>(c) * physical + r] !=
                        full[static_cast<std::size_t>(offset + c) * physical + r]) {
                        std::cerr << label << ": width " << width << " offset " << offset
                                  << " column " << c << " row " << r
                                  << " differs from the full call\n";
                        return 1;
                    }
                }
            }
        }
    }
    std::cout << "    " << label << ": bit-identical across widths and offsets\n";
    return 0;
}

// scaled_tanh_softcap: BF16 [N,B] head output to FP32 cap * tanh(x * multiplier / cap). The
// FP32 product with the folded scale adds one FP32 rounding of the argument to the tanh criterion.
constexpr PointwiseCriterion scaled_softcap_criterion() { return {2.0e-7, 1.6e-6}; }

int run_scaled_case(std::int32_t rows, std::int32_t cols, float multiplier, float cap,
                    std::uint32_t seed) {
    const std::string label =
        "scaled_tanh_softcap N=" + std::to_string(rows) + " B=" + std::to_string(cols);
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    std::vector<float> x(n);
    fill_uniform(x, seed, -120.0F, 120.0F);
    for (std::size_t i = 0; i < n; i += 7) x[i] *= 1.0e-3F; // small-magnitude region
    for (std::size_t i = 3; i < n; i += 101) x[i] *= 30.0F; // deep saturation
    round_to_bf16(x);
    std::vector<std::uint16_t> bits(n);
    std::vector<double> ref(n);
    for (std::size_t i = 0; i < n; ++i) {
        bits[i] = f32_to_bf16(x[i]);
        ref[i]  = static_cast<double>(cap) *
                 std::tanh(static_cast<double>(x[i]) * static_cast<double>(multiplier) /
                           static_cast<double>(cap));
    }
    DeviceBuffer d_x = to_device(bits);
    DeviceBuffer d_out(n * 4);
    Tensor tx(d_x.p, DType::BF16, {rows, cols});
    Tensor tout(d_out.p, DType::FP32, {rows, cols});
    ops::scaled_tanh_softcap(tx, multiplier, cap, tout, nullptr);
    cuda_synchronize();
    const std::vector<float> result = from_device<float>(d_out, n);
    std::vector<double> got(result.begin(), result.end());
    int failures = verify_pointwise(label, got, ref, scaled_softcap_criterion());
    failures +=
        verify_exact((label + " preserves x").c_str(), from_device<std::uint16_t>(d_x, n), bits);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_case(201024, 200058, 1, 30.0F, true, 11U);
    failures += run_case(201024, 200058, 8, 30.0F, false, 12U);
    failures += run_case(201024, 200058, 64, 30.0F, true, 13U);
    failures += run_case(1000, 1000, 3, 4.0F, false, 14U);
    // The Inkling unembedding geometry at decode/verify widths, and every width on fewer rows.
    failures += run_call_invariance(201024, 200058, 70, {1, 2, 63, 64, 65}, 15U);
    failures += run_call_invariance(8192, 8000, 4700, {1, 2, 63, 64, 65, 513, 4096}, 16U);
    // Muse Glimmer's head: 202048 rows, multiplier 0.19611613513818404, cap 20, decode and
    // prefill readout widths, and an odd element count.
    failures += run_scaled_case(202048, 1, 0.19611613513818404F, 20.0F, 17U);
    failures += run_scaled_case(202048, 8, 0.19611613513818404F, 20.0F, 18U);
    failures += run_scaled_case(1001, 3, 0.5F, 4.0F, 19U);
    std::cout << (failures ? "FAIL" : "OK") << " tanh_softcap\n";
    return failures ? 1 : 0;
}
