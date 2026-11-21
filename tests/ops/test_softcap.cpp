#include "ninfer/ops/softcap.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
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
    std::cout << (failures ? "FAIL" : "OK") << " tanh_softcap\n";
    return failures ? 1 : 0;
}
