#include "ops/linear_add/linear_add_test_common.h"

#include "ninfer/ops/linear_add.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using ninfer::test::linear_add::ActivationCompute;
using ninfer::test::linear_add::ShapeCase;
using ninfer::test::linear_add::WeightFormat;

int q5_a8_conformance() {
    // AllowA8 is one INT8 route over every T. Its private tile changes at 33, 193 and 385
    // columns, so both sides of each change are covered, as are the small widths a short final
    // chunk or a prefix-reuse suffix produces and the masked and exact tile shapes above them.
    constexpr std::array<std::int32_t, 3> kTileStarts{33, 193, 385};
    constexpr std::array<std::int32_t, 9> kInteriors{2, 8, 17, 64, 128, 129, 256, 257, 512};

    int failures = 0;
    failures += test::linear_add::run_shape("Q5_A8 LinearAdd", WeightFormat::Q5G64F16S,
                                            ActivationCompute::A8,
                                            ShapeCase{5120, 6144, 401U, kTileStarts, kInteriors});
    failures += test::linear_add::run_shape("Q5_A8 LinearAdd", WeightFormat::Q5G64F16S,
                                            ActivationCompute::A8,
                                            ShapeCase{5120, 17408, 409U, kTileStarts, kInteriors});
    return failures;
}

// Prefix reuse and continuation restore replay a cached prefix through calls of other widths, with
// the first uncached token re-indexed to column 0. Under AllowA8 every token's output must
// therefore be bitwise independent of the call width and of the column it occupies, with and
// without a LoRA correction. Each window re-runs a span of one 4100-token call (which
// crosses the 4096-token staging tile) as a call of its own and compares the bits.
int q5_a8_call_invariance(std::int32_t k, std::uint32_t seed) {
    constexpr std::int32_t kRows  = 5120;
    constexpr std::int32_t kWidth = 4100;
    constexpr std::int32_t kRank  = 16;

    struct Window {
        std::int32_t offset;
        std::int32_t width;
    };

    constexpr std::array<Window, 14> kWindows{{
        {0, 1},
        {2047, 1},
        {4099, 1},
        {3, 2},
        {10, 17},
        {100, 32},
        {101, 33},
        {200, 64},
        {301, 128},
        {1000, 192},
        {1500, 193},
        {2000, 385},
        {511, 1024},
        {3, 4097},
    }};

    const auto packed =
        test::quantized_weight::make_patterned_weight(QType::Q5G64_F16S, kRows, k, seed);
    DeviceBuffer weight_buffer(packed.payload.size());
    test::cuda_check(cudaMemcpy(weight_buffer.p, packed.payload.data(), packed.payload.size(),
                                cudaMemcpyHostToDevice),
                     "copy weight");
    const Weight weight = packed.device_weight(weight_buffer.p);

    std::vector<float> x(static_cast<std::size_t>(k) * kWidth);
    test::fill_uniform(x, seed + 1U, -1.0F, 1.0F);
    const DeviceBuffer device_x = test::to_device_bf16(x);
    std::vector<float> residual_values(static_cast<std::size_t>(kRows) * kWidth);
    test::fill_uniform(residual_values, seed + 2U, -4.0F, 4.0F);
    const DeviceBuffer device_residual = test::to_device_bf16(residual_values);

    std::vector<float> a(static_cast<std::size_t>(kRank) * k);
    std::vector<float> b(static_cast<std::size_t>(kRows) * kRank);
    test::fill_uniform(a, seed + 3U, -0.02F, 0.02F);
    test::fill_uniform(b, seed + 4U, -0.5F, 0.5F);
    const DeviceBuffer device_a        = test::to_device_bf16(a);
    const DeviceBuffer device_b        = test::to_device_bf16(b);
    const DeviceBuffer device_selector = test::to_device(std::vector<std::int32_t>{0});
    ops::LinearAddLora lora;
    lora.group.rank          = kRank;
    lora.group.stored_rank   = kRank;
    lora.group.adapter_count = 1;
    lora.group.site_count    = 1;
    lora.group.sites[0]      = ops::LoraSite{device_a.p,
                                        device_b.p,
                                        kRows,
                                        k,
                                        static_cast<std::size_t>(kRank) * k * 2U,
                                        static_cast<std::size_t>(kRows) * kRank * 2U};
    lora.adapter_index       = Tensor(device_selector.p, DType::I32, {1});

    const std::size_t workspace_bytes =
        std::max(ops::linear_add_workspace_capacity_bytes(QType::Q5G64_F16S, kRows, k,
                                                          ops::LinearPolicy::AllowA8, 1, kWidth),
                 ops::linear_add_lora_workspace_capacity_bytes(
                     QType::Q5G64_F16S, kRows, k, ops::LinearPolicy::AllowA8, kRank, 1, kWidth));
    WorkspaceArena workspace(workspace_bytes);
    DeviceBuffer output(static_cast<std::size_t>(kRows) * kWidth * sizeof(std::uint16_t));

    // Runs tokens [offset, offset + width) as one call and returns the output bits.
    const auto run = [&](std::int32_t offset, std::int32_t width, bool corrected) {
        const std::size_t bytes = static_cast<std::size_t>(kRows) * width * sizeof(std::uint16_t);
        test::cuda_check(cudaMemcpy(output.p,
                                    static_cast<const std::uint8_t*>(device_residual.p) +
                                        static_cast<std::size_t>(kRows) * offset * 2U,
                                    bytes, cudaMemcpyDeviceToDevice),
                         "copy residual");
        const Tensor input(static_cast<std::uint8_t*>(device_x.p) +
                               static_cast<std::size_t>(k) * offset * 2U,
                           DType::BF16, {k, width});
        Tensor residual_out(output.p, DType::BF16, {kRows, width});
        workspace.reset();
        if (corrected) {
            ops::linear_add(input, weight, lora, residual_out, ops::LinearPolicy::AllowA8,
                            workspace, nullptr);
        } else {
            ops::linear_add(input, weight, residual_out, ops::LinearPolicy::AllowA8, workspace,
                            nullptr);
        }
        test::cuda_check(cudaDeviceSynchronize(), "synchronize linear_add");
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(kRows) * width);
        test::cuda_check(cudaMemcpy(bits.data(), output.p, bytes, cudaMemcpyDeviceToHost),
                         "copy output");
        return bits;
    };

    int failures = 0;
    for (const bool corrected : {false, true}) {
        const std::vector<std::uint16_t> full = run(0, kWidth, corrected);
        for (const Window& window : kWindows) {
            const std::vector<std::uint16_t> part = run(window.offset, window.width, corrected);
            const std::uint16_t* expected =
                full.data() + static_cast<std::size_t>(kRows) * window.offset;
            std::size_t differing = 0;
            for (std::size_t index = 0; index < part.size(); ++index) {
                differing += part[index] != expected[index] ? 1U : 0U;
            }
            if (differing != 0) {
                std::cerr << "Q5_A8 LinearAdd [5120," << k << "]" << (corrected ? " LoRA" : "")
                          << ": tokens " << window.offset << ".."
                          << window.offset + window.width - 1 << " as a " << window.width
                          << "-token call differ from the " << kWidth << "-token call in "
                          << differing << " of " << part.size() << " outputs\n";
                ++failures;
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear_add::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        int failures = q5_a8_conformance();
        failures += q5_a8_call_invariance(6144, 501U);
        failures += q5_a8_call_invariance(17408, 509U);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q5_A8 LinearAdd\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q5_A8 LinearAdd: " << error.what() << '\n';
        return 1;
    }
}
