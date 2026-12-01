#include "ops/linear_swiglu/linear_swiglu_test_common.h"

#include "ninfer/ops/linear_swiglu.h"
#include "core/arena.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;

// Prefix reuse and continuation restore replay a cached prefix through calls of other widths, with
// the first uncached token re-indexed to column 0. Under AllowA8 every token's output must
// therefore be bitwise independent of the call width and of the column it occupies, with and
// without a LoRA correction. Each window re-runs a span of one 4100-token call (which
// crosses the 4096-token staging tile) as a call of its own and compares the bits.
int q4_a8_call_invariance() {
    constexpr std::int32_t kGateUpRows = 34816;
    constexpr std::int32_t kInputRows  = 5120;
    constexpr std::int32_t kRows       = 17408;
    constexpr std::int32_t kWidth      = 4100;
    constexpr std::int32_t kRank       = 16;

    struct Window {
        std::int32_t offset;
        std::int32_t width;
    };

    constexpr std::array<Window, 12> kWindows{{
        {0, 1},
        {2047, 1},
        {4099, 1},
        {3, 2},
        {10, 17},
        {100, 32},
        {101, 33},
        {200, 128},
        {301, 129},
        {1500, 257},
        {511, 1024},
        {3, 4097},
    }};

    const auto packed = test::quantized_weight::make_patterned_weight(
        QType::Q4G64_F16S, kGateUpRows, kInputRows, 1501U);
    DeviceBuffer weight_buffer(packed.payload.size());
    test::cuda_check(cudaMemcpy(weight_buffer.p, packed.payload.data(), packed.payload.size(),
                                cudaMemcpyHostToDevice),
                     "copy weight");
    const Weight weight = packed.device_weight(weight_buffer.p);

    std::vector<float> x(static_cast<std::size_t>(kInputRows) * kWidth);
    test::fill_uniform(x, 1502U, -1.0F, 1.0F);
    const DeviceBuffer device_x = test::to_device_bf16(x);

    // Gate and up read separate A planes; both B planes are [17408, 16].
    std::vector<DeviceBuffer> planes;
    for (std::uint32_t plane = 0; plane < 2; ++plane) {
        std::vector<float> a(static_cast<std::size_t>(kRank) * kInputRows);
        std::vector<float> b(static_cast<std::size_t>(kRows) * kRank);
        test::fill_uniform(a, 1503U + plane, -0.02F, 0.02F);
        test::fill_uniform(b, 1505U + plane, -0.5F, 0.5F);
        planes.push_back(test::to_device_bf16(a));
        planes.push_back(test::to_device_bf16(b));
    }
    const DeviceBuffer device_selector = test::to_device(std::vector<std::int32_t>{0});
    ops::LinearSwiGluLora lora;
    lora.group.rank          = kRank;
    lora.group.stored_rank   = kRank;
    lora.group.adapter_count = 1;
    lora.group.site_count    = 2;
    for (std::size_t site = 0; site < 2; ++site) {
        lora.group.sites[site] = ops::LoraSite{planes[2 * site].p,
                                               planes[2 * site + 1].p,
                                               kRows,
                                               kInputRows,
                                               static_cast<std::size_t>(kRank) * kInputRows * 2U,
                                               static_cast<std::size_t>(kRows) * kRank * 2U};
    }
    lora.adapter_index = Tensor(device_selector.p, DType::I32, {1});

    const std::size_t workspace_bytes = std::max(
        ops::linear_swiglu_workspace_capacity_bytes(QType::Q4G64_F16S, kGateUpRows, kInputRows,
                                                    ops::LinearPolicy::AllowA8, 1, kWidth),
        ops::linear_swiglu_lora_workspace_capacity_bytes(QType::Q4G64_F16S, kGateUpRows, kInputRows,
                                                         ops::LinearPolicy::AllowA8, kRank, 1,
                                                         kWidth));
    WorkspaceArena workspace(workspace_bytes);
    DeviceBuffer output(static_cast<std::size_t>(kRows) * kWidth * sizeof(std::uint16_t));

    // Runs tokens [offset, offset + width) as one call and returns the output bits.
    const auto run = [&](std::int32_t offset, std::int32_t width, bool corrected) {
        const Tensor input(static_cast<std::uint8_t*>(device_x.p) +
                               static_cast<std::size_t>(kInputRows) * offset * 2U,
                           DType::BF16, {kInputRows, width});
        Tensor out(output.p, DType::BF16, {kRows, width});
        workspace.reset();
        if (corrected) {
            ops::linear_swiglu(input, weight, lora, out, ops::LinearPolicy::AllowA8, workspace,
                               nullptr);
        } else {
            ops::linear_swiglu(input, weight, out, ops::LinearPolicy::AllowA8, workspace, nullptr);
        }
        test::cuda_check(cudaDeviceSynchronize(), "synchronize LinearSwiGLU");
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(kRows) * width);
        test::cuda_check(cudaMemcpy(bits.data(), output.p, bits.size() * sizeof(std::uint16_t),
                                    cudaMemcpyDeviceToHost),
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
                std::cerr << "LinearSwiGLU Q4_A8" << (corrected ? " LoRA" : "") << ": tokens "
                          << window.offset << ".." << window.offset + window.width - 1 << " as a "
                          << window.width << "-token call differ from the " << kWidth
                          << "-token call in " << differing << " of " << part.size()
                          << " outputs\n";
                ++failures;
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    using namespace ninfer;
    using namespace ninfer::test::linear_swiglu;

    try {
        // AllowA8 is one INT8 route over every T. Its private tile changes at 33 and 129
        // columns; the cases cover both sides of each change, the small widths a short final
        // chunk or a prefix-reuse suffix produces, and partial token tiles above them.
        constexpr std::array<std::int32_t, 17> kTokenCases{
            1, 2, 17, 32, 33, 64, 65, 128, 129, 255, 256, 257, 300, 384, 512, 513, 641,
        };
        int failures = run_profile(
            "LinearSwiGLU Q4_A8",
            {QType::Q4G64_F16S, 34816, 5120, 17408, 1401U, ActivationCompute::A8}, kTokenCases);
        if (failures == 77) { return 77; }
        failures += q4_a8_call_invariance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearSwiGLU Q4_A8 correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearSwiGLU Q4_A8 test failed: " << error.what() << '\n';
        return 1;
    }
}
