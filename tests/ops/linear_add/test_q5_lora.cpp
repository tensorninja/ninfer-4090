// LinearAdd's LoRA form on the registered Q5 residual profiles ([5120,6144] and [5120,17408])
// against the FP64 oracle: residual + exact-decoded W x + B (A x) from the represented BF16 x and
// residual. Every route of both catalogs is covered: the GEMV at T=1, the small-T MMA, the
// R64C128 MMA in its full-tile (T=384) and tail-tile forms, and under AllowA8 the one INT8 route
// in each of its tiles and across the 4096-token staging tile at T=4100. A cancellation case on
// every A16 route holds the corrected output to the criterion when the residual cancels the
// corrected projection.

#include "ninfer/ops/linear_add.h"
#include "ops/lora/projection_lora_test_common.h"
#include "ops/op_tester.h"

#include <array>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::projection_lora;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
constexpr ReductionCriterion kA16{kBf16UnitRoundoff, kBf16UnitRoundoff, 2.0 * kBf16UnitRoundoff};
constexpr ReductionCriterion kA8{4.0e-2, 2.0e-2, 5.0e-2};

OpSpec linear_add_op(std::int32_t k) {
    OpSpec op;
    op.name       = "LinearAdd Q5 LoRA [5120," + std::to_string(k) + "]";
    op.input_rows = k;
    op.residual   = true;
    op.sites      = {{5120, 0}};
    op.outputs    = {5120};
    op.planes     = {{0, 0, 5120, 0, 0, 0, 0}};
    op.run        = [](const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup* lora,
                const Tensor& adapter_index, std::span<Tensor> outputs, ops::LinearPolicy policy,
                WorkspaceArena& workspace) {
        if (lora == nullptr) {
            ops::linear_add(x, parents[0], outputs[0], policy, workspace, nullptr);
        } else {
            ops::linear_add(x, parents[0], ops::LinearAddLora{*lora, adapter_index}, outputs[0],
                                   policy, workspace, nullptr);
        }
    };
    op.capacity = [k](ops::LinearPolicy policy, std::int32_t rank, std::int32_t min_tokens,
                      std::int32_t max_tokens) {
        return rank == 0 ? ops::linear_add_workspace_capacity_bytes(QType::Q5G64_F16S, 5120, k,
                                                                    policy, min_tokens, max_tokens)
                         : ops::linear_add_lora_workspace_capacity_bytes(
                               QType::Q5G64_F16S, 5120, k, policy, rank, min_tokens, max_tokens);
    };
    return op;
}

} // namespace

int main() {
    try {
        if (test::cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        int failures = 0;
        // K=6144: GEMV 1, small-T 2..256, MMA from 257 (full tiles at multiples of 128); A8:
        // INT8 at every T, in 32-, 64-, 128x64- and 128x128-tiles.
        {
            const std::array<ParentSpec, 1> parents{{{QType::Q5G64_F16S, 5120, 401U}}};
            const std::vector<ProfileCase> cases{
                {"A16", ops::LinearPolicy::A16Only, kA16, {1, 2, 33, 64, 256, 257, 300, 384}},
                {"A8", ops::LinearPolicy::AllowA8, kA8, {1, 17, 33, 193, 385, 4100}},
                {"A16 cancellation", ops::LinearPolicy::A16Only, kA16, {1, 33, 300, 384}, true},
            };
            failures += run(linear_add_op(6144), parents, cases, 4101U);
            failures += run_call_invariance(linear_add_op(6144), parents,
                                            ops::LinearPolicy::A16Only, kDecodeInvarianceWidth,
                                            kBatchedDecodeInvarianceWindows, true, 4111U);
        }
        // K=17408: GEMV 1, small-T 2..320, MMA from 321; A8: INT8 at every T (160-row tiles from
        // 385).
        {
            const std::array<ParentSpec, 1> parents{{{QType::Q5G64_F16S, 5120, 409U}}};
            const std::vector<ProfileCase> cases{
                {"A16", ops::LinearPolicy::A16Only, kA16, {1, 7, 65, 320, 321, 384, 1100}},
                {"A8", ops::LinearPolicy::AllowA8, kA8, {1, 64, 300, 4100}},
                {"A16 cancellation", ops::LinearPolicy::A16Only, kA16, {1, 65, 384, 1100}, true},
            };
            failures += run(linear_add_op(17408), parents, cases, 4201U);
            failures += run_call_invariance(linear_add_op(17408), parents,
                                            ops::LinearPolicy::A16Only, kDecodeInvarianceWidth,
                                            kBatchedDecodeInvarianceWindows, true, 4211U);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearAdd Q5 LoRA correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearAdd Q5 LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
