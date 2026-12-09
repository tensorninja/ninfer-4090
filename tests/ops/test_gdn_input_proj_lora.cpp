// GdnInputProj's two-parent LoRA form against the FP64 oracle: qkv is the Q4 query/key rows and
// the Q5 value rows times x plus B_0 (A_0 x) over the [10240] channel site, z the Q5 z rows times x
// plus B_1 (A_1 x), from the represented BF16 x. Every route is covered: the small-T MMA through
// T=4096, the grouped mixed MMA above it (full tiles at T=4224, a tail tile at T=4300), and the
// INT8 jobs under AllowA8 at every T, across the 4096-token staging tile at T=4100.

#include "ninfer/ops/gdn_input_proj.h"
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

constexpr ReductionCriterion kA16{3.0e-3, 4.0e-3, 3.5e-3};
constexpr ReductionCriterion kA8{4.0e-2, 2.0e-2, 5.0e-2};

OpSpec gdn_op() {
    OpSpec op;
    op.name       = "GdnInputProj Q4/Q5 LoRA";
    op.input_rows = 5120;
    op.residual   = false;
    op.sites      = {{10240, 0}, {6144, 1}};
    op.outputs    = {10240, 6144};
    op.planes     = {
        {0, 0, 4096, 0, 0, 0, 0},
        {1, 0, 6144, 0, 4096, 0, 4096},
        {1, 6144, 6144, 1, 0, 1, 0},
    };
    op.run = [](const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup* lora,
                const Tensor& adapter_index, std::span<Tensor> outputs, ops::LinearPolicy policy,
                WorkspaceArena& workspace) {
        if (lora == nullptr) {
            ops::gdn_input_proj(x, parents[0], parents[1], outputs[0], outputs[1], policy,
                                workspace, nullptr);
        } else {
            ops::gdn_input_proj(x, parents[0], parents[1], ops::GdnInputLora{*lora, adapter_index},
                                outputs[0], outputs[1], policy, workspace, nullptr);
        }
    };
    op.capacity = [](ops::LinearPolicy policy, std::int32_t rank, std::int32_t min_tokens,
                     std::int32_t max_tokens) {
        return rank == 0 ? ops::gdn_input_proj_workspace_capacity_bytes(5120, policy, min_tokens,
                                                                        max_tokens)
                         : ops::gdn_input_proj_lora_workspace_capacity_bytes(
                               5120, policy, rank, min_tokens, max_tokens);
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
        const std::array<ParentSpec, 2> parents{{
            {QType::Q4G64_F16S, 4096, 409U},
            {QType::Q5G64_F16S, 12288, 419U},
        }};
        const std::vector<ProfileCase> cases{
            {"A16", ops::LinearPolicy::A16Only, kA16, {1, 2, 33, 64, 65, 4097, 4224, 4300}},
            {"A8", ops::LinearPolicy::AllowA8, kA8, {1, 300, 4100}},
        };
        int failures = run(gdn_op(), parents, cases, 4401U);
        failures += run_call_invariance(gdn_op(), parents, ops::LinearPolicy::AllowA8,
                                        kInvarianceWidth, kInvarianceWindows, true, 4411U);
        failures += run_call_invariance(gdn_op(), parents, ops::LinearPolicy::A16Only,
                                        kDecodeInvarianceWidth, kDecodeInvarianceWindows, true,
                                        4413U);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " GdnInputProj LoRA correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "GdnInputProj LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
