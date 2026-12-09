// AttnInputProj's split-parent LoRA form against the FP64 oracle: each of q, gate, k and v is the
// exact-decoded parent rows times x plus B (A x) of its site, from the represented BF16 x. Query
// and gate share one A. Every route is covered: the small-T MMA through T=4096, the grouped pair
// MMA above it (full tiles at T=4224, a tail tile at T=4300), and the INT8 jobs under AllowA8 at
// every T, across the 4096-token staging tile at T=4100.

#include "ninfer/ops/attn_input_proj.h"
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

constexpr ReductionCriterion kA16{2.9e-3, 4.0e-3, 4.5e-3};
constexpr ReductionCriterion kA8{4.0e-2, 2.0e-2, 5.0e-2};

OpSpec attn_op() {
    OpSpec op;
    op.name       = "AttnInputProj Q4/Q5 LoRA";
    op.input_rows = 5120;
    op.residual   = false;
    op.sites      = {{6144, 0}, {6144, 0}, {1024, 1}, {1024, 2}};
    op.outputs    = {6144, 6144, 1024, 1024};
    op.planes     = {
        {0, 0, 6144, 0, 0, 0, 0},
        {1, 0, 6144, 1, 0, 1, 0},
        {0, 6144, 1024, 2, 0, 2, 0},
        {1, 6144, 1024, 3, 0, 3, 0},
    };
    op.run = [](const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup* lora,
                const Tensor& adapter_index, std::span<Tensor> outputs, ops::LinearPolicy policy,
                WorkspaceArena& workspace) {
        if (lora == nullptr) {
            ops::attn_input_proj(x, parents[0], parents[1], outputs[0], outputs[1], outputs[2],
                                 outputs[3], policy, workspace, nullptr);
        } else {
            ops::attn_input_proj(x, parents[0], parents[1],
                                 ops::AttnInputLora{*lora, adapter_index}, outputs[0], outputs[1],
                                 outputs[2], outputs[3], policy, workspace, nullptr);
        }
    };
    op.capacity = [](ops::LinearPolicy policy, std::int32_t rank, std::int32_t min_tokens,
                     std::int32_t max_tokens) {
        return rank == 0 ? ops::attn_input_proj_workspace_capacity_bytes(5120, policy, min_tokens,
                                                                         max_tokens)
                         : ops::attn_input_proj_lora_workspace_capacity_bytes(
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
            {QType::Q4G64_F16S, 7168, 103U},
            {QType::Q5G64_F16S, 7168, 107U},
        }};
        const std::vector<ProfileCase> cases{
            {"A16", ops::LinearPolicy::A16Only, kA16, {1, 2, 7, 33, 64, 65, 129, 4097, 4224, 4300}},
            {"A8", ops::LinearPolicy::AllowA8, kA8, {1, 300, 4100}},
        };
        int failures = run(attn_op(), parents, cases, 4301U);
        failures += run_call_invariance(attn_op(), parents, ops::LinearPolicy::AllowA8,
                                        kInvarianceWidth, kInvarianceWindows, true, 4311U);
        failures += run_call_invariance(attn_op(), parents, ops::LinearPolicy::A16Only,
                                        kDecodeInvarianceWidth, kDecodeInvarianceWindows, true,
                                        4313U);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " AttnInputProj LoRA correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "AttnInputProj LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
