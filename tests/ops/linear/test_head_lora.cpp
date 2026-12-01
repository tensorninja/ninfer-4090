// Linear's LoRA form on the two head problems against the FP64 oracle: the W8 output head
// [248320,5120] across every route boundary (small-T 1..33, MMA c48 34..48, r32c64 49..64, r64c128
// above with a token-slice tail), and the Q4 MTP draft head [131072,5120] at T 1..8 (GEMV at T=1,
// small-T MMA above), whose output row n reads B row b_rows[n] of the vocabulary-wide site.
// Corrected columns meet the A16 criterion and the uncorrected formula fails it; negative
// selectors, inactive sites and no-bank calls are the uncorrected Linear bit for bit; a captured
// graph replays across selector rewrites.

#include "ninfer/ops/linear.h"
#include "ops/lora/projection_lora_test_common.h"
#include "ops/op_tester.h"

#include <array>
#include <exception>
#include <iostream>
#include <memory>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::projection_lora;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
constexpr ReductionCriterion kA16{kBf16UnitRoundoff, kBf16UnitRoundoff, 2.0 * kBf16UnitRoundoff};
constexpr std::int32_t kVocabulary    = 248320;
constexpr std::int32_t kHidden        = 5120;
constexpr std::int32_t kDraftHeadRows = 131072;

OpSpec head_op(std::string name, QType qtype, std::int32_t rows,
               std::shared_ptr<const DeviceBuffer> row_map,
               std::vector<std::int32_t> host_row_map) {
    OpSpec op;
    op.name           = std::move(name);
    op.input_rows     = kHidden;
    op.residual       = false;
    op.sites          = {{kVocabulary, 0}};
    op.outputs        = {rows};
    op.planes         = {{0, 0, rows, 0, 0, 0, 0, std::move(host_row_map)}};
    const auto b_rows = [row_map, rows] {
        return row_map ? Tensor(row_map->p, DType::I32, {rows}) : Tensor{};
    };
    op.run = [b_rows](const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup* lora,
                      const Tensor& adapter_index, std::span<Tensor> outputs, ops::LinearPolicy,
                      WorkspaceArena& workspace) {
        if (lora == nullptr) {
            ops::linear(x, parents[0], outputs[0], nullptr);
        } else {
            ops::linear(x, parents[0], ops::LinearLora{*lora, adapter_index, b_rows()}, outputs[0],
                        workspace, nullptr);
        }
    };
    op.capacity = [qtype, rows](ops::LinearPolicy policy, std::int32_t rank,
                                std::int32_t min_tokens, std::int32_t max_tokens) {
        return rank == 0 ? ops::linear_workspace_capacity_bytes(qtype, rows, kHidden, policy,
                                                                min_tokens, max_tokens)
                         : ops::linear_lora_workspace_capacity_bytes(qtype, rows, kHidden, rank,
                                                                     min_tokens, max_tokens);
    };
    op.graph_run = [b_rows](const Tensor& x, std::span<const Weight> parents,
                            const ops::LoraGroup& lora, const Tensor& adapter_index,
                            std::span<Tensor> outputs, WorkspaceArena& workspace,
                            cudaStream_t stream) {
        ops::linear(x, parents[0], ops::LinearLora{lora, adapter_index, b_rows()}, outputs[0],
                    workspace, stream);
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
        {
            const std::array<ParentSpec, 1> parents{{{QType::W8G32_F16S, kVocabulary, 601U}}};
            const std::vector<ProfileCase> cases{
                {"A16", ops::LinearPolicy::A16Only, kA16, {1, 2, 8, 33, 34, 48, 49, 64, 65, 130}},
            };
            failures += run(head_op("Linear W8 output head LoRA [248320,5120]", QType::W8G32_F16S,
                                    kVocabulary, nullptr, {}),
                            parents, cases, 6101U);
        }
        {
            // A shortlist of distinct vocabulary rows in a scattered order (7 is coprime with the
            // vocabulary size).
            std::vector<std::int32_t> map(static_cast<std::size_t>(kDraftHeadRows));
            for (std::int32_t n = 0; n < kDraftHeadRows; ++n) {
                map[static_cast<std::size_t>(n)] =
                    static_cast<std::int32_t>((static_cast<std::int64_t>(n) * 7 + 3) % kVocabulary);
            }
            const auto device_map = std::make_shared<const DeviceBuffer>(to_device(map));
            const std::array<ParentSpec, 1> parents{{{QType::Q4G64_F16S, kDraftHeadRows, 607U}}};
            const std::vector<ProfileCase> cases{
                {"A16", ops::LinearPolicy::A16Only, kA16, {1, 2, 3, 5, 8}},
            };
            failures += run(head_op("Linear Q4 draft head LoRA [131072,5120]", QType::Q4G64_F16S,
                                    kDraftHeadRows, device_map, map),
                            parents, cases, 6203U);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Linear head LoRA correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Linear head LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
