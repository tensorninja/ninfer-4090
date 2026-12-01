#pragma once

// Shared FP64-oracle harness for the LoRA forms of the fused Q4/Q5 projection Ops (linear_add,
// attn_input_proj, gdn_input_proj). An Op is described by its output tensors, by planes that map a
// contiguous row range of one packed parent to a row range of one output and of one LoRA site, and
// by callables that run its uncorrected and corrected forms. The harness exact-decodes the parents,
// evaluates every plane and every correction naively in FP64 from the represented BF16 inputs, and
// checks:
//
// - every corrected plane against the Op's criterion, and that the uncorrected formula fails it;
// - columns whose selector is negative, planes whose site is inactive, and calls with no active
//   site against the uncorrected Op, bit for bit;
// - the workspace high-water mark against the exact capacity query;
// - for a cancellation case, corrected columns whose residual cancels the corrected projection.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"
#include "ops/op_check.h"
#include "ops/quantized_weight.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::test::projection_lora {

struct SiteSpec {
    std::int32_t rows;        // N of the site's B plane
    std::int32_t shrink_slot; // sites of one slot read one A plane
};

struct PlaneSpec {
    std::int32_t parent;     // index into the Op's parents
    std::int32_t parent_row; // first parent row of the plane
    std::int32_t rows;
    std::int32_t output;     // index into the Op's outputs
    std::int32_t output_row; // first output row of the plane
    std::int32_t site;       // LoRA site correcting the plane
    std::int32_t site_row;   // site row of the plane's first row
};

struct OpSpec {
    std::string name;
    std::int32_t input_rows;
    bool residual; // planes accumulate into their BF16 input (linear_add)
    std::vector<SiteSpec> sites;
    std::vector<std::int32_t> outputs; // rows of each BF16 [rows, T] output
    std::vector<PlaneSpec> planes;     // together they cover every output row once
    // Runs the Op over x into `outputs`; `lora` is null for the uncorrected form.
    std::function<void(const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup* lora,
                       const Tensor& adapter_index, std::span<Tensor> outputs,
                       ops::LinearPolicy policy, WorkspaceArena& workspace)>
        run;
    // Exact transient capacity; rank 0 queries the uncorrected form.
    std::function<std::size_t(ops::LinearPolicy policy, std::int32_t rank, std::int32_t min_tokens,
                              std::int32_t max_tokens)>
        capacity;
};

struct ParentSpec {
    QType qtype;
    std::int32_t rows;
    std::uint32_t seed;
};

struct ProfileCase {
    std::string label;
    ops::LinearPolicy policy;
    ReductionCriterion criterion;
    std::vector<std::int32_t> tokens; // increasing
    // Residual Ops only: replaces the scenarios with one whose residual is minus the BF16-rounded
    // corrected output, so the exact result is the small rounding residue and an implementation
    // that rounds the corrected projection before the residual add cancels it to zero.
    bool cancellation = false;
};

// Runs every scenario of every case. Returns the failure count.
int run(const OpSpec& op, std::span<const ParentSpec> parents, std::span<const ProfileCase> cases,
        std::uint32_t seed);

} // namespace ninfer::test::projection_lora
