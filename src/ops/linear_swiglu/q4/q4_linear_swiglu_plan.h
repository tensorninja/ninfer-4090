#pragma once

#include "ninfer/ops/linear.h"

#include "core/arena.h"
#include "ops/common/lora_expand.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

enum class Q4LinearSwiGluScheduleId {
    GemvPair,
    SmallTMma,
    MmaSplitHalfPairR32C128,
    Int8FoldedT128R64,
};

struct Q4LinearSwiGluProblem {
    std::int32_t gate_up_rows;
    std::int32_t output_rows;
    std::int32_t k;
    std::int32_t padded_k;
    std::int32_t cols;
};

struct Q4LinearSwiGluPlan {
    Q4LinearSwiGluScheduleId schedule;
    std::size_t workspace_bytes;
};

const char* q4_linear_swiglu_schedule_name(Q4LinearSwiGluScheduleId schedule) noexcept;

bool q4_linear_swiglu_admits(const Q4LinearSwiGluProblem& problem) noexcept;
Q4LinearSwiGluPlan q4_linear_swiglu_resolve_plan(const Q4LinearSwiGluProblem& problem,
                                                 LinearPolicy policy);

std::size_t q4_linear_swiglu_capacity_workspace_bytes(std::int32_t gate_up_rows,
                                                      std::int32_t output_rows, std::int32_t k,
                                                      std::int32_t padded_k, LinearPolicy policy,
                                                      std::int32_t min_cols,
                                                      std::int32_t max_cols);

// `lora` is null for the uncorrected Op; otherwise every route adds it before silu(gate) * up. The
// route catalog and its workspace do not depend on it.
void q4_linear_swiglu_execute_plan(const Q4LinearSwiGluPlan& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, LinearPolicy policy, const LoraExpand* lora,
                                   WorkspaceArena& ws, cudaStream_t stream);
void q4_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                               const LoraExpand* lora, WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops::detail
