#pragma once

#include "ninfer/ops/linear.h"

#include "core/arena.h"
#include "ops/common/lora_expand.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

enum class Q5LinearAddScheduleId {
    GemvResidual,
    SmallTMmaResidual,
    MmaResidualR64C128,
    Int8ResidualT128R128,
    Int8ResidualT128R160,
};

struct Q5LinearAddProblem {
    std::int32_t rows;
    std::int32_t k;
    std::int32_t padded_k;
    std::int32_t cols;
};

struct Q5LinearAddPlan {
    Q5LinearAddScheduleId schedule;
    std::size_t workspace_bytes;
};

const char* q5_linear_add_schedule_name(Q5LinearAddScheduleId schedule) noexcept;

bool q5_linear_add_admits(const Q5LinearAddProblem& problem) noexcept;
Q5LinearAddPlan q5_linear_add_resolve_plan(const Q5LinearAddProblem& problem, LinearPolicy policy);

std::size_t q5_linear_add_capacity_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                   std::int32_t padded_k, std::int32_t min_cols,
                                                   std::int32_t max_cols, LinearPolicy policy);

// `lora` is the call's one-site correction over the residual rows, or null for the uncorrected
// form; every route has both.
void q5_linear_add_execute_plan(const Q5LinearAddPlan& plan, const Tensor& x, const Weight& w,
                                Tensor& residual_out, WorkspaceArena& ws, LinearPolicy policy,
                                const LoraExpand* lora, cudaStream_t stream);
void q5_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual_out,
                            WorkspaceArena& ws, LinearPolicy policy, const LoraExpand* lora,
                            cudaStream_t stream);

} // namespace ninfer::ops::detail
