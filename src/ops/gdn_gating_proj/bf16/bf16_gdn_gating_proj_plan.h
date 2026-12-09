#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/lora.h"
#include "ops/common/lora_expand.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

enum class Bf16GdnGatingScheduleId {
    GemvPairedRows,
    SmallTSplit10,
    SimtWarpRowC4,
    SimtWarpRowC8,
    MmaCooperativeSplit32,
    MmaCooperativeSplit16,
    MmaCooperativeSplit8,
    MmaCooperativeSplit4,
    MmaCooperativeSplit2,
    MmaUnsplit,
};

struct Bf16GdnGatingProblem {
    std::int32_t heads;
    std::int32_t input_rows;
    std::int32_t cols;
};

struct Bf16GdnGatingPlan {
    Bf16GdnGatingScheduleId schedule;
    Bf16GdnGatingTokenVariant token_variant;
    std::size_t workspace_bytes;
};

enum class Bf16GdnNormGatingScheduleId {
    Composed,
    MmaCooperativeSplit32,
};

struct Bf16GdnNormGatingPlan {
    Bf16GdnNormGatingScheduleId schedule;
    Bf16GdnGatingPlan control;
    std::size_t workspace_bytes;
};

const char* bf16_gdn_gating_schedule_name(Bf16GdnGatingScheduleId schedule) noexcept;

bool bf16_gdn_gating_admits(const Bf16GdnGatingProblem& problem) noexcept;
Bf16GdnGatingPlan bf16_gdn_gating_resolve_plan(const Bf16GdnGatingProblem& problem);
Bf16GdnGatingPlan bf16_gdn_gating_resolve_candidate(Bf16GdnGatingScheduleId schedule,
                                                    const Bf16GdnGatingProblem& problem);

std::size_t bf16_gdn_gating_capacity_workspace_bytes(std::int32_t heads, std::int32_t input_rows,
                                                     std::int32_t min_cols, std::int32_t max_cols);
const char* bf16_gdn_norm_gating_schedule_name(Bf16GdnNormGatingScheduleId schedule) noexcept;
Bf16GdnNormGatingPlan bf16_gdn_norm_gating_resolve_plan(const Bf16GdnGatingProblem& problem);
std::size_t bf16_gdn_norm_gating_capacity_workspace_bytes(std::int32_t heads,
                                                          std::int32_t input_rows,
                                                          std::int32_t min_cols,
                                                          std::int32_t max_cols);

void bf16_gdn_gating_execute_plan(const Bf16GdnGatingPlan& plan, const Tensor& x,
                                  const Weight& a_weight, const Weight& b_weight,
                                  const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws,
                                  Tensor& g, Tensor& beta, cudaStream_t stream);
void bf16_gdn_gating_execute_candidate(Bf16GdnGatingScheduleId schedule, const Tensor& x,
                                       const Weight& a_weight, const Weight& b_weight,
                                       const Tensor& A_log, const Tensor& dt_bias,
                                       WorkspaceArena& ws, Tensor& g, Tensor& beta,
                                       cudaStream_t stream);
void bf16_gdn_gating_dispatch(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                              const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws,
                              Tensor& g, Tensor& beta, cudaStream_t stream);
void bf16_gdn_norm_gating_dispatch(const Tensor& x, const Tensor& norm_weight, float eps, Tensor& h,
                                   const Weight& a_weight, const Weight& b_weight,
                                   const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws,
                                   Tensor& g, Tensor& beta, cudaStream_t stream);

// The LoRA form's sites in group order: a and b, 48 rows each, each with its own A and shrink.
inline constexpr std::array<LoraExpandSiteSpec, 2> kBf16GdnGatingLoraSites{{{48, 0}, {48, 1}}};

// The unfused 32-head, 2048-row control projection's LoRA form (Qwen4-35B-A3B): a and b, 32 rows
// each over the BF16 input x, each with its own A and shrink.
inline constexpr std::array<LoraExpandSiteSpec, 2> kBf16GdnGating35LoraSites{{{32, 0}, {32, 1}}};

std::size_t bf16_gdn_gating_lora_capacity_workspace_bytes(std::int32_t heads,
                                                          std::int32_t input_rows,
                                                          std::int32_t lora_rank,
                                                          std::int32_t min_cols,
                                                          std::int32_t max_cols);
// The resolved 32-head route with a validated group that has an active site: the shrink reads x
// and the route adds the correction to the FP32 projections before the activations.
void bf16_gdn_gating_lora_dispatch(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                                   const LoraGroup& group, const Tensor& adapter_index,
                                   const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws,
                                   Tensor& g, Tensor& beta, cudaStream_t stream);

std::size_t bf16_gdn_norm_gating_lora_capacity_workspace_bytes(std::int32_t heads,
                                                               std::int32_t input_rows,
                                                               std::int32_t lora_rank,
                                                               std::int32_t min_cols,
                                                               std::int32_t max_cols);
// The 27B composed route with a validated group that has an active site: the RMSNorm stores h, the
// shrink reads it, and the resolved control route adds the correction before the activations.
void bf16_gdn_norm_gating_lora_dispatch(const Tensor& x, const Tensor& norm_weight, float eps,
                                        Tensor& h, const Weight& a_weight, const Weight& b_weight,
                                        const LoraGroup& group, const Tensor& adapter_index,
                                        const Tensor& A_log, const Tensor& dt_bias,
                                        WorkspaceArena& ws, Tensor& g, Tensor& beta,
                                        cudaStream_t stream);

} // namespace ninfer::ops::detail
