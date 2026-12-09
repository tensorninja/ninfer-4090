#pragma once

// The shared expert's LoRA form inside SparseMoe. The gate and up corrections land on the shared
// gate/up FP32 sums before SwiGLU, from a shrink of x computed before the routed work begins. The
// down correction lands on the shared down FP32 sum before the sigmoid shared gate scales it, from
// a shrink of the route's own shared activation (FP32 in the decode and small-T routes, BF16 in the
// grouped prefill route) that runs between the shared SwiGLU and the shared down projection. Routed
// experts, the router and the epilogue are untouched.

#include "ops/common/lora_expand.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>

namespace ninfer::ops::detail {

// Registered sites of the shared expert's gate/up and down LoRA groups.
inline constexpr std::array<LoraExpandSiteSpec, 2> kSparseMoeSharedGateUpLoraSites{{
    {512, 0},
    {512, 1},
}};
inline constexpr std::array<LoraExpandSiteSpec, 1> kSparseMoeSharedDownLoraSites{{{2048, 0}}};

struct SparseMoeSharedCorrection {
    // Sites 0 (gate) and 1 (up) over x; meaningful only when gate_up_active.
    LoraExpand gate_up;
    // Site 0 over the shared activation; its shrink plane is written by
    // sparse_moe_shared_down_shrink_launch. Meaningful only when down_active.
    LoraExpand down;
    // The down site's A plane for adapter 0, row-major [stored_rank, 512], and the elements
    // from one adapter's plane to the next.
    const __nv_bfloat16* down_a = nullptr;
    std::int64_t down_a_stride  = 0;
    bool gate_up_active         = false;
    bool down_active            = false;

    // The same corrections for a launch whose column 0 is call token `token_offset`.
    [[nodiscard]] SparseMoeSharedCorrection at(std::int32_t token_offset) const noexcept {
        SparseMoeSharedCorrection out  = *this;
        out.gate_up.token_offset = token_offset;
        out.down.token_offset    = token_offset;
        return out;
    }
};

// Which device-side prefill route a down shrink serves. The adaptive prefill band decides on the
// device whether the small-T kernels (negative route-job count) or the grouped kernels run.
enum class SparseMoeShrinkRoute : std::uint8_t {
    Always,
    AdaptiveSmallT,
    AdaptiveGrouped,
};

// Writes the down site's FP32 shrink for `tokens` launch columns from the shared activation:
// column t reads activation[t * token_stride + k], k in [0,512). Columns whose selector is negative
// are skipped. `route_job_count` is read only for the two adaptive routes.
void sparse_moe_shared_down_shrink_launch(const SparseMoeSharedCorrection& lora, const float* activation,
                                          std::int64_t token_stride, std::int32_t tokens,
                                          SparseMoeShrinkRoute route, const int* route_job_count,
                                          cudaStream_t stream);
void sparse_moe_shared_down_shrink_launch(const SparseMoeSharedCorrection& lora,
                                          const __nv_bfloat16* activation,
                                          std::int64_t token_stride, std::int32_t tokens,
                                          SparseMoeShrinkRoute route, const int* route_job_count,
                                          cudaStream_t stream);

} // namespace ninfer::ops::detail
