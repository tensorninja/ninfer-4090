#pragma once

// ninfer::ops::detail - private launch interface of the gated residual Op family.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Calls with T <= kSplitMaxTokens take the one-launch split route, which hands over through
// kSyncPerChunk counters of the persistent sync workspace per 32-token chunk. Above it the
// two-launch full route (three with a K-split down stage) is faster.
inline constexpr std::int32_t kSplitMaxTokens = 32;
inline constexpr std::int32_t kSyncPerChunk   = 20;
inline constexpr std::int32_t kSyncInts       = kSplitMaxTokens / 32 * kSyncPerChunk;

// Where the read's residual r comes from, and whether r is written to residual_out.
enum class GatedResidualSource : std::uint8_t {
    Residual, // r = h, nothing written
    Combine,  // r = BF16(h + w_prev (x) y), written to residual_out
    Expand,   // r = e repeated over the streams, written to residual_out
};

struct GatedResidualParams {
    const __nv_bfloat16* h      = nullptr; // [HS,T], or e [H,T] for Expand
    const __nv_bfloat16* y      = nullptr; // Combine: [H,T]
    const float* w_prev         = nullptr; // Combine: [S,T]
    const __nv_bfloat16* norm   = nullptr; // [HS]
    const std::uint8_t* down_codes  = nullptr;
    const std::uint8_t* down_scales = nullptr;
    const std::uint8_t* up_codes    = nullptr;
    const std::uint8_t* up_scales   = nullptr;
    const __nv_bfloat16* inject = nullptr; // [S][HS] or null
    float eps                   = 0.0F;
    std::int32_t T              = 0;
    __nv_bfloat16* h_out        = nullptr; // Combine/Expand
    __nv_bfloat16* x            = nullptr; // [H,T]
    float* w_out                = nullptr; // [S,T] when inject
    // Workspace views.
    __nv_bfloat16* u = nullptr; // [T][R] silu(a/S)
    float* inv       = nullptr; // [T][S]
    float* part      = nullptr; // split route: [slices][T][R+S]
    float* sumsq     = nullptr; // split route: [row blocks][slices][T]
    int* sync        = nullptr; // split route: persistent counters, zero on entry and return
};

struct GatedResidualWorkspaceLayout {
    std::size_t u_offset, inv_offset, part_offset, sumsq_offset, bytes;
};

// The workspace layout of one call with T tokens, from a 256-byte-aligned base.
GatedResidualWorkspaceLayout gated_residual_workspace_layout(std::int32_t tokens);

void gated_residual_launch(const GatedResidualParams& params, GatedResidualSource source,
                           cudaStream_t stream);

void gated_residual_combine_launch(const __nv_bfloat16* h, const __nv_bfloat16* y,
                                   const float* w_prev, __nv_bfloat16* h_out, std::int32_t tokens,
                                   cudaStream_t stream);

} // namespace ninfer::ops::detail
