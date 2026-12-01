#pragma once

#include "core/tensor.h"
#include "ops/common/act_quant_g64.h"
#include "ops/common/small_t_rowsplit_mma.h"
#include "ops/common/lora_expand.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Caller-owned staging for the INT8 prefill route: the group-64 quantized
// activation codes and their FP32 group scales. Both live in the Op workspace
// for the duration of one call and are never observable outside it.
struct Q4LinearSwiGluInt8Workspace {
    std::int8_t* codes = nullptr;
    float* scales      = nullptr;
};

// The quantized activation staging is O(T), so the route processes tokens in
// bounded tiles and its workspace never scales with the context length. At
// K = 5120 a tile costs 5,440 bytes per token, so the cap holds the workspace at
// about 22 MiB regardless of how large a prefill chunk the Engine forms. The
// value sits at the top of the measured efficiency curve (1.87x at T = 2048),
// so bounding it costs no throughput.
inline constexpr std::int32_t kQ4LinearSwiGluInt8MaxTokenTile = 4096;

constexpr std::int32_t q4_linear_swiglu_int8_token_tile(std::int32_t cols) noexcept {
    return cols < kQ4LinearSwiGluInt8MaxTokenTile ? cols : kQ4LinearSwiGluInt8MaxTokenTile;
}

// Every route takes an optional gate/up correction: null runs the uncorrected epilogue, otherwise
// the route adds it to the FP32 gate and up before silu(gate) * up.
// The INT8 route over every T. Its tile follows the width of each token slice; the result does not.
void q4_linear_swiglu_int8_launch(const Tensor& x, const Weight& w, Tensor& out,
                                  const Q4LinearSwiGluInt8Workspace& scratch,
                                  const LoraExpand* lora, cudaStream_t stream);

void q4_linear_swiglu_gemv_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                       const LoraExpand* lora, cudaStream_t stream);
void q4_linear_swiglu_mma_split_half_pair_r32_c128_launch(const Tensor& x, const Weight& w,
                                                          Tensor& out, const LoraExpand* lora,
                                                          cudaStream_t stream);
// Split-K of the small-T tensor-core route over the 544 32+32-row tiles.
constexpr SmallTMmaSplitK q4_linear_swiglu_small_t_split_k(std::int32_t k) noexcept {
    return small_t_mma_split_k(k, 1);
}

void q4_linear_swiglu_small_t_mma_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         const SmallTMmaWorkspace& scratch, const LoraExpand* lora,
                                         cudaStream_t stream);

} // namespace ninfer::ops::detail
