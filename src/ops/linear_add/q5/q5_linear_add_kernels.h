#pragma once

#include "core/tensor.h"
#include "ops/common/act_quant_g64.h"
#include "ops/common/small_t_rowsplit_mma.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Split-K of the small-T tensor-core route: 5120 rows give 80 64-row tiles, so K is split
// three ways to fill the machine at two CTAs per SM in one wave.
constexpr SmallTMmaSplitK q5_linear_add_small_t_split_k(std::int32_t k) noexcept {
    return small_t_mma_split_k(k, 3);
}

void q5_linear_add_small_t_mma_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                      const SmallTMmaWorkspace& scratch, cudaStream_t stream);

// Caller-owned staging for the INT8 prefill route: the group-64 quantized
// activation codes and their FP32 group scales. Both live in the Op workspace
// for the duration of one call and are never observable outside it.
struct Q5LinearAddInt8Workspace {
    std::int8_t* codes = nullptr;
    float* scales      = nullptr;
};

// The quantized activation staging is O(T), so the route processes tokens in
// bounded tiles and its workspace never scales with the context length. The cap
// sits at the flat top of the measured efficiency curve, so bounding it costs no
// throughput. At K = 17408 a tile costs 17,536 bytes per token, holding the
// workspace at about 69 MiB regardless of the prefill chunk the Engine forms.
inline constexpr std::int32_t kQ5LinearAddInt8MaxTokenTile = 4096;

constexpr std::int32_t q5_linear_add_int8_token_tile(std::int32_t cols) noexcept {
    return cols < kQ5LinearAddInt8MaxTokenTile ? cols : kQ5LinearAddInt8MaxTokenTile;
}

// INT8 prefill residual routes: 128-token x 128-row tiles (k = 6144) and 128-token x 160-row
// tiles (k = 17408, where 5120 / 160 row tiles fill whole waves).
void q5_linear_add_int8_t128_r128_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                         const Q5LinearAddInt8Workspace& scratch,
                                         cudaStream_t stream);
void q5_linear_add_int8_t128_r160_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                         const Q5LinearAddInt8Workspace& scratch,
                                         cudaStream_t stream);

void q5_linear_add_gemv_residual_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                        cudaStream_t stream);
void q5_linear_add_mma_r64_c24_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                      cudaStream_t stream);
void q5_linear_add_mma_r64_c64_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                      cudaStream_t stream);
void q5_linear_add_mma_r64_c128_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                       cudaStream_t stream);

} // namespace ninfer::ops::detail
