#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"

#include "core/device.h"
#include "ops/common/small_t_rowsplit_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// A tile is 32 gate rows and their 32 up rows; the tile epilogue finishes silu(gate) * up,
// so the route never materializes the gate/up projections.
template <int TileCols>
void launch_tile(const Tensor& x, const Weight& w, Tensor& out, const SmallTMmaWorkspace& scratch,
                 const SmallTMmaSplitK& split_k, std::int32_t slices, const LoraExpand* lora,
                 cudaStream_t stream) {
    SmallTMmaParams p;
    p.x              = static_cast<const __nv_bfloat16*>(x.data);
    p.k              = x.ne[0];
    p.cols           = x.ne[1];
    p.slices           = slices;
    p.job0.codes     = static_cast<const std::uint8_t*>(w.qdata);
    p.job0.scales    = static_cast<const std::uint8_t*>(w.scales);
    p.job0.out0      = static_cast<__nv_bfloat16*>(out.data);
    p.job0.n         = w.n;
    p.job0.split_row = w.n;
    p.job0.ld0       = out.ne[0];
    p.tiles0         = out.ne[0] / (SmallTMmaShape::kRows / 2);
    p.groups_per_split = split_k.groups_per_split;
    p.partials       = scratch.partials;
    p.counters       = scratch.counters;

    // 544 tiles of 40 stages: a fourth stage covers the per-tile pipeline ramp, and at eight
    // columns a third resident CTA measured faster still (150.7 vs 155.6 us at T=4). Three
    // stages still fit two CTAs at 40 columns (181 vs 205 us with two stages at T=33); wider
    // tiles keep two CTAs on two stages, which beat three or four stages at one CTA per SM
    // (T=64: 235 vs 274/278 us).
    constexpr int kStages    = TileCols <= 24 ? 4 : (TileCols <= 40 ? 3 : 2);
    constexpr int kMinBlocks = TileCols == 8 ? 3 : 2;
    if (lora != nullptr) {
        p.lora = *lora;
        small_t_rowsplit_mma_launch<TileCols, kStages, kMinBlocks, SmallTMmaEpilogue::SwiGluLora,
                                    SmallTMmaCodec::Q4>(p, p.tiles0, split_k.splits, stream);
        return;
    }
    small_t_rowsplit_mma_launch<TileCols, kStages, kMinBlocks, SmallTMmaEpilogue::SwiGlu,
                                SmallTMmaCodec::Q4>(p, p.tiles0, split_k.splits, stream);
}

} // namespace

void q4_linear_swiglu_small_t_mma_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         const SmallTMmaWorkspace& scratch, const LoraExpand* lora,
                                         cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < 1 || w.n != 2 * out.ne[0] || (out.ne[0] % (SmallTMmaShape::kRows / 2)) != 0 ||
        w.k != w.padded_shape[1] || w.k != x.ne[0] || (w.k % (2 * SmallTMmaShape::kGroupK)) != 0) {
        throw std::invalid_argument("q4 linear_swiglu small-T mma: shape outside the route");
    }
    const SmallTMmaSplitK split_k = q4_linear_swiglu_small_t_split_k(w.k);
    if (split_k.splits > 1 && (scratch.partials == nullptr || scratch.counters == nullptr)) {
        throw std::invalid_argument("q4 linear_swiglu small-T mma: split-K workspace missing");
    }
    const SmallTMmaColumns columns = small_t_mma_columns(cols);
    small_t_mma_dispatch_tile_cols(columns.tile_cols, [&]<int TileCols>() {
        launch_tile<TileCols>(x, w, out, scratch, split_k, columns.slices, lora, stream);
    });
}

} // namespace ninfer::ops::detail
