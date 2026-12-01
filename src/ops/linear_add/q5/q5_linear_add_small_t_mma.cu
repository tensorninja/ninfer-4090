#include "ops/linear_add/q5/q5_linear_add_kernels.h"

#include "core/device.h"
#include "ops/common/small_t_rowsplit_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <int TileCols>
void launch_tile(const Tensor& x, const Weight& w, Tensor& residual_out,
                 const SmallTMmaWorkspace& scratch, const SmallTMmaSplitK& split_k,
                 std::int32_t slices, const LoraExpand* lora, cudaStream_t stream) {
    SmallTMmaParams p;
    p.x              = static_cast<const __nv_bfloat16*>(x.data);
    p.k              = x.ne[0];
    p.cols           = x.ne[1];
    p.slices           = slices;
    p.job0.codes     = static_cast<const std::uint8_t*>(w.qdata);
    p.job0.high      = static_cast<const std::uint8_t*>(w.qhigh);
    p.job0.scales    = static_cast<const std::uint8_t*>(w.scales);
    p.job0.out0      = static_cast<__nv_bfloat16*>(residual_out.data);
    p.job0.n         = residual_out.ne[0];
    p.job0.split_row = residual_out.ne[0];
    p.job0.ld0       = residual_out.ne[0];
    p.tiles0         = residual_out.ne[0] / SmallTMmaShape::kRows;
    p.groups_per_split = split_k.groups_per_split;
    p.partials       = scratch.partials;
    p.counters       = scratch.counters;

    // Three splits of 136 (K=17408) or 48 (K=6144) stages fill one wave at two CTAs per SM;
    // three stages keep the stream saturated, and a fourth measured slower at T=16. Tiles
    // wider than 32 columns keep two CTAs on two stages; one CTA with four stages was within
    // 2% at 33..40 columns and slower on two column slices (K=17408 T=72: 188 vs 163 us).
    constexpr int kStages = TileCols <= 32 ? 3 : 2;
    if (lora != nullptr) {
        p.lora            = *lora;
        p.job0.lora_site0 = 0;
        small_t_rowsplit_mma_launch<TileCols, kStages, 2, SmallTMmaEpilogue::ResidualLora,
                                    SmallTMmaCodec::Q5>(p, p.tiles0, split_k.splits, stream);
    } else {
        small_t_rowsplit_mma_launch<TileCols, kStages, 2, SmallTMmaEpilogue::Residual,
                                    SmallTMmaCodec::Q5>(p, p.tiles0, split_k.splits, stream);
    }
}

} // namespace

void q5_linear_add_small_t_mma_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                      const SmallTMmaWorkspace& scratch, const LoraExpand* lora,
                                      cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < 1 || (w.n % SmallTMmaShape::kRows) != 0 || w.k != w.padded_shape[1] ||
        w.k != x.ne[0] || (w.k % (2 * SmallTMmaShape::kGroupK)) != 0) {
        throw std::invalid_argument("q5 linear_add small-T mma: shape outside the route");
    }
    const SmallTMmaSplitK split_k = q5_linear_add_small_t_split_k(w.k);
    if (split_k.splits > 1 && (scratch.partials == nullptr || scratch.counters == nullptr)) {
        throw std::invalid_argument("q5 linear_add small-T mma: split-K workspace missing");
    }
    const SmallTMmaColumns columns = small_t_mma_columns(cols);
    small_t_mma_dispatch_tile_cols(columns.tile_cols, [&]<int TileCols>() {
        launch_tile<TileCols>(x, w, residual_out, scratch, split_k, columns.slices, lora, stream);
    });
}

} // namespace ninfer::ops::detail
