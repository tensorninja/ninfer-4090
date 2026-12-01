#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/rowsplit_grouped_mma.cuh"
#include "ops/common/token_slices.h"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using GdnSchedule = GemmCfg<64, 128, 64, 64, 16, 2, 1, false, true, true>;

RowSplitGroupedMmaJob make_job(const Weight& weight, std::int32_t weight_row_offset,
                               std::int32_t rows, Tensor& out, std::int32_t output_row_offset,
                               std::int32_t lora_site, std::int32_t lora_row,
                               const LoraExpand* lora) {
    const std::int64_t groups = weight.padded_shape[1] / weight.group;
    const auto* codes         = static_cast<const std::uint8_t*>(weight.qdata) +
                        static_cast<std::int64_t>(weight_row_offset) * groups * 32;
    const auto* high   = weight.qtype == QType::Q5G64_F16S
                             ? static_cast<const std::uint8_t*>(weight.qhigh) +
                                 static_cast<std::int64_t>(weight_row_offset) * groups * 8
                             : nullptr;
    const auto* scales = static_cast<const std::uint8_t*>(weight.scales) +
                         static_cast<std::int64_t>(weight_row_offset) * groups * 2;
    return RowSplitGroupedMmaJob{
        codes,
        high,
        scales,
        static_cast<__nv_bfloat16*>(out.data),
        rows,
        out.ne[0],
        output_row_offset,
        weight.qtype == QType::Q5G64_F16S,
        lora != nullptr && lora->sites[lora_site].b != nullptr ? lora_site : -1,
        lora_row,
    };
}

template <bool Lora>
void launch_kernel(bool full, dim3 grid, const Tensor& x, const RowSplitGroupedMmaJob& qk,
                   const RowSplitGroupedMmaJob& value, const RowSplitGroupedMmaJob& output_gate,
                   const LoraExpand& lora, cudaStream_t stream) {
    using Schedule = GdnSchedule;
    RowSplitGroupedMmaJob empty{};
    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    if (full) {
        rowsplit_grouped_mma_kernel<Schedule, true, RowSplitGroupedMmaCodec::Mixed, 4, Lora>
            <<<grid, Schedule::THREADS, 0, stream>>>(xp, qk, value, output_gate, empty, x.ne[0],
                                                     x.ne[1], x.ne[0], lora);
    } else {
        rowsplit_grouped_mma_kernel<Schedule, false, RowSplitGroupedMmaCodec::Mixed, 4, Lora>
            <<<grid, Schedule::THREADS, 0, stream>>>(xp, qk, value, output_gate, empty, x.ne[0],
                                                     x.ne[1], x.ne[0], lora);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_slice(bool full, const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                  Tensor& qkv, Tensor& z, const LoraExpand* lora, cudaStream_t stream) {
    constexpr std::int32_t kValueRows = 6144;
    using Schedule                    = GdnSchedule;
    const std::int32_t qk_rows        = qk_weight.n;
    const RowSplitGroupedMmaJob qk =
        make_job(qk_weight, 0, qk_rows, qkv, 0, kGdnInputLoraChannels, 0, lora);
    const RowSplitGroupedMmaJob value =
        make_job(value_z_weight, 0, kValueRows, qkv, qk_rows, kGdnInputLoraChannels, qk_rows, lora);
    const RowSplitGroupedMmaJob output_gate =
        make_job(value_z_weight, kValueRows, kValueRows, z, 0, kGdnInputLoraZ, 0, lora);
    const int tiles = div_up(qk.n, Schedule::BM) + div_up(value.n, Schedule::BM) +
                      div_up(output_gate.n, Schedule::BM);
    const dim3 grid(static_cast<unsigned>(tiles),
                    static_cast<unsigned>(div_up(x.ne[1], Schedule::BN)));
    // A slice with no active site takes the uncorrected kernel.
    if (qk.lora_site < 0 && value.lora_site < 0 && output_gate.lora_site < 0) {
        launch_kernel<false>(full, grid, x, qk, value, output_gate, LoraExpand{}, stream);
    } else {
        launch_kernel<true>(full, grid, x, qk, value, output_gate, *lora, stream);
    }
}

} // namespace

void q4_q5_gdn_input_grouped_mma_launch(const Tensor& x, const Weight& qk_weight,
                                        const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                                        const LoraExpand* lora, cudaStream_t stream) {
    constexpr std::int32_t kTileCols = 128;
    const bool full                  = (x.ne[1] % kTileCols) == 0;
    for_each_token_slice(x.ne[1], kTileCols, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor qkv_slice     = qkv.slice(1, offset, count);
        Tensor z_slice       = z.slice(1, offset, count);
        LoraExpand slice_lora;
        if (lora != nullptr) {
            slice_lora              = *lora;
            slice_lora.token_offset = lora->token_offset + offset;
        }
        launch_slice(full, x_slice, qk_weight, value_z_weight, qkv_slice, z_slice,
                     lora != nullptr ? &slice_lora : nullptr, stream);
    });
}

} // namespace ninfer::ops::detail
