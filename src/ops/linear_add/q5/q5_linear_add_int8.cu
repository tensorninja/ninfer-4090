#include "ops/linear_add/q5/q5_linear_add_kernels.h"

#include "ops/common/act_quant_g64.h"
#include "ops/common/int8_rowsplit_gemm.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// Measured on RTX 4090 / sm_89 at T = 1024 and 2048 (GEMM only). k = 6144: four 128-token x
// 32-row warp tiles, 8% faster than eight 32 x 64. k = 17408: every CTA contracts 272 groups, so
// wave quantization dominates; 160-row tiles give 5120 / 160 = 32 row tiles, whole waves at two
// CTAs per SM, and win at the default 1024-token prefill chunk. The paired scale load keeps its
// 64 x 80 warp tile out of local memory (+5%).
using Residual128Cfg =
    Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 1, 4, 8, 4, 3, 2, Int8ScaleLoad::Single>;
using Residual160Cfg =
    Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 2, 2, 4, 10, 3, 2, Int8ScaleLoad::Paired>;

template <class Cfg>
void launch_residual(const Tensor& x, const Weight& w, Tensor& residual_out,
                     const Q5LinearAddInt8Workspace& scratch, const LoraExpand* lora,
                     cudaStream_t stream) {
    const std::int32_t k        = x.ne[0];
    const std::int32_t padded_k = int8_act_padded_k(k);

    // The token loop is bounded by the workspace tile, not by the CUDA grid limit: the quantized
    // activation staging is O(tokens) and must not scale with the context length. Each tile is
    // quantized and contracted before the next reuses the same staging buffers. The residual add
    // is in place, so the slices are disjoint and the order across tiles does not matter.
    const std::int32_t tile = q5_linear_add_int8_token_tile(x.ne[1]);
    for (std::int32_t offset = 0; offset < x.ne[1]; offset += tile) {
        const std::int32_t count = std::min(tile, x.ne[1] - offset);
        const Tensor x_slice     = x.slice(1, offset, count);
        Tensor out_slice         = residual_out.slice(1, offset, count);
        act_quant_g64_launch(static_cast<const __nv_bfloat16*>(x_slice.data), scratch.codes,
                             scratch.scales, k, count, padded_k, stream);
        Int8GemmArgs args;
        args.xq        = scratch.codes;
        args.xs        = scratch.scales;
        args.cols      = count;
        args.padded_k  = padded_k;
        args.job_count = 1;
        args.jobs[0]   = Int8GemmJob{
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.qhigh),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<__nv_bfloat16*>(out_slice.data),
            residual_out.ne[0],
            residual_out.ne[0],
            0,
        };
        if (lora != nullptr) {
            args.jobs[0].lora_site = 0;
            args.lora              = *lora;
            args.lora.token_offset = lora->token_offset + offset;
            launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::AddResidualLora>(args, stream);
        } else {
            launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::AddResidual>(args, stream);
        }
    }
}

} // namespace

void q5_linear_add_int8_t128_r128_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                         const Q5LinearAddInt8Workspace& scratch,
                                         const LoraExpand* lora, cudaStream_t stream) {
    launch_residual<Residual128Cfg>(x, w, residual_out, scratch, lora, stream);
}

void q5_linear_add_int8_t128_r160_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                         const Q5LinearAddInt8Workspace& scratch,
                                         const LoraExpand* lora, cudaStream_t stream) {
    launch_residual<Residual160Cfg>(x, w, residual_out, scratch, lora, stream);
}

} // namespace ninfer::ops::detail
