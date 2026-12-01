#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"

#include "ops/common/act_quant_g64.h"
#include "ops/common/int8_rowsplit_gemm.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// A CTA stages 64 gate rows and their 64 up rows, so one contraction yields both projections and
// the SiLU product pairs them in registers. Four 128-token x 32-row warp tiles measured 7% faster
// than four 64 x 64 on RTX 4090 at T = 1024 and 2048.
using Int8FoldedCfg =
    Int8RowSplitGemmSchedule<Int8GemmCodec::Q4, 1, 4, 8, 4, 3, 2, Int8ScaleLoad::Single>;

} // namespace

void q4_linear_swiglu_int8_folded_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                         const Q4LinearSwiGluInt8Workspace& scratch,
                                         const LoraExpand* lora, cudaStream_t stream) {
    const std::int32_t k        = x.ne[0];
    const std::int32_t padded_k = int8_act_padded_k(k);

    // The token loop is bounded by the workspace tile, not by the CUDA grid limit: the quantized
    // activation staging is O(tokens) and must not scale with the context length. Each tile is
    // quantized and contracted before the next reuses the same staging buffers.
    const std::int32_t tile = q4_linear_swiglu_int8_token_tile(x.ne[1]);
    for (std::int32_t offset = 0; offset < x.ne[1]; offset += tile) {
        const std::int32_t count = std::min(tile, x.ne[1] - offset);
        const Tensor x_slice     = x.slice(1, offset, count);
        Tensor out_slice         = out.slice(1, offset, count);
        act_quant_g64_launch(static_cast<const __nv_bfloat16*>(x_slice.data), scratch.codes,
                             scratch.scales, k, count, padded_k, stream);
        Int8GemmArgs args;
        args.xq        = scratch.codes;
        args.xs        = scratch.scales;
        args.cols      = count;
        args.padded_k  = padded_k;
        args.job_count = 1;
        args.jobs[0]   = Int8GemmJob{
            static_cast<const std::uint8_t*>(weight.qdata),
            nullptr,
            static_cast<const std::uint8_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(out_slice.data),
            out.ne[0],
            out.ne[0],
            0,
        };
        if (lora != nullptr) {
            args.lora              = *lora;
            args.lora.token_offset = lora->token_offset + offset;
            launch_int8_rowsplit_gemm<Int8FoldedCfg, Int8GemmEpilogue::SwiGluLora>(args, stream);
        } else {
            launch_int8_rowsplit_gemm<Int8FoldedCfg, Int8GemmEpilogue::SwiGlu>(args, stream);
        }
    }
}

} // namespace ninfer::ops::detail
