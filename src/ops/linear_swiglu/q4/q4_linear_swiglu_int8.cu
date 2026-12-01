#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"

#include "ops/common/act_quant_g64.h"
#include "ops/common/int8_rowsplit_gemm.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// Every schedule evaluates the kernel's one defined value bit for bit (int8_rowsplit_gemm.cuh), so
// the tile is chosen per token slice by its width alone and a token's output never depends on the
// width of the call or the column it occupies. A CTA stages its gate rows with the matching up
// rows, so one contraction yields both projections and the SiLU product pairs them in registers.
//
// At small T the contraction streams weights, and the narrow tiles put more CTAs on the machine:
// cold L2 on RTX 4090 / sm_89, 148 vs 189 us at T = 1, 175 vs 202 at T = 64 and 194 vs 207 at
// T = 128 against the 128-token tiles. Past T = 128, four 128-token x 32-row warp tiles measured 7%
// faster than four 64 x 64 at T = 1024 and 2048.
using FoldedC32  = Int8RowSplitGemmSchedule<Int8GemmCodec::Q4, 1, 4, 2, 2, 6, 4,
                                            Int8ScaleLoad::Single, L2Prefetch::B256>;
using FoldedC64  = Int8RowSplitGemmSchedule<Int8GemmCodec::Q4, 2, 2, 2, 4, 6, 4,
                                            Int8ScaleLoad::Single, L2Prefetch::B256>;
using FoldedC128 = Int8RowSplitGemmSchedule<Int8GemmCodec::Q4, 1, 4, 8, 4, 3, 2,
                                            Int8ScaleLoad::Single, L2Prefetch::B256>;

template <class Cfg>
void launch_schedule(const Int8GemmArgs& args, bool corrected, cudaStream_t stream) {
    if (corrected) {
        launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::SwiGluLora>(args, stream);
    } else {
        launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::SwiGlu>(args, stream);
    }
}

void launch_slice(const Int8GemmArgs& args, bool corrected, cudaStream_t stream) {
    if (args.cols <= 32) {
        launch_schedule<FoldedC32>(args, corrected, stream);
    } else if (args.cols <= 128) {
        launch_schedule<FoldedC64>(args, corrected, stream);
    } else {
        launch_schedule<FoldedC128>(args, corrected, stream);
    }
}

} // namespace

void q4_linear_swiglu_int8_launch(const Tensor& x, const Weight& weight, Tensor& out,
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
        }
        launch_slice(args, lora != nullptr, stream);
    }
}

} // namespace ninfer::ops::detail
