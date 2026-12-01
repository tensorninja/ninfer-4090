#include "ops/linear_add/q5/q5_linear_add_kernels.h"

#include "ops/common/act_quant_g64.h"
#include "ops/common/int8_rowsplit_gemm.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// Every schedule evaluates the kernel's one defined value bit for bit (int8_rowsplit_gemm.cuh), so
// the tile is chosen per token slice by its width alone and a token's output never depends on the
// width of the call or the column it occupies.
//
// Below about 128 tokens the contraction streams weights, and the narrow tiles put enough CTAs on
// the machine to do it; up to 384 they still win because 128-token tiles leave SMs idle. Measured
// on RTX 4090 / sm_89, cold L2, against the 128-token tiles below: k = 6144 38 vs 84 us at T = 1,
// 46 vs 95 at T = 64, 83 vs 98 at T = 256; k = 17408 99 vs 215 us at T = 1, 110 vs 225 at T = 64,
// 213 vs 237 at T = 256.
using ResidualC32     = Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 1, 2, 2, 2, 8, 8,
                                                 Int8ScaleLoad::Single, L2Prefetch::B256>;
using ResidualC64     = Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 2, 2, 2, 4, 6, 4,
                                                 Int8ScaleLoad::Single, L2Prefetch::B256>;
using ResidualC128R64 = Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 2, 2, 4, 4, 4, 2,
                                                 Int8ScaleLoad::Single, L2Prefetch::B256>;
// Past T = 384 the contraction is compute bound. Measured at T = 1024 and 2048 (GEMM only).
// k = 6144: four 128-token x 32-row warp tiles, 8% faster than eight 32 x 64. k = 17408: every CTA
// contracts 272 groups, so wave quantization dominates; 160-row tiles give 5120 / 160 = 32 row
// tiles, whole waves at two CTAs per SM, and win at the default 1024-token prefill chunk. The
// paired scale load keeps its 64 x 80 warp tile out of local memory (+5%).
using ResidualC128R128 = Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 1, 4, 8, 4, 3, 2,
                                                  Int8ScaleLoad::Single, L2Prefetch::B256>;
using ResidualC128R160 = Int8RowSplitGemmSchedule<Int8GemmCodec::Q5, 2, 2, 4, 10, 3, 2,
                                                  Int8ScaleLoad::Paired, L2Prefetch::B256>;

template <class Cfg>
void launch_schedule(const Int8GemmArgs& args, bool corrected, cudaStream_t stream) {
    if (corrected) {
        launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::AddResidualLora>(args, stream);
    } else {
        launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::AddResidual>(args, stream);
    }
}

void launch_slice(const Int8GemmArgs& args, std::int32_t k, bool corrected, cudaStream_t stream) {
    if (args.cols <= 32) {
        launch_schedule<ResidualC32>(args, corrected, stream);
    } else if (args.cols <= 192) {
        launch_schedule<ResidualC64>(args, corrected, stream);
    } else if (args.cols <= 384) {
        launch_schedule<ResidualC128R64>(args, corrected, stream);
    } else if (k == 6144) {
        launch_schedule<ResidualC128R128>(args, corrected, stream);
    } else {
        launch_schedule<ResidualC128R160>(args, corrected, stream);
    }
}

} // namespace

void q5_linear_add_int8_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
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
        }
        launch_slice(args, k, lora != nullptr, stream);
    }
}

} // namespace ninfer::ops::detail
