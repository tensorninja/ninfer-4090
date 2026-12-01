#include "ops/common/int8_proj_launch.h"

#include "ops/common/act_quant_g64.h"
#include "ops/common/int8_rowsplit_gemm.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// Every schedule evaluates the kernel's one defined value bit for bit (int8_rowsplit_gemm.cuh), so
// the tile is chosen per token slice by its width alone and a token's output never depends on the
// width of the call or the column it occupies. The narrow tiles put enough CTAs on the machine to
// stream the weights at small T, as in q5_linear_add_int8.cu: cold L2 on RTX 4090 / sm_89, the
// attention pair takes 74 instead of 177 us at T = 1 and 99 instead of 184 at T = 128. Past
// T = 384 both codecs take four 128-token x 32-row warp tiles, two CTAs per SM (measured at the
// attention and GDN job sets, T = 1024 and 2048, GEMM only): each lifted weight register feeds
// eight token tiles, which keeps the Q5 high-plane lift off the critical path (Q5 +14-17% over
// eight 32 x 64 warp tiles, Q4 +3-4% over four 64 x 64).
template <Int8GemmCodec Codec>
using C32 =
    Int8RowSplitGemmSchedule<Codec, 1, 2, 2, 2, 8, 8, Int8ScaleLoad::Single, L2Prefetch::B256>;
template <Int8GemmCodec Codec>
using C64 =
    Int8RowSplitGemmSchedule<Codec, 2, 2, 2, 4, 6, 4, Int8ScaleLoad::Single, L2Prefetch::B256>;
template <Int8GemmCodec Codec>
using C128R64 =
    Int8RowSplitGemmSchedule<Codec, 2, 2, 4, 4, 4, 2, Int8ScaleLoad::Single, L2Prefetch::B256>;
template <Int8GemmCodec Codec>
using C128R128 =
    Int8RowSplitGemmSchedule<Codec, 1, 4, 8, 4, 3, 2, Int8ScaleLoad::Single, L2Prefetch::B256>;

// Every job of one codec runs in one grid, so the narrow key/value ranges share waves with the
// wide ones instead of leaving most of the machine idle in a launch of their own. A codec whose
// jobs carry no active LoRA site takes the uncorrected epilogue.
template <class Cfg>
void launch_codec(const Int8ProjJob* jobs, int job_count, bool q5, std::int32_t offset,
                  const Int8ProjWorkspace& scratch, std::int32_t count, std::int32_t padded_k,
                  const LoraExpand* lora, cudaStream_t stream) {
    Int8GemmArgs args;
    args.xq       = scratch.codes;
    args.xs       = scratch.scales;
    args.cols     = count;
    args.padded_k = padded_k;
    bool corrected = false;
    for (int i = 0; i < job_count; ++i) {
        if (jobs[i].q5 != q5) { continue; }
        const Int8ProjJob& job = jobs[i];
        const bool active =
            lora != nullptr && job.lora_site >= 0 && lora->sites[job.lora_site].b != nullptr;
        args.jobs[args.job_count++] = Int8GemmJob{
            job.codes,
            job.high,
            job.scales,
            job.out + static_cast<std::int64_t>(offset) * job.out_row_stride,
            job.rows,
            job.out_row_stride,
            0,
            active ? job.lora_site : -1,
            job.lora_row,
        };
        corrected = corrected || active;
    }
    if (args.job_count == 0) { return; }
    if (corrected) {
        args.lora              = *lora;
        args.lora.token_offset = lora->token_offset + offset;
        launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::StoreLora>(args, stream);
    } else {
        launch_int8_rowsplit_gemm<Cfg, Int8GemmEpilogue::Store>(args, stream);
    }
}

template <Int8GemmCodec Codec>
void launch_codec_slice(const Int8ProjJob* jobs, int job_count, std::int32_t offset,
                        const Int8ProjWorkspace& scratch, std::int32_t count, std::int32_t padded_k,
                        const LoraExpand* lora, cudaStream_t stream) {
    constexpr bool q5 = Codec == Int8GemmCodec::Q5;
    if (count <= 32) {
        launch_codec<C32<Codec>>(jobs, job_count, q5, offset, scratch, count, padded_k, lora,
                                 stream);
    } else if (count <= 192) {
        launch_codec<C64<Codec>>(jobs, job_count, q5, offset, scratch, count, padded_k, lora,
                                 stream);
    } else if (count <= 384) {
        launch_codec<C128R64<Codec>>(jobs, job_count, q5, offset, scratch, count, padded_k, lora,
                                     stream);
    } else {
        launch_codec<C128R128<Codec>>(jobs, job_count, q5, offset, scratch, count, padded_k, lora,
                                      stream);
    }
}

} // namespace

void int8_proj_launch(const Tensor& x, const Int8ProjJob* jobs, int job_count,
                      const Int8ProjWorkspace& scratch, const LoraExpand* lora,
                      cudaStream_t stream) {
    const std::int32_t k        = x.ne[0];
    const std::int32_t padded_k = int8_act_padded_k(k);
    const std::int32_t tile     = int8_proj_token_tile(x.ne[1]);

    for (std::int32_t offset = 0; offset < x.ne[1]; offset += tile) {
        const std::int32_t count = std::min(tile, x.ne[1] - offset);
        const Tensor x_slice     = x.slice(1, offset, count);
        act_quant_g64_launch(static_cast<const __nv_bfloat16*>(x_slice.data), scratch.codes,
                             scratch.scales, k, count, padded_k, stream);
        launch_codec_slice<Int8GemmCodec::Q4>(jobs, job_count, offset, scratch, count, padded_k,
                                              lora, stream);
        launch_codec_slice<Int8GemmCodec::Q5>(jobs, job_count, offset, scratch, count, padded_k,
                                              lora, stream);
    }
}

} // namespace ninfer::ops::detail
