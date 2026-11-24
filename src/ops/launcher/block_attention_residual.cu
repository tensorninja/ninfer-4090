// Implements: include/ninfer/ops/block_attention_residual.h
// Launch policy: one CTA of D/8 threads per (token, read); the source-count bound is the largest
// source count of the group (7 shares the 8 instance).
#include "ops/launcher/block_attention_residual.h"

#include "ops/kernel/block_attention_residual.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail {

static_assert(kAttnResMaxReads == kBlockAttentionResidualMaxReads);

void block_attention_residual_launch(std::span<const BlockAttentionResidualRead> reads, float eps,
                                     float norm_eps, cudaStream_t stream) {
    AttnResArgs args{};
    int max_sources = 1;
    for (std::size_t i = 0; i < reads.size(); ++i) {
        const BlockAttentionResidualRead& in = reads[i];
        AttnResRead& r                       = args.read[i];
        const int n                          = in.blocks.data == nullptr ? 0 : in.blocks.ne[2];
        r.blocks                             = static_cast<const __nv_bfloat16*>(in.blocks.data);
        r.block_stride                       = n == 0 ? 0 : in.blocks.nb[2] / 2;
        r.last                               = static_cast<const __nv_bfloat16*>(in.last.data);
        r.addend                             = static_cast<const __nv_bfloat16*>(in.addend.data);
        r.queries                            = static_cast<const float*>(in.queries.data);
        for (std::size_t j = 0; j < in.norm_weights.size(); ++j) {
            r.norm_weight[j] = static_cast<const __nv_bfloat16*>(in.norm_weights[j].data);
        }
        r.out        = in.out.data;
        r.out_stride = in.out.nb[2] / static_cast<std::int64_t>(dtype_size(in.out.dtype));
        r.S          = n + 1;
        r.Q          = in.queries.ne[1];
        max_sources  = std::max(max_sources, n + 1);
    }
    args.D          = reads[0].last.ne[0];
    args.eps        = eps;
    args.norm_eps   = norm_eps;
    args.inv_sqrt_d = static_cast<float>(1.0 / std::sqrt(static_cast<double>(args.D)));

    const dim3 grid(static_cast<unsigned>(reads[0].last.ne[1]),
                    static_cast<unsigned>(reads.size()));
    const dim3 block(static_cast<unsigned>(args.D / 8));
    switch (max_sources) {
    case 1:
    case 2:
        block_attention_residual_kernel<2><<<grid, block, 0, stream>>>(args);
        break;
    case 3:
        block_attention_residual_kernel<3><<<grid, block, 0, stream>>>(args);
        break;
    case 4:
        block_attention_residual_kernel<4><<<grid, block, 0, stream>>>(args);
        break;
    case 5:
        block_attention_residual_kernel<5><<<grid, block, 0, stream>>>(args);
        break;
    case 6:
        block_attention_residual_kernel<6><<<grid, block, 0, stream>>>(args);
        break;
    case 7:
    case 8:
        block_attention_residual_kernel<8><<<grid, block, 0, stream>>>(args);
        break;
    default:
        throw std::logic_error("block_attention_residual: unsupported source count");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
