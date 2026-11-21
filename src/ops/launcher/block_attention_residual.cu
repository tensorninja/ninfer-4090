// Implements: include/ninfer/ops/block_attention_residual.h
// Launch policy: one CTA of D/8 threads per token; the source count and the norm epilogue are
// template parameters.
#include "ops/launcher/block_attention_residual.h"

#include "ops/kernel/block_attention_residual.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <bool ApplyNorm>
void launch_sources(int sources, const AttnResArgs& args, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(args.T));
    const dim3 block(static_cast<unsigned>(args.D / 8));
    switch (sources) {
    case 1: block_attention_residual_kernel<1, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 2: block_attention_residual_kernel<2, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 3: block_attention_residual_kernel<3, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 4: block_attention_residual_kernel<4, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 5: block_attention_residual_kernel<5, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 6: block_attention_residual_kernel<6, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 7: block_attention_residual_kernel<7, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    case 8: block_attention_residual_kernel<8, ApplyNorm><<<grid, block, 0, stream>>>(args); break;
    default: throw std::logic_error("block_attention_residual: unsupported source count");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void block_attention_residual_launch(const Tensor& blocks, const Tensor& last, const Tensor& addend,
                                     const Tensor& queries, std::span<const Tensor> norm_weights,
                                     float eps, float norm_eps, Tensor& out, cudaStream_t stream) {
    AttnResArgs args{};
    const int n          = blocks.data == nullptr ? 0 : blocks.ne[2];
    args.blocks          = static_cast<const __nv_bfloat16*>(blocks.data);
    args.block_stride    = n == 0 ? 0 : blocks.nb[2] / 2;
    args.last            = static_cast<const __nv_bfloat16*>(last.data);
    args.addend          = static_cast<const __nv_bfloat16*>(addend.data);
    args.queries         = static_cast<const float*>(queries.data);
    for (std::size_t j = 0; j < norm_weights.size(); ++j) {
        args.norm_weight[j] = static_cast<const __nv_bfloat16*>(norm_weights[j].data);
    }
    args.out             = out.data;
    args.out_stride      = out.nb[2] / static_cast<std::int64_t>(dtype_size(out.dtype));
    args.D               = last.ne[0];
    args.T               = last.ne[1];
    args.Q               = queries.ne[1];
    args.eps             = eps;
    args.norm_eps        = norm_eps;
    args.inv_sqrt_d      = static_cast<float>(1.0 / std::sqrt(static_cast<double>(args.D)));
    if (!norm_weights.empty()) {
        launch_sources<true>(n + 1, args, stream);
    } else {
        launch_sources<false>(n + 1, args, stream);
    }
}

} // namespace ninfer::ops::detail
