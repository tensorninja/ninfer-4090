// Implements: include/ninfer/ops/block_dynamic_conv.h
// Launch policy: one 256-thread CTA per column.
#include "ops/launcher/block_dynamic_conv.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/block_dynamic_conv.cuh"

namespace ninfer::ops::detail {

void block_dynamic_conv_launch(const Tensor& x, const Tensor& coefficients, const Tensor& base,
                               std::int32_t block, bool accumulate, Tensor& out,
                               cudaStream_t stream) {
    block_dynamic_conv_kernel<<<static_cast<unsigned>(x.ne[1]), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(coefficients.data), coefficients.nb[1] / 2,
        static_cast<const __nv_bfloat16*>(base.data), x.ne[0], block, accumulate,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
