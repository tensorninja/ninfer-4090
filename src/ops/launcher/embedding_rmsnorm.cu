// Implements: include/ninfer/ops/embedding_rmsnorm.h
// Launch policy: one CTA of D/8 threads per token.
#include "ops/launcher/embedding_rmsnorm.h"

#include "ops/kernel/embedding_rmsnorm.cuh"
#include "core/device.h" // CUDA_CHECK

namespace ninfer::ops::detail {

void embedding_rmsnorm_launch(const Tensor& ids, const Tensor& table, const Tensor& weight,
                              float eps, Tensor& out, cudaStream_t stream) {
    const std::int32_t D = table.ne[0];
    embedding_rmsnorm_kernel<<<static_cast<unsigned>(ids.ne[0]), static_cast<unsigned>(D / 8), 0,
                               stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const __nv_bfloat16*>(table.data),
        static_cast<const __nv_bfloat16*>(weight.data), eps, static_cast<__nv_bfloat16*>(out.data),
        D);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
