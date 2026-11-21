#include "ops/launcher/block_context.h"
#include "ops/kernel/block_context.cuh"
#include "core/device.h"

namespace ninfer::ops::detail {
void block_context_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& lengths,
                          const Tensor& selectors, BlockContextPlanes planes, int w, int b, int n,
                          float* tmp, Tensor& out, cudaStream_t stream) {
    using namespace block_context;
    Cache c{static_cast<const Bf*>(planes.k), static_cast<const Bf*>(planes.v), planes.pages,
            planes.stride};
    partial<<<dim3(24 * w * b, n), 256, 0, stream>>>(
        static_cast<Bf*>(q.data), static_cast<Bf*>(k.data), static_cast<Bf*>(v.data),
        static_cast<int*>(lengths.data), static_cast<int*>(selectors.data), c, w, tmp,
        static_cast<Bf*>(out.data));
    CUDA_CHECK(cudaGetLastError());
    if (tmp) {
        reduce<<<24 * w * b, 128, 0, stream>>>(tmp, n, static_cast<Bf*>(out.data));
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ninfer::ops::detail
