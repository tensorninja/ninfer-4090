// Implements: include/ninfer/ops/softcap.h
// Launch policy: 256-thread grid-stride launch capped at 2048 CTAs.
#include "ops/launcher/softcap.h"

#include "ops/common/math.h"
#include "ops/kernel/softcap.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>

namespace ninfer::ops::detail {

void tanh_softcap_launch(const Tensor& x, float cap, Tensor& out, cudaStream_t stream) {
    constexpr int kBlock     = 256;
    const std::int64_t n     = static_cast<std::int64_t>(x.ne[0]) * x.ne[1];
    const std::int64_t grid  = std::min<std::int64_t>(2048, div_up<std::int64_t>(n, kBlock));
    tanh_softcap_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
        static_cast<const float*>(x.data), x.nb[1] / 4, static_cast<float*>(out.data),
        out.nb[1] / 4, x.ne[0], x.ne[1], cap);
    CUDA_CHECK(cudaGetLastError());
}

// One BF16 pair per thread step. The FP32 scale multiplier / cap is applied as one product: the
// formula's FP32 rounding of float(x) * multiplier / cap is inside the tanh's criterion.
void scaled_tanh_softcap_launch(const Tensor& x, float multiplier, float cap, Tensor& out,
                                cudaStream_t stream) {
    constexpr int kBlock    = 256;
    const std::int64_t n    = x.numel();
    const std::int64_t half = n / 2;
    const float scale       = multiplier / cap;
    if (half > 0) {
        const std::int64_t grid = std::min<std::int64_t>(4096, div_up<std::int64_t>(half, kBlock));
        scaled_tanh_softcap_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(x.data), static_cast<float2*>(out.data), half, scale,
            cap);
        CUDA_CHECK(cudaGetLastError());
    }
    if ((n & 1) != 0) {
        scaled_tanh_softcap_tail_kernel<<<1, 1, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<float*>(out.data), n - 1, scale,
            cap);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail
