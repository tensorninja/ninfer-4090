#include "core/device.h"
#include "ops/kernel/relative_attention_segmented.cuh"
#include "ops/launcher/relative_attention.h"

#include <algorithm>

namespace ninfer::ops::detail {
void relative_segmented_prologue_launch(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                                        const Tensor& qs, const Tensor& rs,
                                        const RelativeSegmentedParams& p, cudaStream_t stream) {
    relative_dispatch(p.state.codec, [&]<Codec C>() {
        relative_segmented_prologue_kernel<C><<<dim3(p.columns, 8), 128, 0, stream>>>(
            static_cast<BF*>(q.data), static_cast<const BF*>(k.data),
            static_cast<const BF*>(v.data), static_cast<BF*>(r.data), qs.data, rs.data,
            qs.dtype == DType::FP32, rs.dtype == DType::FP32, p);
    });
    CUDA_CHECK(cudaGetLastError());
}

void relative_segmented_launch(const Tensor& q, const Tensor& r, const Tensor& proj,
                               const Tensor& sinks, const Tensor& gate,
                               const RelativeSegmentedParams& p, int chunk, float* scratch,
                               Tensor& out, cudaStream_t stream) {
    const bool ring = p.state.codec == Codec::Ring;
    const int top   = relative_element(p.frontier + p.columns - 1, ring, p.frontier, p.cut);
    // A ring group of one branch needs at most 35 consecutive elements (window plus 19 columns
    // and the frontier cut); groups spanning windows loop over the stride.
    const int stride = ring ? std::min(35, top -
                                               relative_element(relative_first(p.frontier, true),
                                                                true, p.frontier, p.cut) +
                                               1)
                            : top + 1;
    relative_dispatch(p.state.codec, [&]<Codec C>() {
        for (int begin = 0; begin < p.columns; begin += chunk) {
            const int count = std::min(chunk, p.columns - begin);
            relative_segmented_partial_kernel<C>
                <<<dim3((count + 19) / 20, stride, 8), 128, 0, stream>>>(
                    static_cast<const BF*>(q.data), static_cast<const BF*>(r.data),
                    static_cast<const BF*>(proj.data), p, begin, count, scratch);
            relative_segmented_merge_kernel<<<dim3(count, 24), 128, p.slots * sizeof(float),
                                              stream>>>(static_cast<const BF*>(sinks.data),
                                                        static_cast<const BF*>(gate.data), p, begin,
                                                        scratch, static_cast<BF*>(out.data));
        }
    });
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
