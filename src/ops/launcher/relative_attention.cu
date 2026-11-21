#include "ops/launcher/relative_attention.h"
#include "core/device.h"
#include "ops/kernel/relative_attention_column.cuh"
#include <algorithm>

namespace ninfer::ops::detail {
namespace {
template <class Body>
void dispatch(Codec c, Body body) {
    switch (c) {
    case Codec::Ring:
        return body.template operator()<Codec::Ring>();
    case Codec::Bf16:
        return body.template operator()<Codec::Bf16>();
    case Codec::I8:
        return body.template operator()<Codec::I8>();
    case Codec::R8:
        return body.template operator()<Codec::R8>();
    case Codec::R4:
        return body.template operator()<Codec::R4>();
    case Codec::E8:
        return body.template operator()<Codec::E8>();
    }
}
} // namespace

void relative_prologue_launch(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                              const Tensor& qs, const Tensor& rs, RelativeParams p,
                              cudaStream_t stream) {
    // Serialize consecutive revolutions of the ring; within a revolution every store is distinct.
    int n = p.codec == Codec::Ring ? 1032 : p.width;
    dispatch(p.codec, [&]<Codec C>() {
        for (int i = 0; i < p.width; i += n)
            relative_prologue_kernel<C>
                <<<dim3(std::min(n, p.width - i), 8, p.batch), 128, 0, stream>>>(
                    static_cast<BF*>(q.data), static_cast<const BF*>(k.data),
                    static_cast<const BF*>(v.data), static_cast<BF*>(r.data), qs.data, rs.data,
                    qs.dtype == DType::FP32, rs.dtype == DType::FP32, p, i);
    });
    CUDA_CHECK(cudaGetLastError());
}

void relative_attention_launch(const Tensor& q, const Tensor& r, const Tensor& proj,
                               const Tensor& sinks, const Tensor& gate, RelativeParams p,
                               RelativePlan plan, float* scratch, Tensor& out,
                               cudaStream_t stream) {
    dispatch(p.codec, [&]<Codec C>() {
        for (int i = 0; i < p.width; i += plan.columns) {
            int n = std::min(plan.columns, p.width - i);
            if (p.width == 1)
                relative_column_kernel<C><<<dim3(8, plan.splits, p.batch), 128, 0, stream>>>(
                    static_cast<const BF*>(q.data), static_cast<const BF*>(r.data),
                    static_cast<const BF*>(proj.data), p, plan, scratch);
            else
                relative_partial_kernel<C>
                    <<<dim3(plan.splits, 8 * p.batch, (n + 19) / 20), 128, 0, stream>>>(
                        static_cast<const BF*>(q.data), static_cast<const BF*>(r.data),
                        static_cast<const BF*>(proj.data), p, plan, i, n, scratch);
            relative_merge_kernel<<<dim3(n, 24, p.batch), 128, plan.splits * sizeof(float),
                                    stream>>>(static_cast<const BF*>(sinks.data),
                                              static_cast<const BF*>(gate.data), p, plan, i,
                                              scratch, static_cast<BF*>(out.data));
        }
    });
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
