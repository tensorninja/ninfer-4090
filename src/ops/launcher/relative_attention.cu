#include "ops/launcher/relative_attention.h"
#include "core/device.h"
#include "ops/kernel/relative_attention_column.cuh"
#include <algorithm>

namespace ninfer::ops::detail {
void relative_prologue_launch(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                              const Tensor& qs, const Tensor& rs, RelativeParams p,
                              cudaStream_t stream) {
    // Serialize consecutive revolutions of the ring; within a revolution every store is distinct.
    int n = p.codec == Codec::Ring ? 1032 : p.width;
    relative_dispatch(p.codec, [&]<Codec C>() {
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
    relative_dispatch(p.codec, [&]<Codec C>() {
        for (int i = 0; i < p.width; i += plan.columns) {
            int n = std::min(plan.columns, p.width - i);
            if (p.width == 1)
                relative_column_kernel<C><<<dim3(8, plan.splits, p.batch), 128, 0, stream>>>(
                    static_cast<const BF*>(q.data), static_cast<const BF*>(r.data),
                    static_cast<const BF*>(proj.data), p, plan, scratch);
            else {
                auto partial = [&]<bool Prepared>() {
                    const int rows = p.batch * plan.columns * 24;
                    float* bias = Prepared ? scratch + size_t(rows) * plan.splits * 130 : nullptr;
                    __half* qr = Prepared ? reinterpret_cast<__half*>(bias + rows * 1024) : nullptr;
                    if constexpr (Prepared)
                        relative_prepare_kernel<C == Codec::R4>
                            <<<dim3(8, (n * 24 + 15) / 16, p.batch), 128, 0, stream>>>(
                                static_cast<const BF*>(q.data), static_cast<const BF*>(r.data),
                                static_cast<const BF*>(proj.data), p, plan, i, n, bias, qr);
                    relative_partial_kernel<C, Prepared>
                        <<<dim3(plan.splits, 8 * p.batch, (n + 19) / 20), 128, 0, stream>>>(
                            static_cast<const BF*>(q.data), static_cast<const BF*>(r.data),
                            static_cast<const BF*>(proj.data), p, plan, i, n, scratch, bias, qr);
                };
                if constexpr (C == Codec::R4 || C == Codec::Ring) {
                    // The public BF16 projection may be an offset view. Only the
                    // prepared route uses 8-byte vector loads from it.
                    if (p.width >= relative_prepare_width && uintptr_t(proj.data) % 8 == 0)
                        partial.template operator()<true>();
                    else
                        partial.template operator()<false>();
                } else
                    partial.template operator()<false>();
            }
            relative_merge_kernel<<<dim3(n, 24, p.batch), 128, plan.splits * sizeof(float),
                                    stream>>>(static_cast<const BF*>(sinks.data),
                                              static_cast<const BF*>(gate.data), p, plan, i,
                                              scratch, static_cast<BF*>(out.data));
        }
    });
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
