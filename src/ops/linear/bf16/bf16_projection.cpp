#include "ops/linear/bf16/bf16_projection.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/linear.h"

#include <array>
#include <stdexcept>

namespace ninfer::ops {
namespace {

void check_matrix(const Tensor& t, int rows, int tokens, DType dtype) {
    if (t.dtype != dtype || t.ne[0] != rows || tokens <= 0 || t.ne[1] != tokens || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous() || !t.data ||
        reinterpret_cast<std::uintptr_t>(t.data) % 16) {
        throw std::invalid_argument("BF16 projection: invalid contiguous matrix");
    }
}

detail::Bf16ProjectionJob job(const Tensor& x, const Weight& w, Tensor& out, int k, int n,
                              int tokens, DType dtype = DType::BF16) {
    check_matrix(x, k, tokens, DType::BF16);
    check_matrix(out, n, tokens, dtype);
    if (w.qtype != QType::BF16_CTRL || w.layout != QuantLayout::Contiguous || w.k != k ||
        w.n != n || w.ndim != 2 || w.shape[0] != n || w.shape[1] != k || w.padded_shape[0] != n ||
        w.padded_shape[1] != k || w.qhigh || w.scales || w.group || w.group_size ||
        w.high_plane_bytes ||
        w.payload_bytes < static_cast<std::uint64_t>(n) * k * sizeof(std::uint16_t) || !w.qdata ||
        reinterpret_cast<std::uintptr_t>(w.qdata) % 16) {
        throw std::invalid_argument("BF16 projection: invalid contiguous weight");
    }
    return {x.data, w.qdata, out.data, n};
}

template <std::size_t Count>
void project(const Tensor& qx, const Tensor& kx, const Tensor& vx,
             const std::array<AttnProjection, Count>& projections, cudaStream_t stream) {
    constexpr int rows[]{3072, 1024, 1024, 384, 3072, 24, 32, 32};
    const Tensor* inputs[]{&qx, &kx, &vx, &qx, &qx, &qx, &kx, &vx};
    detail::Bf16ProjectionGroup group{};
    for (std::size_t i = 0; i < Count; ++i) {
        group.jobs[i] =
            job(*inputs[i], projections[i].weight, projections[i].out, 2304, rows[i], qx.ne[1]);
    }
    detail::launch_bf16_projections(group, Count, qx.ne[1], 2304, false, stream);
}

} // namespace

void attn_input_proj(const Tensor& qx, const Tensor& kx, const Tensor& vx, AttnProjection q,
                     AttnProjection k, AttnProjection v, AttnProjection r, AttnProjection gate,
                     AttnProjection sink, cudaStream_t stream) {
    project(qx, kx, vx, std::array{q, k, v, r, gate, sink}, stream);
}

void attn_input_proj(const Tensor& qx, const Tensor& kx, const Tensor& vx, AttnProjection q,
                     AttnProjection k, AttnProjection v, AttnProjection r, AttnProjection gate,
                     AttnProjection sink, AttnProjection ktaps, AttnProjection vtaps,
                     cudaStream_t stream) {
    project(qx, kx, vx, std::array{q, k, v, r, gate, sink, ktaps, vtaps}, stream);
}

void detail::bf16_direct_linear(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    Bf16ProjectionGroup group{{job(x, w, out, w.k, w.n, x.ne[1])}};
    launch_bf16_projections(group, 1, x.ne[1], w.k, false, stream);
}

void linear_bias(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
                 cudaStream_t stream) {
    if (!((w.k == 1024 && (w.n == 1024 || w.n == 4096)) || (w.k == 4096 && w.n == 1024)))
        throw std::invalid_argument("linear_bias: unsupported dimensions");
    check_matrix(bias, w.n, 1, DType::BF16);
    detail::Bf16ProjectionGroup group{{job(x, w, out, w.k, w.n, x.ne[1])}};
    group.jobs[0].bias = bias.data;
    detail::launch_bf16_projections(group, 1, x.ne[1], w.k, false, stream);
}

void linear_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    detail::Bf16ProjectionGroup group{{job(x, w, out, 2304, 201024, x.ne[1], DType::FP32)}};
    detail::launch_bf16_projections(group, 1, x.ne[1], 2304, true, stream);
}

} // namespace ninfer::ops
