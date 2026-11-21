#include "ops/launcher/recurrent_readout.h"
#include "core/device.h"
#include "ops/kernel/recurrent_readout.cuh"

namespace ninfer::ops::detail {
namespace {
using readout::Bf;

const Bf* ptr(const Tensor& t) { return static_cast<const Bf*>(t.data); }

Bf* ptr(Tensor& t) { return static_cast<Bf*>(t.data); }
} // namespace

void weighted_mix_rmsnorm_launch(const std::array<Tensor, 4>& features, const Tensor& logits,
                                 const Tensor& gain, float eps, Tensor& out, cudaStream_t stream) {
    int t = out.ne[1];
    readout::Sources s{};
    for (int i = 0; i < 4; i++) { s.p[i] = ptr(features[i]); }
    readout::mix<<<t, 256, 0, stream>>>(s, ptr(logits), ptr(gain), eps, ptr(out));
    CUDA_CHECK(cudaGetLastError());
}

void recurrent_context_launch(const Tensor& hidden, const Tensor& feature, const Tensor& projection,
                              const Tensor& bias, Tensor& out, cudaStream_t stream) {
    int s = hidden.ne[1], b = hidden.ne[2];
    readout::context<<<dim3(96, b * s), 256, 0, stream>>>(
        ptr(hidden), ptr(feature), ptr(projection), ptr(bias), static_cast<float*>(out.data), s, b);
    CUDA_CHECK(cudaGetLastError());
}

void recurrent_gate_launch(const Tensor& context, const Tensor& projection, const Tensor& old_state,
                           const Tensor& table, const Tensor& prev, Tensor& new_state,
                           Tensor& latent, cudaStream_t stream) {
    int b = old_state.ne[1];
    readout::gate<<<dim3(32, b), 256, 0, stream>>>(
        static_cast<const float*>(context.data), ptr(projection), ptr(old_state), ptr(table),
        static_cast<const int*>(prev.data), ptr(new_state), ptr(latent));
    CUDA_CHECK(cudaGetLastError());
}

void projected_softcap_launch(const Tensor& base, const Tensor& latent, const Tensor& weight,
                              const Tensor& bias, float cap, Tensor& logits, cudaStream_t stream) {
    int v = base.ne[0], b = base.ne[1];
    readout::correct<4><<<dim3((v + 7) / 8, (b + 3) / 4), 256, 0, stream>>>(
        ptr(base), ptr(latent), ptr(weight), ptr(bias), cap, ptr(logits), v, b);
    CUDA_CHECK(cudaGetLastError());
}

void fold_affine_readout_launch(const Tensor& head, const Tensor& projection, const Tensor& bias,
                                Tensor& folded_weight, Tensor& folded_bias, cudaStream_t stream) {
    int v = head.ne[1];
    readout::fold<<<dim3((v + 15) / 16, 8), dim3(32, 16), 0, stream>>>(
        ptr(head), ptr(projection), ptr(bias), ptr(folded_weight), ptr(folded_bias), v);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
