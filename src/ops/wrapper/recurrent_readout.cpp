#include "ops/launcher/recurrent_readout.h"
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
void shape(const Tensor& t, DType type, int a, int b = 1, int c = 1) {
    if (!t.data || !t.is_contiguous() || t.dtype != type || t.ne[0] != a || t.ne[1] != b ||
        t.ne[2] != c || t.ne[3] != 1 || a <= 0 || b <= 0 || c <= 0)
        throw std::invalid_argument("recurrent readout: invalid tensor");
}

constexpr auto BF = DType::BF16;

void check_batch(int b) {
    if (b < 1 || b > 8) throw std::invalid_argument("recurrent readout: invalid batch");
}
} // namespace

void weighted_mix_rmsnorm(const std::array<Tensor, 4>& features, const Tensor& logits,
                          const Tensor& gain, float eps, Tensor& out, cudaStream_t stream) {
    int t = out.ne[1];
    shape(out, BF, 2304, t);
    shape(logits, BF, 4);
    shape(gain, BF, 2304);
    if (!(eps > 0 && std::isfinite(eps)))
        throw std::invalid_argument("weighted mix: invalid epsilon");
    for (auto& feature : features) shape(feature, BF, 2304, t);
    detail::weighted_mix_rmsnorm_launch(features, logits, gain, eps, out, stream);
}

void recurrent_context(const Tensor& hidden, const Tensor& feature, const Tensor& projection,
                       const Tensor& bias, Tensor& out, cudaStream_t stream) {
    int s = hidden.ne[1], b = hidden.ne[2];
    check_batch(b);
    shape(hidden, BF, 2304, s, b);
    shape(feature, BF, 2304, b);
    shape(projection, BF, 5120, 768);
    shape(bias, BF, 768);
    shape(out, DType::FP32, 768, b, s);
    if (s > 7) throw std::invalid_argument("recurrent context: maximum seven steps");
    detail::recurrent_context_launch(hidden, feature, projection, bias, out, stream);
}

void recurrent_gate(const Tensor& context, const Tensor& projection, const Tensor& old_state,
                    const Tensor& table, const Tensor& prev, Tensor& new_state, Tensor& latent,
                    cudaStream_t stream) {
    int b = old_state.ne[1];
    check_batch(b);
    shape(context, DType::FP32, 768, b);
    shape(projection, BF, 5120, 768);
    shape(old_state, BF, 256, b);
    shape(table, BF, 256, table.ne[1]);
    shape(prev, DType::I32, b);
    shape(new_state, BF, 256, b);
    shape(latent, BF, 256, b);
    detail::recurrent_gate_launch(context, projection, old_state, table, prev, new_state, latent,
                                  stream);
}

void projected_softcap(const Tensor& base, const Tensor& latent, const Tensor& weight,
                       const Tensor& bias, float cap, Tensor& logits, cudaStream_t stream) {
    int v = base.ne[0], b = base.ne[1];
    check_batch(b);
    shape(base, BF, v, b);
    shape(weight, BF, 256, v);
    shape(bias, BF, v);
    shape(latent, BF, 256, b);
    shape(logits, BF, v, b);
    if (!(cap > 0 && std::isfinite(cap)) || reinterpret_cast<uintptr_t>(weight.data) % 16 ||
        reinterpret_cast<uintptr_t>(latent.data) % 16)
        throw std::invalid_argument("projected softcap: invalid cap or unaligned matrix");
    detail::projected_softcap_launch(base, latent, weight, bias, cap, logits, stream);
}

void fold_affine_readout(const Tensor& head, const Tensor& projection, const Tensor& bias,
                         Tensor& folded_weight, Tensor& folded_bias, cudaStream_t stream) {
    int v = head.ne[1];
    shape(head, BF, 2304, v);
    shape(projection, BF, 256, 2304);
    shape(bias, BF, 2304);
    shape(folded_weight, BF, 256, v);
    shape(folded_bias, BF, v);
    detail::fold_affine_readout_launch(head, projection, bias, folded_weight, folded_bias, stream);
}
} // namespace ninfer::ops
