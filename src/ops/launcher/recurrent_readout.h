#pragma once
#include "ninfer/ops/recurrent_readout.h"

namespace ninfer::ops::detail {
void weighted_mix_rmsnorm_launch(const std::array<Tensor, 4>& features, const Tensor& logits,
                                 const Tensor& gain, float eps, Tensor& out, cudaStream_t stream);
void recurrent_context_launch(const Tensor& hidden, const Tensor& feature, const Tensor& projection,
                              const Tensor& bias, Tensor& out, cudaStream_t stream);
void recurrent_gate_launch(const Tensor& context, const Tensor& projection, const Tensor& old_state,
                           const Tensor& table, const Tensor& prev, Tensor& new_state,
                           Tensor& latent, cudaStream_t stream);
void projected_softcap_launch(const Tensor& base, const Tensor& latent, const Tensor& weight,
                              const Tensor& bias, float cap, Tensor& logits, cudaStream_t stream);
void fold_affine_readout_launch(const Tensor& head, const Tensor& projection, const Tensor& bias,
                                Tensor& folded_weight, Tensor& folded_bias, cudaStream_t stream);
} // namespace ninfer::ops::detail
