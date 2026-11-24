#pragma once

#include "core/tensor.h"
#include <array>
#include <cuda_runtime_api.h>

namespace ninfer::ops {
// All views device-contiguous, dimension 0 fastest. Outputs disjoint from all inputs and
// one another. No workspace, allocation, synchronization or implicit persistent state.
// Four BF16 [2304,T] features, one BF16 logit row [4] and gain [2304]. Let
// a=BF16(softmax(logits)), x=sum_i a_i*features_i. Output BF16(x*gain/sqrt(mean(x*x)+eps)).
void weighted_mix_rmsnorm(const std::array<Tensor, 4>& features, const Tensor& logits,
                          const Tensor& gain, float eps, Tensor& out, cudaStream_t stream);

// BF16 hidden [2304,S,B], feature [2304,B], full projection [5120,768], bias [768].
// FP32 out [768,B,S] = bias + W[:,512:] @ [hidden,feature] per column. B in 1..8, S in 1..7.
void recurrent_context(const Tensor& hidden, const Tensor& feature, const Tensor& projection,
                       const Tensor& bias, Tensor& out, cudaStream_t stream);

// FP32 context [768,B]; old_state, new_state and latent BF16 [256,B]; embedding table
// BF16 [256,V], prev I32 [B] in [0,V). u=BF16(context+W[:,:512]@[old_state,table[prev]]).
// g=BF16(sigmoid(u[:256])), c=BF16(tanh(u[256:512])), latent=BF16(tanh(u[512:])).
// new_state=BF16(BF16(g*old_state)+BF16(BF16(1-g)*c)). No in-place state update.
void recurrent_gate(const Tensor& context, const Tensor& projection, const Tensor& old_state,
                    const Tensor& table, const Tensor& prev, Tensor& new_state, Tensor& latent,
                    cudaStream_t stream);

// Startup affine composition: BF16 head [2304,V], projection [256,2304], bias [2304].
// Compute head @ projection and head @ bias in FP64 and store BF16 [256,V], [V].
void fold_affine_readout(const Tensor& head, const Tensor& projection, const Tensor& bias,
                         Tensor& folded_weight, Tensor& folded_bias, cudaStream_t stream);

// BF16 base [V,B], latent [256,B], folded weights [256,V], bias [V], cap>0.
// Latent and weight bases must be 16-byte aligned. B in 1..8.
// delta=BF16(bias+W@latent); logits=BF16(cap*tanh(BF16(base+delta)/cap)), all V rows.
// The caller prepares W and bias once as BF16(unembed @ hidden_out.{weight,bias}) in FP64.
void projected_softcap(const Tensor& base, const Tensor& latent, const Tensor& weight,
                       const Tensor& bias, float cap, Tensor& logits, cudaStream_t stream);
} // namespace ninfer::ops
