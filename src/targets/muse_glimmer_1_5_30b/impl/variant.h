#pragma once

#include "core/tensor.h"
#include "ninfer/ops/affine_linear.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"

#include <cuda_runtime.h>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

// The package's compile-time Variant of the Muse Glimmer family runtime: its configuration,
// populated model view and the target's execution leaves (leaves.cpp), over the package's private
// payloads. Every leaf reads the family's per-token INT8 activations.
struct Variant : LeafTypes {
    using ModelView = RuntimeModelView;

    // INT8 [hidden,T] to BF16 query [query_size,T], key and value [kv_size,T] and the sigmoid
    // gate's logits [query_size,T].
    static void project_attention(const AttentionProjectionPayload& weights,
                                  const ops::TokenInt8& x, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& gate, cudaStream_t stream);
    // INT8 gated attention [query_size,T] to BF16 [hidden,T].
    static void project_output(const AttentionProjectionPayload& weights,
                               const ops::TokenInt8& gated, Tensor& out, cudaStream_t stream);
    // INT8 [hidden,T] to BF16 [hidden,T] through the dense SwiGLU: the fused gate/up product into
    // `mlp` (BF16 [intermediate,T]), its token codec into `product`, then the down projection.
    static void feed_forward(const FeedForwardPayload& weights, const ops::TokenInt8& x,
                             Tensor& mlp, const ops::TokenInt8& product, Tensor& out,
                             cudaStream_t stream);
};

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
