#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/affine_linear.h"
#include "ninfer/ops/lora.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

// The package's compile-time Variant of the Muse Glimmer family runtime: its configuration,
// populated model view and the target's execution leaves (leaves.cpp), over the package's private
// payloads. Every target leaf reads the family's per-token INT8 activations.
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

    // The leaves above with the registered LoRA corrections (impl/load/lora_bindings.cpp). Each
    // correction reads the BF16 matrix its INT8 codec encodes (`*_bf16`), never the codec.
    // `adapter_index` routes columns as ops::lora_delta_add does; a negative entry leaves its
    // columns bit-identical to the uncorrected leaf. Every correction adds to its projection's FP32
    // accumulator before the BF16 store (the LoRA forms of ops::fractional_linear and
    // ops::fractional_linear_swiglu). `lora` of project_attention_lora holds the query, key, value
    // and gate sites in that order; project_output_lora's holds the output site.
    // feed_forward_lora adds `gate_up` (gate, then up) to the gate and up inside the fused SwiGLU
    // product and `down` to the down projection, which reads `mlp`.
    static void project_attention_lora(const AttentionProjectionPayload& weights,
                                       const ops::TokenInt8& x, const Tensor& x_bf16,
                                       const ops::LoraGroup& lora, const Tensor& adapter_index,
                                       Tensor& query, Tensor& key, Tensor& value, Tensor& gate,
                                       WorkspaceArena& workspace, cudaStream_t stream);
    static void project_output_lora(const AttentionProjectionPayload& weights,
                                    const ops::TokenInt8& gated, const Tensor& gated_bf16,
                                    const ops::LoraGroup& lora, const Tensor& adapter_index,
                                    Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);
    static void feed_forward_lora(const FeedForwardPayload& weights, const ops::TokenInt8& x,
                                  const Tensor& x_bf16, const ops::LoraGroup& gate_up,
                                  const ops::LoraGroup& down, const Tensor& adapter_index,
                                  Tensor& mlp, const ops::TokenInt8& product, Tensor& out,
                                  WorkspaceArena& workspace, cudaStream_t stream);
    // The largest workspace any LoRA leaf needs for T in [1,max_tokens] at leading rank `rank`.
    [[nodiscard]] static std::size_t lora_workspace_capacity_bytes(std::int32_t rank,
                                                                   std::int32_t max_tokens);

    // The DFlash-2 assistant's leaves read BF16 activations (the checkpoint's W4A16 drafter).
    // BF16 [hidden,T] to the block's query [query_size,T], key and value [kv_size,T].
    static void assistant_attention(const AssistantProjectionPayload& weights, const Tensor& x,
                                    Tensor& query, Tensor& key, Tensor& value, cudaStream_t stream);
    // BF16 [hidden,T] context to the context key and value [kv_size,T] of the same layer.
    static void assistant_context(const AssistantProjectionPayload& weights, const Tensor& context,
                                  Tensor& key, Tensor& value, cudaStream_t stream);
    // BF16 attention [query_size,T] to BF16 [hidden,T].
    static void assistant_output(const AssistantProjectionPayload& weights, const Tensor& attention,
                                 Tensor& out, cudaStream_t stream);
    // BF16 [hidden,T] through silu(gate x) * (up x) into `mlp` [intermediate,T], then down.
    static void assistant_feed_forward(const AssistantProjectionPayload& weights, const Tensor& x,
                                       Tensor& mlp, Tensor& out, cudaStream_t stream);
};

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
