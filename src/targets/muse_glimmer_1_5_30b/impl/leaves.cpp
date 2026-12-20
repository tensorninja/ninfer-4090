#include "targets/muse_glimmer_1_5_30b/impl/variant.h"

#include <algorithm>
#include <array>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

void Variant::project_attention(const AttentionProjectionPayload& weights, const ops::TokenInt8& x,
                                Tensor& query, Tensor& key, Tensor& value, Tensor& gate,
                                cudaStream_t stream) {
    const std::array<ops::AffineProjection, 4> jobs{
        ops::AffineProjection{.weight = weights.query, .out = query},
        ops::AffineProjection{.weight = weights.key, .out = key},
        ops::AffineProjection{.weight = weights.value, .out = value},
        ops::AffineProjection{.weight = weights.gate, .out = gate},
    };
    ops::fractional_linear(x, jobs, stream);
}

void Variant::project_output(const AttentionProjectionPayload& weights, const ops::TokenInt8& gated,
                             Tensor& out, cudaStream_t stream) {
    const std::array<ops::AffineProjection, 1> jobs{
        ops::AffineProjection{.weight = weights.output, .out = out}};
    ops::fractional_linear(gated, jobs, stream);
}

void Variant::feed_forward(const FeedForwardPayload& weights, const ops::TokenInt8& x, Tensor& mlp,
                           const ops::TokenInt8& product, Tensor& out, cudaStream_t stream) {
    ops::fractional_linear_swiglu(x, weights.gate, weights.up, mlp, stream);
    ops::quantize_token_int8(mlp, product, stream);
    const std::array<ops::AffineProjection, 1> jobs{
        ops::AffineProjection{.weight = weights.down, .out = out}};
    ops::fractional_linear(product, jobs, stream);
}

void Variant::project_attention_lora(const AttentionProjectionPayload& weights,
                                     const ops::TokenInt8& x, const Tensor& x_bf16,
                                     const ops::LoraGroup& lora, const Tensor& adapter_index,
                                     Tensor& query, Tensor& key, Tensor& value, Tensor& gate,
                                     WorkspaceArena& workspace, cudaStream_t stream) {
    const std::array<ops::AffineProjection, 4> jobs{
        ops::AffineProjection{.weight = weights.query, .out = query},
        ops::AffineProjection{.weight = weights.key, .out = key},
        ops::AffineProjection{.weight = weights.value, .out = value},
        ops::AffineProjection{.weight = weights.gate, .out = gate},
    };
    ops::fractional_linear(x, x_bf16, jobs, lora, adapter_index, workspace, stream);
}

void Variant::project_output_lora(const AttentionProjectionPayload& weights,
                                  const ops::TokenInt8& gated, const Tensor& gated_bf16,
                                  const ops::LoraGroup& lora, const Tensor& adapter_index,
                                  Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::array<ops::AffineProjection, 1> jobs{
        ops::AffineProjection{.weight = weights.output, .out = out}};
    ops::fractional_linear(gated, gated_bf16, jobs, lora, adapter_index, workspace, stream);
}

void Variant::feed_forward_lora(const FeedForwardPayload& weights, const ops::TokenInt8& x,
                                const Tensor& x_bf16, const ops::LoraGroup& gate_up,
                                const ops::LoraGroup& down, const Tensor& adapter_index,
                                Tensor& mlp, const ops::TokenInt8& product, Tensor& out,
                                WorkspaceArena& workspace, cudaStream_t stream) {
    ops::fractional_linear_swiglu(x, x_bf16, weights.gate, weights.up, gate_up, adapter_index, mlp,
                                  workspace, stream);
    ops::quantize_token_int8(mlp, product, stream);
    const std::array<ops::AffineProjection, 1> jobs{
        ops::AffineProjection{.weight = weights.down, .out = out}};
    ops::fractional_linear(product, mlp, jobs, down, adapter_index, workspace, stream);
}

std::size_t Variant::lora_workspace_capacity_bytes(std::int32_t rank, std::int32_t max_tokens) {
    return std::max(ops::fractional_linear_lora_workspace_capacity_bytes(rank, 4, max_tokens),
                    ops::fractional_linear_swiglu_lora_workspace_capacity_bytes(rank, max_tokens));
}

void Variant::assistant_attention(const AssistantProjectionPayload& weights, const Tensor& x,
                                  Tensor& query, Tensor& key, Tensor& value, cudaStream_t stream) {
    const std::array<ops::AffineProjection, 3> jobs{
        ops::AffineProjection{.weight = weights.query, .out = query},
        ops::AffineProjection{.weight = weights.key, .out = key},
        ops::AffineProjection{.weight = weights.value, .out = value},
    };
    ops::fractional_linear(x, jobs, stream);
}

void Variant::assistant_context(const AssistantProjectionPayload& weights, const Tensor& context,
                                Tensor& key, Tensor& value, cudaStream_t stream) {
    const std::array<ops::AffineProjection, 2> jobs{
        ops::AffineProjection{.weight = weights.key, .out = key},
        ops::AffineProjection{.weight = weights.value, .out = value},
    };
    ops::fractional_linear(context, jobs, stream);
}

void Variant::assistant_output(const AssistantProjectionPayload& weights, const Tensor& attention,
                               Tensor& out, cudaStream_t stream) {
    const std::array<ops::AffineProjection, 1> jobs{
        ops::AffineProjection{.weight = weights.output, .out = out}};
    ops::fractional_linear(attention, jobs, stream);
}

void Variant::assistant_feed_forward(const AssistantProjectionPayload& weights, const Tensor& x,
                                     Tensor& mlp, Tensor& out, cudaStream_t stream) {
    ops::fractional_linear_swiglu(x, weights.gate, weights.up, mlp, stream);
    const std::array<ops::AffineProjection, 1> jobs{
        ops::AffineProjection{.weight = weights.down, .out = out}};
    ops::fractional_linear(mlp, jobs, stream);
}

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
