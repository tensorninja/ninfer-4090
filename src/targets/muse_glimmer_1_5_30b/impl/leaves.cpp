#include "targets/muse_glimmer_1_5_30b/impl/variant.h"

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
