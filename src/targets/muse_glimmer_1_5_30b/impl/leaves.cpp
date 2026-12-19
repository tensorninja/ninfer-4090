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

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
