#include "targets/inkling2_mini/impl/variant.h"

#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/block_scaled_experts.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/loop_message_blend.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::targets::inkling2_mini::detail {
namespace {

ops::ExpertBank bank(const ExpertPlanes& planes) {
    return ops::ExpertBank{.codes       = planes.codes,
                           .scales      = planes.scales,
                           .amax        = planes.amax,
                           .denominator = planes.denominator};
}

ops::ExpertBlockFormat format(ExpertCodec codec) {
    return codec == ExpertCodec::Nvfp4 ? ops::ExpertBlockFormat::Nvfp4
                                       : ops::ExpertBlockFormat::Mxfp8;
}

constexpr float kEps = TextConfig::rms_epsilon;

} // namespace

void Variant::project_attention(const SlidingProjectionPayload& weights, const Tensor& q_input,
                                const Tensor& k_input, const Tensor& v_input,
                                inkling2::AttentionProjections& out, cudaStream_t stream) {
    ops::attn_input_proj(q_input, k_input, v_input, {weights.query, out.q}, {weights.key, out.k},
                         {weights.value, out.v}, {weights.relative, out.r},
                         {weights.gate, out.gate}, {weights.sink, out.sink}, stream);
}

void Variant::project_attention(const GlobalProjectionPayload& weights, const Tensor& q_input,
                                const Tensor& k_input, const Tensor& v_input,
                                inkling2::AttentionProjections& out, cudaStream_t stream) {
    const SlidingProjectionPayload& common = weights.common;
    ops::attn_input_proj(q_input, k_input, v_input, {common.query, out.q}, {common.key, out.k},
                         {common.value, out.v}, {common.relative, out.r}, {common.gate, out.gate},
                         {common.sink, out.sink}, {weights.key_taps, out.key_taps},
                         {weights.value_taps, out.value_taps}, stream);
}

void Variant::project_output(const SlidingProjectionPayload& weights, const Tensor& attention,
                             Tensor& out, cudaStream_t stream) {
    ops::linear(attention, weights.output, out, stream);
}

void Variant::project_output(const GlobalProjectionPayload& weights, const Tensor& attention,
                             Tensor& out, cudaStream_t stream) {
    ops::linear(attention, weights.common.output, out, stream);
}

void Variant::blend(const LoopControllerPayload& weights,
                    std::span<const inkling2::ControllerStreamCall> streams, Tensor& sync,
                    cudaStream_t stream) {
    if (streams.empty() || streams.size() > ops::kLoopMessageBlendMaxStreams) {
        throw std::invalid_argument("loop controller call has an invalid stream count");
    }
    std::array<ops::LoopMessageBlendStream, ops::kLoopMessageBlendMaxStreams> calls{};
    for (std::size_t index = 0; index < streams.size(); ++index) {
        const inkling2::ControllerStreamCall& call = streams[index];
        const ControllerStream& controller =
            weights.streams.at(static_cast<std::size_t>(call.stream));
        calls[index] = ops::LoopMessageBlendStream{.dest        = call.dest,
                                                   .message     = call.message,
                                                   .down        = controller.down,
                                                   .gain        = controller.gain,
                                                   .forget      = controller.forget,
                                                   .norm_weight = call.norm_weight,
                                                   .out         = call.out};
    }
    ops::loop_message_blend(
        std::span<const ops::LoopMessageBlendStream>(calls.data(), streams.size()), kEps, kEps,
        sync, stream);
}

std::size_t Variant::post_mixer_workspace_bytes(int max_tokens) {
    // Two route planes and at most three activation planes. MX has the largest payload.
    const std::size_t planes =
        5U * 256U + static_cast<std::size_t>(max_tokens) * (8U * 8U + 2304 + 72);
    return planes + std::max({ops::sigmoid_top8_quant_workspace_capacity_bytes(1, max_tokens),
                              ops::block_scaled_experts_workspace_capacity_bytes(
                                  ops::ExpertBlockFormat::Nvfp4, 1, max_tokens),
                              ops::block_scaled_experts_workspace_capacity_bytes(
                                  ops::ExpertBlockFormat::Mxfp8, 1, max_tokens)});
}

void Variant::post_mixer(const PostMixerPayload& weights, const Tensor& x, Tensor& out,
                         WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    auto scope                = workspace.scope();
    Tensor ids    = workspace.alloc(DType::I32, {TextConfig::experts_per_token, tokens});
    Tensor gammas = workspace.alloc(DType::FP32, {TextConfig::experts_per_token, tokens});
    auto f                    = format(weights.codec);
    auto activation           = ops::alloc_expert_activation(workspace, f, tokens);
    ops::sigmoid_top8_quant(x, weights.router_weight, weights.router_bias, ids, gammas, f,
                            activation, workspace, stream);
    ops::block_scaled_experts(activation, ids, gammas, f, bank(weights.gate_up), bank(weights.down),
                              out, workspace, stream);
}

} // namespace ninfer::targets::inkling2_mini::detail
