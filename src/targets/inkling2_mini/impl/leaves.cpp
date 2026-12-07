#include "targets/inkling2_mini/impl/variant.h"

#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/block_scaled_experts.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/loop_message_blend.h"

#include "core/l2_prefetch.h"
#include "core/weight.h"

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

// A banked per-expert site as the Op's slot-zero planes; an absent site omits its correction.
ops::ExpertLoraSite expert_site(const runtime::lora::SiteWeights& site) {
    if (!site.present()) { return {}; }
    return ops::ExpertLoraSite{.a        = site.a.data,
                               .b        = site.b.data,
                               .a_stride = site.a_adapter_stride,
                               .b_stride = site.b_adapter_stride};
}

constexpr float kEps = TextConfig::rms_epsilon;

L2PrefetchRange dense_range(const Weight& weight) {
    const Tensor dense = as_dense(weight);
    return L2PrefetchRange{.data = dense.data, .bytes = static_cast<std::size_t>(dense.bytes())};
}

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

void Variant::prefetch_attention_input(const SlidingProjectionPayload& weights,
                                       cudaStream_t stream) {
    const std::array<L2PrefetchRange, 6> ranges{
        dense_range(weights.query),    dense_range(weights.key),  dense_range(weights.value),
        dense_range(weights.relative), dense_range(weights.gate), dense_range(weights.sink)};
    l2_prefetch(ranges, stream);
}

void Variant::prefetch_attention_input(const GlobalProjectionPayload& weights,
                                       cudaStream_t stream) {
    const SlidingProjectionPayload& common = weights.common;
    const std::array<L2PrefetchRange, 8> ranges{
        dense_range(common.query),     dense_range(common.key),        dense_range(common.value),
        dense_range(common.relative),  dense_range(common.gate),       dense_range(common.sink),
        dense_range(weights.key_taps), dense_range(weights.value_taps)};
    l2_prefetch(ranges, stream);
}

void Variant::prefetch_attention_output(const SlidingProjectionPayload& weights,
                                        cudaStream_t stream) {
    const std::array<L2PrefetchRange, 1> ranges{dense_range(weights.output)};
    l2_prefetch(ranges, stream);
}

void Variant::prefetch_attention_output(const GlobalProjectionPayload& weights,
                                        cudaStream_t stream) {
    prefetch_attention_output(weights.common, stream);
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

std::size_t Variant::post_mixer_workspace_bytes(int max_tokens, int lora_rank) {
    // Two route planes and at most three activation planes. MX has the largest payload.
    const std::size_t planes =
        5U * 256U + static_cast<std::size_t>(max_tokens) * (8U * 8U + 2304 + 72);
    return planes + std::max({ops::sigmoid_top8_quant_workspace_capacity_bytes(1, max_tokens),
                              ops::block_scaled_experts_workspace_capacity_bytes(
                                  ops::ExpertBlockFormat::Nvfp4, 1, max_tokens, lora_rank),
                              ops::block_scaled_experts_workspace_capacity_bytes(
                                  ops::ExpertBlockFormat::Mxfp8, 1, max_tokens, lora_rank)});
}

void Variant::post_mixer(const PostMixerPayload& weights, const Tensor& x, Tensor& out,
                         const inkling2::ExpertLoraCall* lora, std::uint32_t* route_counts,
                         WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    auto scope                = workspace.scope();
    Tensor ids    = workspace.alloc(DType::I32, {TextConfig::experts_per_token, tokens});
    Tensor gammas = workspace.alloc(DType::FP32, {TextConfig::experts_per_token, tokens});
    auto f                    = format(weights.codec);
    auto activation           = ops::alloc_expert_activation(workspace, f, tokens);
    ops::sigmoid_top8_quant(x, weights.router_weight, weights.router_bias, ids, gammas, f,
                            activation, workspace, stream, route_counts);
    if (lora == nullptr) {
        ops::block_scaled_experts(activation, ids, gammas, f, bank(weights.gate_up),
                                  bank(weights.down), out, workspace, stream);
        return;
    }
    const ops::ExpertLora expert{.input   = x,
                                 .slots   = lora->slots,
                                 .gate_up = expert_site(*lora->gate_up),
                                 .down    = expert_site(*lora->down),
                                 .rank    = lora->rank};
    ops::block_scaled_experts(activation, ids, gammas, f, bank(weights.gate_up), bank(weights.down),
                              out, workspace, stream, &expert);
}

} // namespace ninfer::targets::inkling2_mini::detail
