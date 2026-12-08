#pragma once

#include "targets/qwen3_8_27b/impl/config.h"
#include "core/decode_graph.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/lora.h"
#include "targets/qwen3_8_27b/impl/load/bindings.h"
#include <ninfer/targets/qwen3_8/runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::targets::qwen3_8_27b::detail {

using GraphExecutionProfile = ninfer::GraphExecutionProfile;

// Compile-time data and the three closed execution leaves supplied to the Qwen3.8 family runtime.
// It owns no request state, execution phase, graph object, or schedule callback.
struct Variant {
    using WeightsProfile                 = detail::WeightsProfile;
    using TextConfig                     = detail::TextConfig;
    using VisionConfig                   = detail::VisionConfig;
    using DFlashConfig                   = detail::DFlashConfig;
    using DecisionConfig                 = detail::DecisionConfig;
    using ModelView                      = detail::RuntimeModelView;
    using FullAttentionProjectionWeights = detail::FullAttentionProjectionPayload;
    using GdnProjectionWeights           = detail::GdnProjectionPayload;
    using PostMixerWeights               = detail::DensePostMixerPayload;
    using MtpAttentionProjectionWeights  = detail::MtpAttentionPayload;
    using MtpPostMixerWeights            = detail::DensePostMixerPayload;
    using VisionWeights                  = qwen_vl::VisionWeights;
    using GraphExecutionProfile          = detail::GraphExecutionProfile;

    static constexpr float attention_scale                     = kAttentionScale;
    static constexpr float gdn_scale                           = kGdnScale;
    static constexpr std::uint32_t prefill_chunk_alignment     = kPrefillChunkAlignment;
    static constexpr std::uint32_t maximum_mtp_draft_tokens    = kMaximumMtpDraftTokens;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = kMaximumDFlashDraftTokens;
    static constexpr std::uint32_t maximum_context             = kNativeContext;
    static constexpr bool supports_dflash                      = DFlashConfig::supported;
    static constexpr bool supports_decisions                   = DecisionConfig::supported;
    // The registered LoRA site table is defined for this identity; see
    // docs/maintainer/qwen3.8-27b-lora-adapters.md.
    static constexpr bool supports_lora                        = true;
    static constexpr std::int32_t draft_head_rows              = 131072;
    static constexpr std::int32_t routed_experts               = 0;
    static constexpr std::int32_t routed_experts_per_token     = 0;

    static void attention_projection(const Tensor& hidden,
                                     const FullAttentionProjectionWeights& weights, Tensor& query,
                                     Tensor& gate, Tensor& key, Tensor& value,
                                     qwen3_8::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight,
                                            Tensor& residual, qwen3_8::TextPhase phase,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    // The attention input and output projections with their registered corrections, `lora` holding
    // the q/gate/k/v sites (input) or the one output site in group order; a site may be inactive.
    // The groupwise-int parents add the correction in the projection's epilogue; the NVFP4 parents
    // have no fused form and add it with lora_delta_add after the projection.
    static void attention_projection_lora(const Tensor& hidden,
                                          const FullAttentionProjectionWeights& weights,
                                          const ops::LoraGroup& lora, const Tensor& adapter_index,
                                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                          qwen3_8::TextPhase phase, WorkspaceArena& workspace,
                                          cudaStream_t stream);
    static void attention_output_projection_lora(const Tensor& attention, const Weight& weight,
                                                 const ops::LoraGroup& lora,
                                                 const Tensor& adapter_index, Tensor& residual,
                                                 qwen3_8::TextPhase phase,
                                                 WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_attention_projection(const Tensor& hidden,
                                         const MtpAttentionProjectionWeights& weights,
                                         Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                         WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_kv_projection(const Tensor& hidden,
                                  const MtpAttentionProjectionWeights& weights, Tensor& key,
                                  Tensor& value, WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_q_gate_projection(const Tensor& hidden,
                                      const MtpAttentionProjectionWeights& weights, Tensor& query,
                                      Tensor& gate, WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights,
                                     Tensor& qkv, Tensor& output_gate, qwen3_8::TextPhase phase,
                                     WorkspaceArena& workspace, cudaStream_t stream);
    static void
    gdn_input_projection_snapshot(const Tensor& hidden, const GdnProjectionWeights& weights,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_slot,
                                  const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& output_gate, qwen3_8::TextPhase phase,
                                  WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection_record(
        const Tensor& hidden, const GdnProjectionWeights& weights, const Tensor& conv_weight,
        const Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_slots,
        Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& output_gate,
        qwen3_8::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    // The GDN input projection (plain, snapshot and record) with the registered q/k/value-channel
    // and z corrections added in the projection's epilogue, before the convolution reads it. Only
    // the groupwise-int split parents have this form; the NVFP4 profile registers neither site.
    static void gdn_input_projection_lora(const Tensor& hidden, const GdnProjectionWeights& weights,
                                          const ops::GdnInputLora& lora, Tensor& qkv,
                                          Tensor& output_gate, qwen3_8::TextPhase phase,
                                          WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection_snapshot_lora(
        const Tensor& hidden, const GdnProjectionWeights& weights, const ops::GdnInputLora& lora,
        const Tensor& conv_weight, Tensor& conv_states, const Tensor& valid_columns,
        const Tensor& initial_slot, const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
        Tensor& value, Tensor& output_gate, qwen3_8::TextPhase phase, WorkspaceArena& workspace,
        cudaStream_t stream);
    static void gdn_input_projection_record_lora(
        const Tensor& hidden, const GdnProjectionWeights& weights, const ops::GdnInputLora& lora,
        const Tensor& conv_weight, const Tensor& conv_states, const Tensor& valid_columns,
        const Tensor& initial_slots, Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
        Tensor& output_gate, qwen3_8::TextPhase phase, WorkspaceArena& workspace,
        cudaStream_t stream);
    static void gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                      qwen3_8::TextPhase phase, WorkspaceArena& workspace,
                                      cudaStream_t stream);
    // gdn_output_projection with the registered output correction, as
    // attention_output_projection_lora.
    static void gdn_output_projection_lora(const Tensor& hidden, const Weight& weight,
                                           const ops::LoraGroup& lora, const Tensor& adapter_index,
                                           Tensor& residual, qwen3_8::TextPhase phase,
                                           WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_norm_control_projection(const Tensor& residual, const Tensor& norm_weight,
                                            float eps, const GdnProjectionWeights& weights,
                                            Tensor& hidden, Tensor& g, Tensor& beta,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    // gdn_norm_control_projection with the registered a and b corrections, `lora` holding the two
    // sites in that order (either may be inactive). The BF16 control projection adds them in FP32
    // before the activations. Only the groupwise-int profile registers the sites.
    static void gdn_norm_control_projection_lora(const Tensor& residual, const Tensor& norm_weight,
                                                 float eps, const GdnProjectionWeights& weights,
                                                 const ops::GdnGatingLora& lora, Tensor& hidden,
                                                 Tensor& g, Tensor& beta, WorkspaceArena& workspace,
                                                 cudaStream_t stream);
    static void post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                           qwen3_8::TextPhase phase, WorkspaceArena& workspace,
                           cudaStream_t stream);
    // Post-mixer with the registered MLP corrections, which act on values private here: `gate_up`
    // (sites gate, up) lands inside the Q4 SwiGLU before SiLU(gate) * up, and `down` (one site)
    // adds its delta of the activation to the Q5 down projection before the residual add (NVFP4:
    // with lora_delta_add after it). Either group may be empty (site_count zero); NVFP4 registers
    // no gate/up site.
    static void post_mixer_lora(const Tensor& hidden, const PostMixerWeights& weights,
                                Tensor& residual, const ops::LoraGroup& gate_up,
                                const ops::LoraGroup& down, const Tensor& adapter_index,
                                qwen3_8::TextPhase phase, WorkspaceArena& workspace,
                                cudaStream_t stream);
    static void mtp_post_mixer(const Tensor& hidden, const MtpPostMixerWeights& weights,
                               Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream);
    [[nodiscard]] static std::size_t
    mtp_attention_projection_workspace_capacity_bytes(std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_kv_projection_workspace_capacity_bytes(std::int32_t first,
                                                                                std::int32_t last);
    [[nodiscard]] static std::size_t
    mtp_q_gate_projection_workspace_capacity_bytes(std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                  qwen3_8::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_output_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                         qwen3_8::TextPhase phase,
                                                         std::int32_t first, std::int32_t last);
    // Capacities of the LoRA leaves for every T in [first, last] at leading rank `rank`; each
    // covers the uncorrected leaf, which a call without an active site takes.
    [[nodiscard]] static std::size_t
    attention_projection_lora_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                       qwen3_8::TextPhase phase, std::int32_t rank,
                                                       std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t attention_output_projection_lora_workspace_capacity_bytes(
        WeightsProfile weights_profile, qwen3_8::TextPhase phase, std::int32_t rank,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_input_projection_lora_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                       qwen3_8::TextPhase phase, std::int32_t rank,
                                                       std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_output_projection_lora_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                        qwen3_8::TextPhase phase, std::int32_t rank,
                                                        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_input_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                  qwen3_8::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_snapshot_workspace_capacity_bytes(
        WeightsProfile weights_profile, qwen3_8::TextPhase phase, std::int32_t batch_size,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_record_workspace_capacity_bytes(
        WeightsProfile weights_profile, qwen3_8::TextPhase phase, std::int32_t batch_size,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_snapshot_lora_workspace_capacity_bytes(
        WeightsProfile weights_profile, qwen3_8::TextPhase phase, std::int32_t rank,
        std::int32_t batch_size, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_record_lora_workspace_capacity_bytes(
        WeightsProfile weights_profile, qwen3_8::TextPhase phase, std::int32_t rank,
        std::int32_t batch_size, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_output_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                   qwen3_8::TextPhase phase, std::int32_t first,
                                                   std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_norm_control_projection_workspace_capacity_bytes(std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_norm_control_projection_lora_workspace_capacity_bytes(
        WeightsProfile weights_profile, std::int32_t rank, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    post_mixer_workspace_capacity_bytes(WeightsProfile weights_profile, qwen3_8::TextPhase phase,
                                        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    post_mixer_lora_workspace_capacity_bytes(WeightsProfile weights_profile,
                                             qwen3_8::TextPhase phase, std::int32_t rank,
                                             std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_post_mixer_workspace_capacity_bytes(std::int32_t first,
                                                                             std::int32_t last);

    [[nodiscard]] static std::vector<GraphExecutionProfile>
    ordinary_graph_profiles(std::uint32_t capacity);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    mtp_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    dflash_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window,
                          std::uint32_t batch_size);
};

} // namespace ninfer::targets::qwen3_8_27b::detail
