#pragma once

#ifndef NINFER_QWEN38_VARIANT
#    error "NINFER_QWEN38_VARIANT must name the complete exact Variant"
#endif
#ifndef NINFER_QWEN38_RUNTIME_NS
#    error "NINFER_QWEN38_RUNTIME_NS must be a unique identifier for this instantiation"
#endif

#include "targets/qwen_vl/vision_encoder.h"
#include <ninfer/targets/qwen3_8/runtime.h>

namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS {

using Variant                        = NINFER_QWEN38_VARIANT;
using WeightsProfile                 = typename Variant::WeightsProfile;
using TextConfig                     = typename Variant::TextConfig;
using VisionConfig                   = typename Variant::VisionConfig;
using DFlashConfig                   = typename Variant::DFlashConfig;
using LoadedModelData                = typename Variant::ModelView;
using FullAttentionWeights           = typename LoadedModelData::FullLayer;
using GdnWeights                     = typename LoadedModelData::GdnLayer;
using MlpWeights                     = typename Variant::PostMixerWeights;
using MtpWeights                     = typename LoadedModelData::MtpLayer;
using DFlashWeights                  = typename LoadedModelData::DFlash;
using FullAttentionProjectionWeights = typename Variant::FullAttentionProjectionWeights;
using GdnProjectionWeights           = typename Variant::GdnProjectionWeights;
using VisionWeights                  = typename Variant::VisionWeights;
using GraphExecutionProfile          = typename Variant::GraphExecutionProfile;
using VisionEncoder                  = qwen_vl::VisionEncoder<VisionConfig::output_hidden>;
using VisionPrefillSession           = qwen_vl::VisionPrefillSession<VisionConfig::output_hidden>;

using SequencePlan    = qwen3_8::SequencePlan<Variant>;
using SequencePlanner = qwen3_8::SequencePlanner<Variant>;
using RequestBasePlan = qwen3_8::RequestBasePlan<Variant>;
using RequestPlan     = qwen3_8::RequestPlan<Variant>;
using Program         = qwen3_8::Program<Variant>;

inline constexpr float kAttentionScale                   = Variant::attention_scale;
inline constexpr float kGdnScale                         = Variant::gdn_scale;
inline constexpr std::uint32_t kPrefillChunkAlignment    = Variant::prefill_chunk_alignment;
inline constexpr std::uint32_t kMaximumMtpDraftTokens    = Variant::maximum_mtp_draft_tokens;
inline constexpr std::uint32_t kMaximumDFlashDraftTokens = Variant::maximum_dflash_draft_tokens;
// Whether the drafter has a full-context layer, whose K/V lives in the paged backend cache. A
// drafter without one keeps only its sliding-window rings and reserves no backend KV.
inline constexpr bool kDFlashFullContext =
    Variant::supports_dflash && DFlashConfig::full_layers > 0;
// Routed-expert counters exist only for a sparse post-mixer: [phase=2][row][expert] U32, prefill
// first, one row per decoder layer and then one per MTP layer.
inline constexpr bool kRoutedExperts      = Variant::routed_experts > 0;
inline constexpr std::int32_t kRouteRows  = TextConfig::layers + TextConfig::mtp_layers;
inline constexpr std::size_t kRouteCells =
    kRoutedExperts ? 2U * static_cast<std::size_t>(kRouteRows) *
                         static_cast<std::size_t>(Variant::routed_experts)
                   : 0U;

inline std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity) {
    return Variant::ordinary_graph_profiles(capacity);
}

inline std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                             std::uint32_t draft_window) {
    return Variant::mtp_graph_profiles(capacity, draft_window);
}

inline std::vector<GraphExecutionProfile> dflash_graph_profiles(std::uint32_t capacity,
                                                                std::uint32_t draft_window,
                                                                std::uint32_t batch_size) {
    return Variant::dflash_graph_profiles(capacity, draft_window, batch_size);
}

} // namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS
