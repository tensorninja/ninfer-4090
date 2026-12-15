#pragma once

#include <ninfer/targets/qwen4/frontend.h>
#include <ninfer/targets/qwen4/model_view.h>
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "core/tensor.h"
#include "ninfer/ops/sparse_moe.h"
#include "targets/qwen4_35b_a3b/impl/config.h"
#include "targets/qwen_vl/vision_weights.h"

#include <array>
#include <cstddef>
#include <memory>
#include <utility>

namespace ninfer::runtime::lora {
class Bank;
}

namespace ninfer::targets::qwen4_35b_a3b::detail {

inline constexpr std::size_t kTextLayers = TextConfig::layers;
inline constexpr std::size_t kQsaLayers  = TextConfig::qsa_layers;
inline constexpr std::size_t kGdnLayers  = TextConfig::gdn_layers;

struct GatedResidualPlan {
    artifact::ObjectHandle norm;
    artifact::ObjectHandle down;
    artifact::ObjectHandle up;
    artifact::ObjectHandle inject; // absent for a final mixer
};

struct MoePlan {
    artifact::ObjectHandle router_shared_gate;
    artifact::ObjectHandle routed_gate_up;
    artifact::ObjectHandle routed_down;
    artifact::ObjectHandle shared_gate_up;
    artifact::ObjectHandle shared_down;
};

struct QsaPlan {
    artifact::ObjectHandle query_key_gate_value_index;
    artifact::ObjectHandle query_norm;
    artifact::ObjectHandle key_norm;
    artifact::ObjectHandle index_query_norm;
    artifact::ObjectHandle index_key_norm;
    artifact::ObjectHandle output;
};

struct GdnPlan {
    artifact::ObjectHandle a_log;
    artifact::ObjectHandle dt_bias;
    artifact::ObjectHandle convolution;
    artifact::ObjectHandle a_b_projection;
    artifact::ObjectHandle query_key_value_z;
    artifact::ObjectHandle norm;
    artifact::ObjectHandle output;
};

struct TextLayerPlan {
    bool qsa = false;
    GatedResidualPlan attention_hc;
    QsaPlan attention{};
    GdnPlan gdn{};
    GatedResidualPlan moe_hc;
    MoePlan moe;
};

struct PlePlan {
    artifact::ObjectHandle key_projection;
    artifact::ObjectHandle value_projection;
    artifact::ObjectHandle key_norm;
    artifact::ObjectHandle query_norm;
    artifact::ObjectHandle conv_norm;
    artifact::ObjectHandle convolution;
    artifact::ObjectHandle table;
    artifact::NumericFormat table_format = artifact::NumericFormat::Q4G64_F16S;
};

struct MtpPlan {
    artifact::ObjectHandle embedding_norm;
    artifact::ObjectHandle hidden_norm;
    artifact::ObjectHandle embedding_projection;
    artifact::ObjectHandle hidden_projection;
    GatedResidualPlan attention_hc;
    QsaPlan attention;
    GatedResidualPlan moe_hc;
    MoePlan moe;
    GatedResidualPlan final_mixer;
};

// The Vision encoder: placed on the device (`on`), pinned in host RAM (`dynamic`), or validated
// in place (`off`).
struct VisionBindingPlan {
    qwen_vl::VisionBackbonePlan backbone;
    qwen_vl::VisionMergerInputPlan merger_input;
    artifact::ObjectHandle merger_fc2;
    artifact::ObjectHandle merger_fc2_bias;
    qwen_vl::VisionMergerNormPlan merger_norm;
};

// The complete binding. MTP objects are materialized only with MTP enabled, Vision objects only
// with Vision.
struct BindingPlan {
    qwen4::FrontendResourcePlan frontend;
    qwen4::StartupFeatures features;
    artifact::ObjectHandle token_embedding;
    std::array<TextLayerPlan, kTextLayers> text_layers;
    PlePlan ple;
    GatedResidualPlan final_mixer;
    artifact::ObjectHandle output_head;
    MtpPlan mtp;
    VisionBindingPlan vision;
};

struct ArtifactLoadPlan {
    BindingPlan bindings;
    artifact::MaterializationPlan materialization;
};

// `releasable_experts` places the routed experts of every bound layer as ReleasableDevice.
[[nodiscard]] ArtifactLoadPlan
bind_artifact(artifact::Binder& binder, qwen4::StartupFeatures features, bool releasable_experts);

// ---------------------------------------------------------------------------- leaf payloads

// The QSA input projection: the first 9216 rows are [query | key | gate | value] (the registered
// attn_input_proj parent), the last 640 the indexer's four query heads and raw key.
struct AttentionProjectionPayload {
    Weight query_key_gate_value;
    Weight index;
};

struct GdnProjectionPayload {
    Tensor a_log;
    Tensor dt_bias;
    Weight a_b_projection;
    Weight query_key_value_z;
};

struct SparseMoePayload {
    ops::SparseMoeWeights op;
};

struct RuntimeModelView : qwen4::ModelView<AttentionProjectionPayload, GdnProjectionPayload,
                                           SparseMoePayload, kQsaLayers, kGdnLayers> {
    // `dynamic`: the pinned encoder objects and their binding, rebound over each lease.
    const artifact::MaterializedArtifact* vision_source = nullptr;
    VisionBindingPlan vision_binding;
    [[nodiscard]] qwen_vl::VisionWeights bind_vision(DeviceSpan dst) const;
};

class LoadedModelData {
public:
    LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized);
    // Out of line because `runtime::lora::Bank` is incomplete here.
    ~LoadedModelData();

    LoadedModelData(const LoadedModelData&)            = delete;
    LoadedModelData& operator=(const LoadedModelData&) = delete;
    LoadedModelData(LoadedModelData&&)                 = delete;
    LoadedModelData& operator=(LoadedModelData&&)      = delete;

    artifact::MaterializedArtifact backing;
    qwen4::FrontendResources frontend;
    RuntimeModelView runtime;
    // The adapter bank, committed at startup before KV capacity is resolved; absent without a
    // pool. `runtime.lora` views it.
    std::unique_ptr<ninfer::runtime::lora::Bank> lora_bank;
};

class LoadedModel::Impl {
public:
    Impl(WeightsProfile weights_profile_in, BindingPlan plan,
         artifact::MaterializedArtifact materialized)
        : weights_profile(weights_profile_in), data(std::move(plan), std::move(materialized)) {}

    WeightsProfile weights_profile;
    LoadedModelData data;
};

} // namespace ninfer::targets::qwen4_35b_a3b::detail
