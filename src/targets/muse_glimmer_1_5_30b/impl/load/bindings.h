#pragma once

#include <ninfer/targets/muse_glimmer/model_view.h>
#include <ninfer/targets/muse_glimmer/startup_features.h>
#include <ninfer/targets/muse_glimmer_1_5_30b/package.h>

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "core/tensor.h"
#include "targets/muse_glimmer_1_5_30b/impl/config.h"
#include "text/byte_level_bpe.h"

#include <memory>
#include <string>
#include <vector>

namespace ninfer::runtime::lora {
class Bank;
}

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

// Leaf payloads. The family passes them back unopened to this package's leaves. Every
// projection is a Q4G256_F16SO affine-n8-k128-v1 Weight in checkpoint [N,K] orientation, read
// by the fractional linear Op (per-token INT8 activations for the target, BF16 for the
// assistant).
struct AttentionProjectionPayload {
    Weight query;  // [4096,6656], half-split rows per head
    Weight key;    // [256,6656], half-split rows per head
    Weight value;  // [256,6656]
    Weight gate;   // [4096,6656], one sigmoid gate per query element
    Weight output; // [6656,4096]
};

struct FeedForwardPayload {
    Weight gate; // [19968,6656]
    Weight up;   // [19968,6656]
    Weight down; // [6656,19968]
};

struct AssistantProjectionPayload {
    Weight query;  // [4096,6656], half-split rows per head
    Weight key;    // [1024,6656], half-split rows per head
    Weight value;  // [1024,6656]
    Weight output; // [6656,4096]
    Weight gate;   // [19968,6656]
    Weight up;     // [19968,6656]
    Weight down;   // [6656,19968]
};

struct LeafTypes {
    using TextConfig                 = detail::TextConfig;
    using AssistantConfig            = detail::AssistantConfig;
    using VisionConfig               = detail::VisionConfig;
    using DecisionConfig             = detail::DecisionConfig;
    using AttentionProjectionWeights = AttentionProjectionPayload;
    using FeedForwardWeights         = FeedForwardPayload;
    using AssistantProjectionWeights = AssistantProjectionPayload;
};

struct RuntimeModelView : muse_glimmer::ModelView<LeafTypes> {
    // Dynamic Vision: the staged objects, uploaded on demand by bind_vision.
    const artifact::MaterializedArtifact* vision_source = nullptr;
    std::vector<artifact::ObjectHandle> vision_objects;
    // The Vision weights as they read once the staged objects are uploaded to `dst`.
    [[nodiscard]] Vision bind_vision(DeviceSpan dst) const;
};

// The five host-resident frontend resources, under their checkpoint file names.
struct FrontendResourcePlan {
    artifact::ObjectHandle tokenizer_json;
    artifact::ObjectHandle tokenizer_config_json;
    artifact::ObjectHandle chat_template_jinja;
    artifact::ObjectHandle generation_config_json;
    artifact::ObjectHandle processor_config_json;
};

struct FrontendResourceBytes {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::string processor_config_json;

    // The views the family frontend's tokenizer reads; valid while this value lives.
    [[nodiscard]] text::TokenizerResources tokenizer() const noexcept {
        return {tokenizer_json, tokenizer_config_json, generation_config_json};
    }
};

// Every bound object in binding order. The materialization pass walks the same schema in the same
// order, so the handles need no per-field plan structure.
struct BindingPlan {
    FrontendResourcePlan frontend;
    muse_glimmer::StartupFeatures features;
    bool artifact_has_assistant = false;
    bool artifact_has_vision    = false;
    artifact::ObjectHandle embedding;
    std::vector<artifact::ObjectHandle> device_objects;
    std::vector<artifact::ObjectHandle> assistant_objects;
    std::vector<artifact::ObjectHandle> vision_objects;
};

struct ArtifactLoadPlan {
    BindingPlan bindings;
    artifact::MaterializationPlan materialization;
};

// Validates the complete inventory: Text always, and each optional region whose probe object is
// present, whether or not `features` enables it. A requested region the artifact lacks is an
// error. The token table is mapped host memory; Vision is pinned host memory under dynamic
// Vision; everything else enabled is device memory.
[[nodiscard]] ArtifactLoadPlan bind_artifact(artifact::Binder& binder,
                                             muse_glimmer::StartupFeatures features);

class LoadedModelData {
public:
    LoadedModelData(const BindingPlan& plan, artifact::MaterializedArtifact materialized);
    // Out of line because `runtime::lora::Bank` is incomplete here.
    ~LoadedModelData();

    LoadedModelData(const LoadedModelData&)            = delete;
    LoadedModelData& operator=(const LoadedModelData&) = delete;
    LoadedModelData(LoadedModelData&&)                 = delete;
    LoadedModelData& operator=(LoadedModelData&&)      = delete;

    artifact::MaterializedArtifact backing;
    FrontendResourceBytes frontend;
    RuntimeModelView runtime;
    bool artifact_has_assistant = false;
    bool artifact_has_vision    = false;
    std::size_t device_objects  = 0;
    // The adapter bank, committed at startup before KV capacity is resolved; absent without a
    // pool. `runtime.lora` views it.
    std::unique_ptr<ninfer::runtime::lora::Bank> lora_bank;
};

class LoadedModel::Impl {
public:
    Impl(WeightsProfile weights_profile_in, const BindingPlan& plan,
         artifact::MaterializedArtifact materialized)
        : weights_profile(weights_profile_in), data(plan, std::move(materialized)) {}

    WeightsProfile weights_profile;
    LoadedModelData data;
};

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
