#pragma once

#include <ninfer/targets/inkling2/frontend_resources.h>
#include <ninfer/targets/inkling2/model_view.h>
#include <ninfer/targets/inkling2/startup_features.h>
#include <ninfer/targets/inkling2_mini/package.h>

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "core/tensor.h"
#include "runtime/lora/bank.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"
#include "targets/inkling2_mini/impl/config.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::targets::inkling2_mini::detail {

// Leaf payloads. The family passes them back unopened to this package's leaves.

// Grouped BF16 input projections of one attention visit and its output projection. Every
// matrix is a contiguous BF16_CTRL Weight in checkpoint [N,K] orientation.
struct SlidingProjectionPayload {
    Weight query;    // [3072,2304]
    Weight key;      // [1024,2304]
    Weight value;    // [1024,2304]
    Weight relative; // [384,2304]
    Weight gate;     // [3072,2304]
    Weight sink;     // [24,2304]
    Weight output;   // [2304,3072]
};

// A global layer also projects the per-token, per-head dynamic conv taps of k and v.
struct GlobalProjectionPayload {
    SlidingProjectionPayload common;
    Weight key_taps;   // [32,2304]
    Weight value_taps; // [32,2304]
};

// One stream's rank-64 controller, in the checkpoint's row-major orientation.
struct ControllerStream {
    Tensor down;   // BF16 [4608, 64]: row-major [64][4608]
    Tensor gain;   // BF16 [64, 2304]: row-major [2304][64]
    Tensor forget; // BF16 [64, 2304]
};

// Streams in the family's loop order: attn, k, v, mlp.
struct LoopControllerPayload {
    std::array<ControllerStream, TextConfig::loop_streams> streams;
};

enum class ExpertCodec : std::uint8_t {
    Nvfp4,
    Mxfp8,
};

// One native expert projection bank. The fields are the block-scaled experts Op's bank: NVFP4
// codes U8 [K/2,N,E] (two E2M1 codes per byte, low nibble first), E4M3 scales [K/16,N,E], FP32
// amax [E] and denominator [1]; MXFP8 codes E4M3 [K,N,E], UE8M0 scales U8 [K/32,N,E] and empty
// outer planes.
struct ExpertPlanes {
    Tensor codes;
    Tensor scales;
    Tensor amax;
    Tensor denominator;
};

struct PostMixerPayload {
    Tensor router_weight; // BF16 [2304,128]
    Tensor router_bias;   // FP32 [128]
    ExpertCodec codec = ExpertCodec::Nvfp4;
    ExpertPlanes gate_up; // N=2304 (gate/up interleaved by row), K=2304
    ExpertPlanes down;    // N=2304, K=1152
};

struct LeafTypes {
    using TextConfig                        = detail::TextConfig;
    using DSparkConfig                      = detail::DSparkConfig;
    using VisionConfig                      = detail::VisionConfig;
    using DecisionConfig                    = detail::DecisionConfig;
    using SlidingAttentionProjectionWeights = SlidingProjectionPayload;
    using GlobalAttentionProjectionWeights  = GlobalProjectionPayload;
    using LoopControllerWeights             = LoopControllerPayload;
    using PostMixerWeights                  = PostMixerPayload;
};

struct RuntimeModelView : inkling2::ModelView<LeafTypes> {
    const artifact::MaterializedArtifact* vision_source = nullptr;
    std::vector<artifact::ObjectHandle> vision_objects;
    Vision bind_vision(DeviceSpan dst) const;
};

// Every bound object in binding order. The materialization pass walks the same schema in the same
// order, so the handles need no per-field plan structure.
struct BindingPlan {
    inkling2::FrontendResourcePlan frontend;
    inkling2::StartupFeatures features;
    bool artifact_has_dspark = false;
    bool artifact_has_vision = false;
    std::vector<artifact::ObjectHandle> vision_objects;
    std::vector<artifact::ObjectHandle> device_objects;
};

struct ArtifactLoadPlan {
    BindingPlan bindings;
    artifact::MaterializationPlan materialization;
};

[[nodiscard]] ArtifactLoadPlan bind_artifact(artifact::Binder& binder,
                                             inkling2::StartupFeatures features);

class LoadedModelData {
public:
    LoadedModelData(const BindingPlan& plan, artifact::MaterializedArtifact materialized);

    LoadedModelData(const LoadedModelData&)            = delete;
    LoadedModelData& operator=(const LoadedModelData&) = delete;
    LoadedModelData(LoadedModelData&&)                 = delete;
    LoadedModelData& operator=(LoadedModelData&&)      = delete;

    artifact::MaterializedArtifact backing;
    inkling2::FrontendResources frontend;
    // Built at load, so an artifact whose embedded tokenizer disagrees with the configuration is
    // refused before any request.
    std::shared_ptr<const inkling2::frontend_internal::Tokenizer> tokenizer;
    RuntimeModelView runtime;
    bool artifact_has_dspark   = false;
    bool artifact_has_vision   = false;
    std::size_t device_objects = 0;
    // The resident adapter slabs, present when the Engine was started with a LoRA pool.
    std::unique_ptr<runtime::lora::Bank> lora_bank;
};

class LoadedModel::Impl {
public:
    Impl(WeightsProfile weights_profile_in, const BindingPlan& plan,
         artifact::MaterializedArtifact materialized)
        : weights_profile(weights_profile_in), data(plan, std::move(materialized)) {}

    WeightsProfile weights_profile;
    LoadedModelData data;
};

} // namespace ninfer::targets::inkling2_mini::detail
