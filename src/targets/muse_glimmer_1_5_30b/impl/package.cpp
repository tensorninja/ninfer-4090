#include <ninfer/targets/muse_glimmer_1_5_30b/package.h>

#include "artifact/reader.h"
#include "core/device.h"
#include "runtime/lora/bank.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/lora_bindings.h"
#include "targets/muse_glimmer_1_5_30b/impl/variant.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

class LoadPlan::Impl {
public:
    Impl(WeightsProfile weights_profile_in, ArtifactLoadPlan target_plan)
        : weights_profile(weights_profile_in), plan(std::move(target_plan)) {}

    WeightsProfile weights_profile;
    ArtifactLoadPlan plan;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    if (impl_ == nullptr) { throw std::logic_error("target load plan is empty"); }
    return impl_->plan.materialization;
}

LoadedModel::LoadedModel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

LoadedModel::~LoadedModel() = default;

std::span<const WeightObject> LoadedModel::weight_table() const noexcept {
    return impl_->data.backing.weight_table();
}

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail

namespace ninfer::targets::muse_glimmer_1_5_30b {
namespace {

// generation_config.json: do_sample with temperature 1.0, top_k 64 and top_p 0.95. The chat
// template has no separate non-thinking sampling profile.
constexpr SamplingPreset kSampling{.temperature = 1.0F, .top_k = 64, .top_p = 0.95F, .min_p = 0.0F};
constexpr ModelSamplingDefaults kDefaults{.thinking = kSampling, .non_thinking = kSampling};

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kDefaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.model_id == model_id && identity.weights_id == weights_id) {
        return WeightsProfile::Int4;
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' is not supported by target '" + std::string(target_key) + "'");
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    return plan_load(binder, muse_glimmer::startup_features(options), weights_profile);
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder,
                                     muse_glimmer::StartupFeatures features,
                                     WeightsProfile weights_profile) {
    return LoadPlan(
        std::make_unique<LoadPlan::Impl>(weights_profile, detail::bind_artifact(binder, features)));
}

std::unique_ptr<Package::LoadedModel>
Package::construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("target load plan is empty"); }
    auto impl = std::make_unique<LoadedModel::Impl>(
        plan.impl_->weights_profile, plan.impl_->plan.bindings, std::move(materialized));
    plan.impl_.reset();
    return std::unique_ptr<LoadedModel>(new LoadedModel(std::move(impl)));
}

detail::LoadInventory Package::inventory(const LoadedModel& model) {
    const detail::LoadedModelData& data = model.impl().data;
    const PinnedHostBuffer* pinned      = data.backing.pinned_tensors();
    return detail::LoadInventory{
        .device_bytes           = data.runtime.weights_arena->used(),
        .device_objects         = data.device_objects,
        .mapped_host_bytes      = data.backing.stats().mapped_host_bytes,
        .pinned_vision_bytes    = pinned == nullptr ? 0 : pinned->size(),
        .artifact_has_assistant = data.artifact_has_assistant,
        .artifact_has_vision    = data.artifact_has_vision,
        .features               = data.runtime.features,
    };
}

runtime::lora::Discovery Package::discover_lora(const EngineOptions& options,
                                                WeightsProfile weights_profile) {
    return runtime::lora::discover_pool(
        options.lora, detail::lora_pool_spec(weights_profile),
        artifact::FingerprintCacheOptions{.directory = options.continuation_cache.directory,
                                          .cache_namespace =
                                              options.continuation_cache.cache_namespace});
}

runtime::lora::Bank* Package::lora_bank(LoadedModel& model) noexcept {
    return model.impl_->data.lora_bank.get();
}

LoraAttachment Package::attach_lora(LoadedModel& model, runtime::lora::Discovery discovery,
                                    DeviceContext& device) {
    if (discovery.pool.empty()) { return {}; }
    detail::LoadedModelData& data = model.impl_->data;
    data.lora_bank            = std::make_unique<runtime::lora::Bank>(std::move(discovery), device);
    runtime::lora::Bank& bank = *data.lora_bank;

    data.runtime.lora = detail::bind_lora_view(bank, model.impl_->weights_profile);

    LoraAttachment attachment;
    attachment.adapters     = runtime::lora::adapter_infos(bank);
    attachment.rank         = bank.profile().rank;
    attachment.slots        = bank.slots();
    attachment.device_bytes = bank.device_bytes();
    attachment.file_bytes   = bank.pool_file_bytes();
    return attachment;
}

Package::Frontend Package::make_frontend(const LoadedModel& model, PrefixCheckpointPolicy) {
    const auto& data     = model.impl().data;
    const auto& features = data.runtime.features;
    return Frontend(data.frontend.tokenizer(), features.vision, data.frontend.processor_config_json,
                    features.vision_max_tokens);
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        WeightsProfile,
                                                        runtime::lora::StartupSlots lora) {
    return muse_glimmer::make_sequence_planner<detail::Variant>(device, options, lora);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device,
                        std::string_view model_id, std::string_view weights_id,
                        std::span<const std::uint8_t> artifact_fingerprint, ProgramHost& host,
                        runtime::GraphCapture capture) {
    return muse_glimmer::create_program<detail::Variant>(model.impl().data.runtime, std::move(plan),
                                                         device, model_id, weights_id,
                                                         artifact_fingerprint, host, capture);
}

} // namespace ninfer::targets::muse_glimmer_1_5_30b
