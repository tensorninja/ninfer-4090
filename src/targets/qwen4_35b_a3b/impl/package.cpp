#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include "artifact/reader.h"
#include "core/device.h"
#include "runtime/lora/bank.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#include "targets/qwen4_35b_a3b/impl/load/lora_bindings.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4_35b_a3b::detail {

static_assert(Package::supports_decisions == Variant::supports_decisions);
static_assert(Package::supports_lora == Variant::supports_lora);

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

std::uint64_t LoadedModel::releasable_weight_bytes() const noexcept {
    return impl_->data.backing.releasable_bytes();
}

void LoadedModel::release_weights() noexcept { impl_->data.backing.release_releasable(); }

void LoadedModel::restore_weights(DeviceContext& device) {
    impl_->data.backing.restore_releasable(device.load_stream);
}

} // namespace ninfer::targets::qwen4_35b_a3b::detail

namespace ninfer::targets::qwen4_35b_a3b {

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return qwen4::kSamplingDefaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.model_id == model_id && identity.weights_id == "groupwise-int") {
        return WeightsProfile::GroupwiseInt;
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' is not supported by target '" + std::string(target_key) + "'");
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    return LoadPlan(std::make_unique<LoadPlan::Impl>(
        weights_profile, detail::bind_artifact(binder, qwen4::startup_features(options),
                                               options.releasable_weights)));
}

std::unique_ptr<Package::LoadedModel>
Package::construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("target load plan is empty"); }
    auto impl = std::make_unique<LoadedModel::Impl>(
        plan.impl_->weights_profile, std::move(plan.impl_->plan.bindings), std::move(materialized));
    plan.impl_.reset();
    return std::unique_ptr<LoadedModel>(new LoadedModel(std::move(impl)));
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
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    const qwen4::StartupFeatures& features = model.impl_->data.runtime.features;
    return qwen4::make_frontend(model.impl_->data.frontend, features.vision,
                                features.vision_max_tokens);
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        WeightsProfile,
                                                        runtime::lora::StartupSlots lora) {
    return qwen4::make_sequence_planner<detail::Variant>(device, options, lora);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device,
                        std::string_view model_id, std::string_view weights_id,
                        std::span<const std::uint8_t> artifact_fingerprint, ProgramHost& host,
                        runtime::GraphCapture capture) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    return qwen4::create_program<detail::Variant>(model.impl_->data.runtime, std::move(plan),
                                                  device, model_id, weights_id,
                                                  artifact_fingerprint, host, capture);
}

} // namespace ninfer::targets::qwen4_35b_a3b
