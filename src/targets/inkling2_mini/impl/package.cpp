#include <ninfer/targets/inkling2_mini/package.h>

#include "artifact/reader.h"
#include "targets/inkling2_mini/impl/load/bindings.h"
#include "targets/inkling2_mini/impl/load/lora_bindings.h"
#include "targets/inkling2_mini/impl/variant.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::inkling2_mini::detail {

static_assert(Package::supports_decisions == Variant::supports_decisions);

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

} // namespace ninfer::targets::inkling2_mini::detail

namespace ninfer::targets::inkling2_mini {
namespace {

// generation_config.json: do_sample with temperature 1.0 and no truncation. The template has no
// separate non-thinking sampling profile.
constexpr SamplingPreset kSampling{.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.0F};
constexpr ModelSamplingDefaults kDefaults{.thinking = kSampling, .non_thinking = kSampling};

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kDefaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.model_id == model_id && identity.weights_id == "native") {
        return WeightsProfile::Native;
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' is not supported by target '" + std::string(target_key) + "'");
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    return plan_load(binder, inkling2::startup_features(options), weights_profile);
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, inkling2::StartupFeatures features,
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
    return detail::LoadInventory{
        .device_bytes        = data.runtime.weights_arena->used(),
        .device_objects      = data.device_objects,
        .artifact_has_dspark = data.artifact_has_dspark,
        .artifact_has_vision = data.artifact_has_vision,
        .features            = data.runtime.features,
        .vocabulary          = data.tokenizer->vocab_size(),
    };
}

LoraAttachment Package::attach_lora(LoadedModel& model, const EngineOptions& options,
                                    DeviceContext& device) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    if (options.lora.directory.empty()) { return {}; }
    if (options.lora.slots == 0) {
        throw std::invalid_argument("a LoRA adapter directory needs at least one resident slot");
    }

    runtime::lora::Discovery discovery = runtime::lora::discover_pool(
        options.lora, detail::lora_pool_spec(),
        artifact::FingerprintCacheOptions{.directory = options.continuation_cache.directory,
                                          .cache_namespace =
                                              options.continuation_cache.cache_namespace});

    detail::LoadedModelData& data = model.impl_->data;
    data.lora_bank =
        std::make_unique<runtime::lora::Bank>(std::move(discovery), options.lora.slots, device);
    runtime::lora::Bank& bank = *data.lora_bank;
    data.runtime.lora         = detail::bind_lora_view(bank);

    LoraAttachment attachment;
    attachment.adapters.reserve(bank.pool().size());
    for (const runtime::lora::PoolEntry& entry : bank.pool()) {
        LoraAdapterInfo info{.name = entry.name, .kind = entry.kind, .rank = entry.rank};
        if (entry.kind == LoraAdapterKind::Decision) {
            info.temperature  = entry.decision.temperature;
            info.pointer_dim  = static_cast<std::uint32_t>(detail::DecisionConfig::pointer_dim);
            info.description  = entry.decision.description;
            info.release_date = entry.decision.release_date;
        }
        attachment.adapters.push_back(std::move(info));
    }
    attachment.rank         = bank.profile().rank;
    attachment.slots        = bank.slots();
    attachment.device_bytes = bank.device_bytes();
    attachment.file_bytes   = bank.pool_file_bytes();
    return attachment;
}

Package::Frontend Package::make_frontend(const LoadedModel& model, PrefixCheckpointPolicy) {
    const detail::LoadedModelData& data = model.impl().data;
    return inkling2::make_frontend(data.frontend, data.tokenizer, data.runtime.features);
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        WeightsProfile) {
    return inkling2::make_sequence_planner<detail::Variant>(device, options);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device,
                        std::string_view model_id, std::string_view weights_id,
                        std::span<const std::uint8_t> artifact_fingerprint) {
    return inkling2::create_program<detail::Variant>(model.impl().data.runtime, std::move(plan),
                                                     device, model_id, weights_id,
                                                     artifact_fingerprint);
}

} // namespace ninfer::targets::inkling2_mini
