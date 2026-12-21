#pragma once

#include "ninfer/types.h"
#include <ninfer/targets/inkling2/frontend.h>
#include <ninfer/targets/inkling2/runtime.h>
#include <ninfer/targets/inkling2/startup_features.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace ninfer {

struct DeviceContext;

namespace artifact {
class Binder;
class MaterializedArtifact;
struct ArtifactIdentity;
struct MaterializationPlan;
} // namespace artifact

} // namespace ninfer

namespace ninfer::targets::inkling2_mini {

struct Package;

namespace detail {

struct Variant;

enum class WeightsProfile : std::uint8_t {
    Native,
};

class LoadPlan {
public:
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    ~LoadPlan();

    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;

private:
    class Impl;
    explicit LoadPlan(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend struct inkling2_mini::Package;
};

// What a load committed, for diagnostics and the load test.
struct LoadInventory {
    std::size_t device_bytes   = 0; // weights arena bytes in use
    std::size_t device_objects = 0; // tensors bound for upload
    bool artifact_has_dspark   = false;
    bool artifact_has_vision   = false;
    inkling2::StartupFeatures features;
    std::size_t vocabulary = 0; // tokenizer's real tokens
};

class LoadedModel {
public:
    ~LoadedModel();

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&&)                 = delete;
    LoadedModel& operator=(LoadedModel&&)      = delete;

    // Package-private storage: the binder and the family runtime read it through the package.
    class Impl;

    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

private:
    explicit LoadedModel(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend struct inkling2_mini::Package;
};

} // namespace detail

// The Inkling 2 Mini package: its artifact identity and binder, and the Inkling2 family runtime
// instantiated over its Variant.
struct Package {
    static constexpr std::string_view model_id   = "inkling-2-mini";
    static constexpr std::string_view target_key = "inkling2_mini";
    // Mirrors the Variant's `supports_decisions`, which the family runtime reads.
    static constexpr bool supports_decisions        = true;
    static constexpr bool supports_lora             = true;
    // Serves embeddings through embedding adapters of its LoRA pool, on the decision route.
    static constexpr bool supports_embeddings = true;
    // Generation scores its output tokens on request (ExecutionOptions::logprobs).
    static constexpr bool supports_logprobs = true;
    static constexpr bool supports_routes   = false;
    // Counts the experts each visit routes to (Program expert_routing_*).
    static constexpr bool supports_expert_routing = true;
    // An unspecified Vision mode resolves to dynamic when the artifact carries the optional Vision
    // region, whose presence this object decides.
    static constexpr bool supports_dynamic_vision   = true;
    static constexpr bool supports_dflash_vision    = false;
    // Device memory automatic KV sizing leaves unplanned when the caller names none.
    static constexpr std::size_t automatic_kv_headroom_bytes = 1024ULL * 1024ULL * 1024ULL;
    // KV storage when the caller names none.
    static constexpr KvCacheStorage default_kv_cache = KvCacheStorage::BFloat16;
    static constexpr std::string_view vision_probe  = "vision/proj_out/weight";
    static constexpr DecisionLimits decision_limits = runtime::decision::kLimits;

    using WeightsProfile = detail::WeightsProfile;
    using LoadPlan       = detail::LoadPlan;
    using LoadedModel    = detail::LoadedModel;
    using FamilyTypes     = inkling2::FamilyTypes;
    using Frontend        = inkling2::Frontend;
    using PreparedPrompt  = inkling2::PreparedPrompt;
    using OutputSession   = inkling2::OutputSession;
    using SequencePlanner = inkling2::SequencePlanner<detail::Variant>;
    using SequencePlan    = inkling2::SequencePlan<detail::Variant>;
    using RequestBasePlan = inkling2::RequestBasePlan<detail::Variant>;
    using RequestPlan     = inkling2::RequestPlan<detail::Variant>;
    using Program         = inkling2::Program<detail::Variant>;

    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    [[nodiscard]] static WeightsProfile resolve_weights(const artifact::ArtifactIdentity& identity);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder, const EngineOptions& options,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder,
                                            inkling2::StartupFeatures features,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static std::unique_ptr<LoadedModel>
    construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized);
    [[nodiscard]] static detail::LoadInventory inventory(const LoadedModel& model);
    [[nodiscard]] static runtime::lora::Discovery discover_lora(const EngineOptions& options,
                                                                WeightsProfile weights_profile);
    [[nodiscard]] static LoraAttachment
    attach_lora(LoadedModel& model, runtime::lora::Discovery discovery, DeviceContext& device);
    // The bank attach_lora committed, which outlives every Program; null without a pool.
    [[nodiscard]] static runtime::lora::Bank* lora_bank(LoadedModel& model) noexcept;
    // Inkling2 has no prefix checkpoint policy: its prompt boundaries are template blocks.
    [[nodiscard]] static Frontend make_frontend(const LoadedModel& model,
                                                PrefixCheckpointPolicy prefix_checkpoint_policy);
    [[nodiscard]] static SequencePlanner
    make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                          WeightsProfile weights_profile, runtime::lora::StartupSlots lora = {});
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device,
                   std::string_view model_id, std::string_view weights_id,
                   std::span<const std::uint8_t> artifact_fingerprint);
};

} // namespace ninfer::targets::inkling2_mini
