#pragma once

#include "ninfer/types.h"
#include "runtime/decision/decision.h"
#include "runtime/lora/slot_residency.h"
#include <ninfer/targets/muse_glimmer/frontend.h>
#include <ninfer/targets/muse_glimmer/runtime.h>
#include <ninfer/targets/muse_glimmer/startup_features.h>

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

namespace ninfer::targets::muse_glimmer_1_5_30b {

struct Package;

namespace detail {

struct Variant;

enum class WeightsProfile : std::uint8_t {
    Int4,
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

    friend struct muse_glimmer_1_5_30b::Package;
};

// What a load committed, for diagnostics and the load test.
struct LoadInventory {
    std::size_t device_bytes        = 0; // weights arena bytes in use
    std::size_t device_objects      = 0; // tensors in the device arena
    std::size_t mapped_host_bytes   = 0; // the token table
    std::size_t pinned_vision_bytes = 0; // dynamic Vision's staged weights
    bool artifact_has_assistant     = false;
    bool artifact_has_vision        = false;
    muse_glimmer::StartupFeatures features;
};

class LoadedModel {
public:
    ~LoadedModel();
    // Every device and mapped-host tensor the load committed (pinned dynamic Vision excluded).
    [[nodiscard]] std::span<const WeightObject> weight_table() const noexcept;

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

    friend struct muse_glimmer_1_5_30b::Package;
};

} // namespace detail

// The Muse Glimmer 1.5 30B package: its artifact identity and binder, and the Muse Glimmer
// family runtime instantiated over its Variant.
struct Package {
    static constexpr std::string_view model_id   = "muse-glimmer-1.5-30b";
    static constexpr std::string_view target_key = "muse_glimmer_1_5_30b";
    static constexpr std::string_view weights_id = "int4";
    static constexpr bool supports_decisions     = true;
    // Discovers generative, decision and embedding adapters for its registered site table
    // (impl/load/lora_bindings.cpp) and commits their slot bank at startup.
    static constexpr bool supports_lora          = true;
    // Serves embeddings through embedding adapters, whose head reads the final norm too.
    static constexpr bool supports_embeddings = true;
    // Generation scores its output tokens on request (ExecutionOptions::logprobs).
    static constexpr bool supports_logprobs       = true;
    static constexpr bool supports_routes         = false;
    static constexpr bool supports_expert_routing = false;
    static constexpr bool supports_dynamic_vision = true;
    static constexpr bool supports_dflash_vision  = true;
    // Device memory automatic KV sizing leaves unplanned when the caller names none.
    static constexpr std::size_t automatic_kv_headroom_bytes = 1024ULL * 1024ULL * 1024ULL;
    static constexpr DecisionLimits decision_limits          = runtime::decision::kLimits;
    // KV storage when the caller names none: the trained fractional Q4 global K/V.
    static constexpr KvCacheStorage default_kv_cache = KvCacheStorage::FractionalQ4Group32;
    // Presence of an optional region is decided by one probe object.
    static constexpr std::string_view vision_probe    = "vision/projection";
    static constexpr std::string_view assistant_probe = "assistant/feature_projection";

    using WeightsProfile  = detail::WeightsProfile;
    using LoadPlan        = detail::LoadPlan;
    using LoadedModel     = detail::LoadedModel;
    using FamilyTypes     = muse_glimmer::FamilyTypes;
    using Frontend        = muse_glimmer::Frontend;
    using PreparedPrompt  = muse_glimmer::PreparedPrompt;
    using OutputSession   = muse_glimmer::OutputSession;
    using SequencePlanner = muse_glimmer::SequencePlanner<detail::Variant>;
    using SequencePlan    = muse_glimmer::SequencePlan<detail::Variant>;
    using RequestBasePlan = muse_glimmer::RequestBasePlan<detail::Variant>;
    using RequestPlan     = muse_glimmer::RequestPlan<detail::Variant>;
    using Program         = muse_glimmer::Program<detail::Variant>;
    // Kept by the Engine across suspend, so a resumed Program rebuilds no pinned host staging.
    using ProgramHost = muse_glimmer::ProgramHost<detail::Variant>;

    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    [[nodiscard]] static WeightsProfile resolve_weights(const artifact::ArtifactIdentity& identity);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder, const EngineOptions& options,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder,
                                            muse_glimmer::StartupFeatures features,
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
    // Muse prompt boundaries are message blocks; the family has no prefix checkpoint policy.
    [[nodiscard]] static Frontend make_frontend(const LoadedModel& model,
                                                PrefixCheckpointPolicy prefix_checkpoint_policy);
    [[nodiscard]] static SequencePlanner
    make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                          WeightsProfile weights_profile, runtime::lora::StartupSlots lora = {});
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device,
                   std::string_view model_id, std::string_view weights_id,
                   std::span<const std::uint8_t> artifact_fingerprint, ProgramHost& host,
                   runtime::GraphCapture capture);
};

} // namespace ninfer::targets::muse_glimmer_1_5_30b
