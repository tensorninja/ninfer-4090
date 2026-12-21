#pragma once

#include "ninfer/types.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "runtime/lora/slot_residency.h"
#include <ninfer/targets/qwen4/frontend.h>
#include <ninfer/targets/qwen4/runtime.h>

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

namespace targets::qwen4_35b_a3b {

struct Package;

namespace detail {

struct Variant;

enum class WeightsProfile : std::uint8_t {
    GroupwiseInt,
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

    friend struct qwen4_35b_a3b::Package;
};

class LoadedModel {
public:
    ~LoadedModel();
    [[nodiscard]] std::span<const WeightObject> weight_table() const noexcept;
    // The routed experts when EngineOptions::releasable_weights is set; zero bytes otherwise.
    // Release only while no device work reads them; restore throws, still released, when the
    // device lacks memory.
    [[nodiscard]] std::uint64_t releasable_weight_bytes() const noexcept;
    void release_weights() noexcept;
    void restore_weights(DeviceContext& device);

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&&)                 = delete;
    LoadedModel& operator=(LoadedModel&&)      = delete;

    class Impl;
    // The populated model view (tests drive the family Program through it).
    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

private:
    explicit LoadedModel(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend struct qwen4_35b_a3b::Package;
};

} // namespace detail

struct Package {
    static constexpr std::string_view model_id   = "qwen4-35b-a3b";
    static constexpr std::string_view target_key = "qwen4_35b_a3b";
    // Serves System One decisions through decision adapters of its LoRA pool, whose pointer head
    // reads the final mixer's output (readout `final_mixer`).
    static constexpr bool supports_decisions     = true;
    // Discovers generative, decision and embedding adapters for its registered site table
    // (impl/load/lora_bindings.cpp) and commits their slot bank at startup.
    static constexpr bool supports_lora          = true;
    // Serves embeddings through embedding adapters, whose head also reads the final mixer.
    static constexpr bool supports_embeddings    = true;
    // Generation scores its output tokens on request (ExecutionOptions::logprobs).
    static constexpr bool supports_logprobs      = true;
    static constexpr bool supports_routes        = true;
    // Counts the experts each Text layer routes to (Program expert_routing_*).
    static constexpr bool supports_expert_routing = true;
    // Auto resolves Vision to `dynamic` when the lease and an image prompt fit the planned KV pool.
    static constexpr bool supports_dynamic_vision  = true;
    static constexpr bool supports_dflash_vision   = false;
    // Device memory automatic KV sizing leaves unplanned when the caller names none. Lower than
    // the other targets' 1 GiB so eight lanes with MTP, two adapter slots and a 262,144-position
    // rk4v4 context start on 24 GB.
    static constexpr std::size_t automatic_kv_headroom_bytes = 176ULL * 1024ULL * 1024ULL;
    // KV storage when the caller names none.
    static constexpr KvCacheStorage default_kv_cache = KvCacheStorage::BFloat16;
    static constexpr std::string_view vision_probe = "vision/merger/fc2";
    static constexpr DecisionLimits decision_limits = runtime::decision::kLimits;

    using FamilyTypes     = qwen4::FamilyTypes;
    using WeightsProfile  = detail::WeightsProfile;
    using LoadPlan        = detail::LoadPlan;
    using LoadedModel     = detail::LoadedModel;
    using Frontend        = qwen4::Frontend;
    using PreparedPrompt  = qwen4::PreparedPrompt;
    using OutputSession   = qwen4::GenerationOutput;
    using SequencePlanner = qwen4::SequencePlanner<detail::Variant>;
    using SequencePlan    = qwen4::SequencePlan<detail::Variant>;
    using RequestBasePlan = qwen4::RequestBasePlan<detail::Variant>;
    using RequestPlan     = qwen4::RequestPlan<detail::Variant>;
    using Program         = qwen4::Program<detail::Variant>;
    // Kept by the Engine across suspend, so a resumed Program rebuilds no pinned host staging.
    using ProgramHost = qwen4::ProgramHost<detail::Variant>;

    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    [[nodiscard]] static WeightsProfile resolve_weights(const artifact::ArtifactIdentity& identity);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder, const EngineOptions& options,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static std::unique_ptr<LoadedModel>
    construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized);
    [[nodiscard]] static runtime::lora::Discovery discover_lora(const EngineOptions& options,
                                                                WeightsProfile weights_profile);
    [[nodiscard]] static LoraAttachment
    attach_lora(LoadedModel& model, runtime::lora::Discovery discovery, DeviceContext& device);
    // The bank attach_lora committed, which outlives every Program; null without a pool.
    [[nodiscard]] static runtime::lora::Bank* lora_bank(LoadedModel& model) noexcept;
    [[nodiscard]] static Frontend make_frontend(
        const LoadedModel& model,
        PrefixCheckpointPolicy prefix_checkpoint_policy = PrefixCheckpointPolicy::RollingTool);
    [[nodiscard]] static SequencePlanner
    make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                          WeightsProfile weights_profile, runtime::lora::StartupSlots lora = {});
    [[nodiscard]] static std::unique_ptr<Program>
    create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device,
                   std::string_view model_id, std::string_view weights_id,
                   std::span<const std::uint8_t> artifact_fingerprint, ProgramHost& host,
                   runtime::GraphCapture capture);
};

} // namespace targets::qwen4_35b_a3b
} // namespace ninfer
