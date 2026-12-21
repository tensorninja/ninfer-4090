#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include "runtime/contract/transient_region.h"
#include <ninfer/targets/qwen3_8/decision.h>
#include <ninfer/targets/qwen3_8/family_types.h>
#include <ninfer/targets/qwen3_8/frontend.h>
#include <ninfer/targets/qwen3_8/runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

struct DeviceContext;

namespace artifact {
class Binder;
class MaterializedArtifact;
struct ArtifactIdentity;
struct MaterializationPlan;
} // namespace artifact

namespace targets::qwen3_8_27b {

struct Package;

namespace detail {

struct Variant;

enum class WeightsProfile : std::uint8_t {
    GroupwiseInt,
    GroupwiseIntW8Endpoints,
    Nvfp4,
};

using Frontend       = qwen3_8::Frontend;
using PreparedPrompt = qwen3_8::PreparedPrompt;
using OutputSession  = qwen3_8::OutputSession;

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

    friend struct qwen3_8_27b::Package;
};

class LoadedModel {
public:
    ~LoadedModel();

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&&)                 = delete;
    LoadedModel& operator=(LoadedModel&&)      = delete;

private:
    class Impl;
    explicit LoadedModel(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend struct qwen3_8_27b::Package;
};

} // namespace detail

struct Package {
    static constexpr std::string_view model_id   = "qwen3.8-27b";
    static constexpr std::string_view target_key = "qwen3_8_27b";
    // Serves System One decisions through decision adapters of its LoRA pool. Mirrors the
    // package's `DecisionConfig::supported`, which the family schedule reads.
    static constexpr bool supports_decisions = true;
    static constexpr bool supports_lora      = true;
    // Serves embeddings through embedding adapters of its LoRA pool, on the decision route.
    static constexpr bool supports_embeddings = true;
    // Generation scores its output tokens on request (ExecutionOptions::logprobs).
    static constexpr bool supports_logprobs = true;
    static constexpr bool supports_routes   = false;
    // Dense: no routed experts to count.
    static constexpr bool supports_expert_routing = false;
    // Vision weights can live in pinned host memory and borrow KV pages per request, so an
    // unspecified Vision mode resolves to dynamic. Every artifact carries the Vision region.
    static constexpr bool supports_dynamic_vision   = true;
    static constexpr bool supports_dflash_vision    = false;
    // Device memory automatic KV sizing leaves unplanned when the caller names none.
    static constexpr std::size_t automatic_kv_headroom_bytes = 1024ULL * 1024ULL * 1024ULL;
    // KV storage when the caller names none.
    static constexpr KvCacheStorage default_kv_cache = KvCacheStorage::BFloat16;
    static constexpr std::string_view vision_probe  = "vision/merger/fc2";
    static constexpr DecisionLimits decision_limits = runtime::decision::kLimits;

    using FamilyTypes     = qwen3_8::FamilyTypes;
    using WeightsProfile  = detail::WeightsProfile;
    using LoadPlan        = detail::LoadPlan;
    using LoadedModel     = detail::LoadedModel;
    using Frontend        = detail::Frontend;
    using PreparedPrompt  = detail::PreparedPrompt;
    using OutputSession   = detail::OutputSession;
    using SequencePlanner = qwen3_8::SequencePlanner<detail::Variant>;
    using SequencePlan    = qwen3_8::SequencePlan<detail::Variant>;
    using RequestBasePlan = qwen3_8::RequestBasePlan<detail::Variant>;
    using RequestPlan     = qwen3_8::RequestPlan<detail::Variant>;
    using Program         = qwen3_8::Program<detail::Variant>;

    [[nodiscard]] static ModelSamplingDefaults sampling_defaults(std::string_view model);
    [[nodiscard]] static WeightsProfile resolve_weights(const artifact::ArtifactIdentity& identity);
    [[nodiscard]] static LoadPlan plan_load(artifact::Binder& binder, const EngineOptions& options,
                                            WeightsProfile weights_profile);
    [[nodiscard]] static std::unique_ptr<LoadedModel>
    construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized);
    // The pool spec depends on the weights profile: NVFP4 serves no GDN input-projection site.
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
                   std::span<const std::uint8_t> artifact_fingerprint);
};

} // namespace targets::qwen3_8_27b
} // namespace ninfer
