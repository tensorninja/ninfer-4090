#pragma once

#include "ninfer/types.h"
#include <ninfer/targets/inkling2/startup_features.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

namespace ninfer::artifact {
class Binder;
class MaterializedArtifact;
struct ArtifactIdentity;
struct MaterializationPlan;
} // namespace ninfer::artifact

namespace ninfer::targets::inkling2_mini {

struct Package;

namespace detail {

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

// The Inkling 2 Mini package. Its family runtime has no Program yet, so this package exposes no
// `Program`, `Frontend` or `SequencePlanner`: the registry loads and validates the artifact and
// stops at that boundary (plans/2026-11-21-inkling2-runtime.md).
struct Package {
    static constexpr std::string_view model_id   = "inkling-2-mini";
    static constexpr std::string_view target_key = "inkling2_mini";
    static constexpr bool supports_decisions     = false;
    static constexpr bool supports_lora          = false;
    static constexpr DecisionLimits decision_limits{};

    using WeightsProfile = detail::WeightsProfile;
    using LoadPlan       = detail::LoadPlan;
    using LoadedModel    = detail::LoadedModel;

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
};

} // namespace ninfer::targets::inkling2_mini
