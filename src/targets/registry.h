#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include "runtime/engine/request_memory.h"
#if NINFER_BUILD_QWEN3_8_27B
#    include <ninfer/targets/qwen3_8_27b/package.h>
#endif
#if NINFER_BUILD_QWEN3_6_35B_A3B
#    include <ninfer/targets/qwen3_6_35b_a3b/package.h>
#endif
#if NINFER_BUILD_INKLING2_MINI
#    include <ninfer/targets/inkling2_mini/package.h>
#endif
#if NINFER_BUILD_QWEN4_35B_A3B
#    include <ninfer/targets/qwen4_35b_a3b/package.h>
#endif
#if NINFER_BUILD_MUSE_GLIMMER_1_5_30B
#    include <ninfer/targets/muse_glimmer_1_5_30b/package.h>
#endif

#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>

namespace ninfer {

struct DeviceContext;

namespace targets {

// A package's Program host staging, kept across suspend (Package::ProgramHost); packages without
// one rebuild all of a Program's host state.
template <class Target>
struct ProgramHostOf {
    using type = std::monostate;
};

template <class Target>
    requires requires { typename Target::ProgramHost; }
struct ProgramHostOf<Target> {
    using type = typename Target::ProgramHost;
};

// The loaded model, frontend and Program host staging outlive any one execution of the frozen
// startup plan.
template <class Target>
struct TargetInstance {
    using Package = Target;

    std::unique_ptr<typename Target::LoadedModel> model;
    typename Target::Frontend frontend;
    const typename Target::WeightsProfile weights_profile;
    const runtime::lora::StartupSlots lora;
    const std::uint32_t capacity;
    runtime::KvCapacityResolution kv_capacity_resolution;
    // Declared before the Program that borrows it.
    typename ProgramHostOf<Target>::type program_host{};
    std::optional<runtime::RequestMemory> request_memory;
    std::unique_ptr<typename Target::Program> program;

    // Startup builds with GraphCapture::Eager, resume with Deferred.
    void build(typename Target::SequencePlanner planner, DeviceContext& device,
               const LoadSummary& load, runtime::GraphCapture graph_capture);

    void release() noexcept {
        program.reset();
        request_memory.reset();
    }
};

#if NINFER_BUILD_QWEN3_8_27B
using Qwen3_8_27B         = qwen3_8_27b::Package;
using Qwen3_8_27BInstance = TargetInstance<Qwen3_8_27B>;
#endif

#if NINFER_BUILD_QWEN3_6_35B_A3B
using Qwen3_6_35BA3B = qwen3_6_35b_a3b::Package;
using Qwen3_6_35BA3BInstance = TargetInstance<Qwen3_6_35BA3B>;
#endif

#if NINFER_BUILD_INKLING2_MINI
using Inkling2Mini = inkling2_mini::Package;
using Inkling2MiniInstance = TargetInstance<Inkling2Mini>;
#endif

#if NINFER_BUILD_QWEN4_35B_A3B
using Qwen4_35BA3B = qwen4_35b_a3b::Package;
using Qwen4_35BA3BInstance = TargetInstance<Qwen4_35BA3B>;
#endif

#if NINFER_BUILD_MUSE_GLIMMER_1_5_30B
using MuseGlimmer1_5_30B         = muse_glimmer_1_5_30b::Package;
using MuseGlimmer1_5_30BInstance = TargetInstance<MuseGlimmer1_5_30B>;
#endif

// The closed registry as a compile-time list of instance types.
template <class... Instances>
struct InstanceList {};

namespace registry_detail {

template <class... Lists>
struct Concat;

template <>
struct Concat<> {
    using type = InstanceList<>;
};

template <class... A>
struct Concat<InstanceList<A...>> {
    using type = InstanceList<A...>;
};

template <class... A, class... B, class... Rest>
struct Concat<InstanceList<A...>, InstanceList<B...>, Rest...> {
    using type = typename Concat<InstanceList<A..., B...>, Rest...>::type;
};

template <class List>
struct ActiveVariant;

template <class... Instances>
struct ActiveVariant<InstanceList<Instances...>> {
    using type = std::variant<std::unique_ptr<Instances>...>;
};

// std::variant<std::monostate, T...> over the distinct T, in first-seen order.
template <class Variant, class... T>
struct UniqueVariant {
    using type = Variant;
};

template <class... Seen, class Head, class... Tail>
struct UniqueVariant<std::variant<Seen...>, Head, Tail...> {
    using type = typename UniqueVariant<
        std::conditional_t<(std::is_same_v<Seen, Head> || ...), std::variant<Seen...>,
                           std::variant<Seen..., Head>>,
        Tail...>::type;
};

template <class Instance>
using PreparedPromptOf = typename Instance::Package::FamilyTypes::PreparedPrompt;

template <class List>
struct PreparedPromptVariant;

template <class... Instances>
struct PreparedPromptVariant<InstanceList<Instances...>> {
    using type =
        typename UniqueVariant<std::variant<std::monostate>, PreparedPromptOf<Instances>...>::type;
};

template <class Instance>
using DecisionPromptList = std::conditional_t<Instance::Package::supports_decisions,
                                              InstanceList<Instance>, InstanceList<>>;

template <class List>
struct DecisionPromptVariant;

template <class... Instances>
struct DecisionPromptVariant<InstanceList<Instances...>> {
    using type =
        typename UniqueVariant<std::variant<std::monostate>,
                               typename Instances::Package::FamilyTypes::DecisionPrompt...>::type;
};

template <class List>
struct DecisionInstances;

template <class... Instances>
struct DecisionInstances<InstanceList<Instances...>> {
    using type = typename Concat<DecisionPromptList<Instances>...>::type;
};

} // namespace registry_detail

using RegisteredInstances = typename registry_detail::Concat<
#if NINFER_BUILD_QWEN3_8_27B
    InstanceList<Qwen3_8_27BInstance>,
#endif
#if NINFER_BUILD_QWEN3_6_35B_A3B
    InstanceList<Qwen3_6_35BA3BInstance>,
#endif
#if NINFER_BUILD_INKLING2_MINI
    InstanceList<Inkling2MiniInstance>,
#endif
#if NINFER_BUILD_QWEN4_35B_A3B
    InstanceList<Qwen4_35BA3BInstance>,
#endif
#if NINFER_BUILD_MUSE_GLIMMER_1_5_30B
    InstanceList<MuseGlimmer1_5_30BInstance>,
#endif
    InstanceList<>>::type;

using ActiveTarget = typename registry_detail::ActiveVariant<RegisteredInstances>::type;

// The family prompt values a registered target prepares, with std::monostate standing for none.
using PreparedPromptValue =
    typename registry_detail::PreparedPromptVariant<RegisteredInstances>::type;
using DecisionPromptValue = typename registry_detail::DecisionPromptVariant<
    typename registry_detail::DecisionInstances<RegisteredInstances>::type>::type;

struct ConstructedTarget {
    ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
};

[[nodiscard]] ConstructedTarget construct_target(const EngineOptions& options,
                                                 DeviceContext& device);

} // namespace targets
} // namespace ninfer
