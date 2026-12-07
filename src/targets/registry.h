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

#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>

namespace ninfer {

struct DeviceContext;

namespace targets {

#if NINFER_BUILD_QWEN3_8_27B
using Qwen3_8_27B = qwen3_8_27b::Package;

struct LoadedQwen3_8_27B {
    std::unique_ptr<Qwen3_8_27B::LoadedModel> model;
    Qwen3_8_27B::Frontend frontend;

    LoadedQwen3_8_27B(std::unique_ptr<Qwen3_8_27B::LoadedModel> stable_model,
                      PrefixCheckpointPolicy prefix_checkpoint_policy);
    ~LoadedQwen3_8_27B();

    LoadedQwen3_8_27B(const LoadedQwen3_8_27B&)            = delete;
    LoadedQwen3_8_27B& operator=(const LoadedQwen3_8_27B&) = delete;
};

struct Qwen3_8_27BInstance {
    using Package = Qwen3_8_27B;

    std::unique_ptr<LoadedQwen3_8_27B> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen3_8_27B::Program> program;

    Qwen3_8_27BInstance(std::unique_ptr<LoadedQwen3_8_27B> stable_loaded,
                        runtime::KvCapacityResolution resolution,
                         Qwen3_8_27B::SequencePlan sequence_plan, DeviceContext& device,
                         std::string_view model_id, std::string_view weights_id,
                         std::span<const std::uint8_t> artifact_fingerprint);
    ~Qwen3_8_27BInstance();

    Qwen3_8_27BInstance(const Qwen3_8_27BInstance&)            = delete;
    Qwen3_8_27BInstance& operator=(const Qwen3_8_27BInstance&) = delete;
};
#endif

#if NINFER_BUILD_QWEN3_6_35B_A3B
using Qwen3_6_35BA3B = qwen3_6_35b_a3b::Package;

struct LoadedQwen3_6_35BA3B {
    std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> model;
    Qwen3_6_35BA3B::Frontend frontend;

    LoadedQwen3_6_35BA3B(std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> stable_model,
                         PrefixCheckpointPolicy prefix_checkpoint_policy);
    ~LoadedQwen3_6_35BA3B();

    LoadedQwen3_6_35BA3B(const LoadedQwen3_6_35BA3B&)            = delete;
    LoadedQwen3_6_35BA3B& operator=(const LoadedQwen3_6_35BA3B&) = delete;
};

struct Qwen3_6_35BA3BInstance {
    using Package = Qwen3_6_35BA3B;

    std::unique_ptr<LoadedQwen3_6_35BA3B> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen3_6_35BA3B::Program> program;

    Qwen3_6_35BA3BInstance(std::unique_ptr<LoadedQwen3_6_35BA3B> stable_loaded,
                           runtime::KvCapacityResolution resolution,
                           Qwen3_6_35BA3B::SequencePlan sequence_plan, DeviceContext& device,
                            std::string_view model_id, std::string_view weights_id,
                            std::span<const std::uint8_t> artifact_fingerprint);
    ~Qwen3_6_35BA3BInstance();

    Qwen3_6_35BA3BInstance(const Qwen3_6_35BA3BInstance&)            = delete;
    Qwen3_6_35BA3BInstance& operator=(const Qwen3_6_35BA3BInstance&) = delete;
};
#endif

#if NINFER_BUILD_INKLING2_MINI
using Inkling2Mini = inkling2_mini::Package;

struct LoadedInkling2Mini {
    std::unique_ptr<Inkling2Mini::LoadedModel> model;
    Inkling2Mini::Frontend frontend;

    LoadedInkling2Mini(std::unique_ptr<Inkling2Mini::LoadedModel> stable_model,
                       PrefixCheckpointPolicy prefix_checkpoint_policy);
    ~LoadedInkling2Mini();

    LoadedInkling2Mini(const LoadedInkling2Mini&)            = delete;
    LoadedInkling2Mini& operator=(const LoadedInkling2Mini&) = delete;
};

struct Inkling2MiniInstance {
    using Package = Inkling2Mini;

    std::unique_ptr<LoadedInkling2Mini> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Inkling2Mini::Program> program;

    Inkling2MiniInstance(std::unique_ptr<LoadedInkling2Mini> stable_loaded,
                         runtime::KvCapacityResolution resolution,
                         Inkling2Mini::SequencePlan sequence_plan, DeviceContext& device,
                         std::string_view model_id, std::string_view weights_id,
                         std::span<const std::uint8_t> artifact_fingerprint);
    ~Inkling2MiniInstance();

    Inkling2MiniInstance(const Inkling2MiniInstance&)            = delete;
    Inkling2MiniInstance& operator=(const Inkling2MiniInstance&) = delete;
};
#endif

#if NINFER_BUILD_QWEN4_35B_A3B
using Qwen4_35BA3B = qwen4_35b_a3b::Package;

struct LoadedQwen4_35BA3B {
    std::unique_ptr<Qwen4_35BA3B::LoadedModel> model;
    Qwen4_35BA3B::Frontend frontend;

    LoadedQwen4_35BA3B(std::unique_ptr<Qwen4_35BA3B::LoadedModel> stable_model,
                       PrefixCheckpointPolicy prefix_checkpoint_policy);
    ~LoadedQwen4_35BA3B();

    LoadedQwen4_35BA3B(const LoadedQwen4_35BA3B&)            = delete;
    LoadedQwen4_35BA3B& operator=(const LoadedQwen4_35BA3B&) = delete;
};

struct Qwen4_35BA3BInstance {
    using Package = Qwen4_35BA3B;

    std::unique_ptr<LoadedQwen4_35BA3B> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Qwen4_35BA3B::Program> program;

    Qwen4_35BA3BInstance(std::unique_ptr<LoadedQwen4_35BA3B> stable_loaded,
                         runtime::KvCapacityResolution resolution,
                         Qwen4_35BA3B::SequencePlan sequence_plan, DeviceContext& device,
                         std::string_view model_id, std::string_view weights_id,
                         std::span<const std::uint8_t> artifact_fingerprint);
    ~Qwen4_35BA3BInstance();

    Qwen4_35BA3BInstance(const Qwen4_35BA3BInstance&)            = delete;
    Qwen4_35BA3BInstance& operator=(const Qwen4_35BA3BInstance&) = delete;
};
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
