#include "targets/registry.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/vision_mode.h"
#include "runtime/lora/bank.h"

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::targets {
namespace {

using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes.has_value()) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
}

artifact::LoadProgress artifact_progress(const LoadProgress& progress) {
    return artifact::LoadProgress{.callback = progress.callback};
}

std::size_t runtime_bytes_after_planned_weights(std::uint64_t weight_bytes) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (weight_bytes > free_bytes) {
        throw std::invalid_argument("model weights require " + std::to_string(weight_bytes) +
                                    " bytes of device memory, but only " +
                                    std::to_string(free_bytes) +
                                    " bytes are free before loading weights");
    }
    return free_bytes - static_cast<std::size_t>(weight_bytes);
}

std::size_t current_free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// A package without LoRA refuses an adapter directory before any weights are read.
template <class Target>
void validate_lora_support(const EngineOptions& options) {
    if constexpr (!Target::supports_lora) {
        if (!options.lora.directory.empty()) {
            throw std::invalid_argument("target '" + std::string(Target::target_key) +
                                        "' registers no LoRA site table, so it cannot load "
                                        "adapters from '" +
                                        options.lora.directory.string() + "'");
        }
    }
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_registered(const EngineOptions& requested, DeviceContext& device,
                                       artifact::Reader& reader, Clock::time_point load_start,
                                       std::string_view target_key) {
    const auto& identity                          = reader.identity();
    const auto weights_profile                    = Target::resolve_weights(identity);
    const ModelSamplingDefaults sampling_defaults = Target::sampling_defaults(identity.model_id);
    validate_lora_support<Target>(requested);

    // Every consumer below, and the Engine through the load summary, sees the resolved mode.
    EngineOptions options = requested;
    if (options.kv_capacity.mode == KvCapacityMode::Automatic &&
        !options.kv_capacity.automatic_headroom_bytes.has_value()) {
        options.kv_capacity.automatic_headroom_bytes = Target::automatic_kv_headroom_bytes;
    }
    runtime::VisionModeResolution vision = runtime::resolve_vision_mode(
        requested.vision_mode, requested.speculative.backend, Target::supports_dynamic_vision,
        artifact::Binder(reader).has_object(Target::vision_probe));
    options.vision_mode = vision.mode;

    const auto plan_weights = [&] {
        artifact::Binder binder(reader);
        return Target::plan_load(binder, options, weights_profile);
    };
    auto load_plan = plan_weights();
    runtime::lora::Discovery discovery;
    if constexpr (Target::supports_lora) {
        discovery = Target::discover_lora(options, weights_profile);
    }
    const auto plan_sequence = [&] {
        return Target::make_sequence_planner(device, options, weights_profile,
                                             discovery.startup_slots());
    };
    auto sequence_planner = plan_sequence();
    const auto preflight  = [&] {
        return runtime::resolve_kv_capacity(
            options.kv_capacity, sequence_planner.capacity_curve(),
            runtime_bytes_after_planned_weights(load_plan.materialization().device_capacity_bytes));
    };
    const runtime::KvCapacityResolution planned = preflight();
    // Auto runs dynamic only when the lease and an image prompt fit the planned KV pool;
    // otherwise the encoder stays resident and the plan is redone for it.
    if (requested.vision_mode == VisionMode::Auto && vision.mode == VisionMode::Dynamic &&
        !sequence_planner.dynamic_vision_fits(planned.main_page_groups,
                                              load_plan.materialization().pinned_capacity_bytes)) {
        vision              = runtime::kVisionLeaseDoesNotFit;
        options.vision_mode = vision.mode;
        load_plan           = plan_weights();
        sequence_planner    = plan_sequence();
        (void)preflight();
    }
    const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();

    auto progress     = artifact_progress(options.load_progress);
    auto materialized = artifact::materialize(reader, load_plan.materialization(), device,
                                              progress.callback ? &progress : nullptr);
    const artifact::MaterializationStats stats = materialized.stats();

    auto model = Target::construct_loaded_model(std::move(load_plan), std::move(materialized));
    device.synchronize();
    // The bank is committed before capacity is resolved, so the authoritative resolution below
    // reads free memory that already excludes it.
    LoraAttachment lora;
    if constexpr (Target::supports_lora) {
        lora = Target::attach_lora(*model, std::move(discovery), device);
        device.synchronize();
    }
    runtime::KvCapacityResolution capacity_resolution =
        runtime::resolve_kv_capacity(options.kv_capacity, curve, current_free_device_bytes());
    auto sequence_plan = std::move(sequence_planner).finalize(capacity_resolution.main_page_groups);
    if (sequence_plan.device_reservation_bytes() != capacity_resolution.runtime_reservation_bytes ||
        sequence_plan.kv_capacity() != capacity_resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized target plan");
    }
    auto loaded   = std::make_unique<Loaded>(std::move(model), options.prefix_checkpoint_policy);
    auto instance = std::make_unique<Instance>(std::move(loaded), capacity_resolution,
                                                 std::move(sequence_plan), device, identity.model_id,
                                                 identity.weights_id,
                                                 reader.content_fingerprint());
    device.synchronize();
    instance->kv_capacity_resolution.available_after_startup_bytes = current_free_device_bytes();

    LoadSummary summary;
    summary.target               = std::string(target_key);
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.artifact_fingerprint = reader.content_fingerprint();
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.mapped_host_bytes    = stats.mapped_host_bytes;
    summary.tensor_count         = stats.tensor_count;
    summary.resource_count       = stats.resource_count;
    summary.lora_adapters        = std::move(lora.adapters);
    summary.decisions_supported  = Target::supports_decisions;
    summary.decision_images_supported =
        Target::supports_decisions && (options.vision_mode != ninfer::VisionMode::Off);
    summary.embeddings_supported = Target::supports_embeddings;
    summary.embedding_images_supported =
        Target::supports_embeddings && (options.vision_mode != ninfer::VisionMode::Off);
    summary.logprobs_supported   = Target::supports_logprobs;
    summary.vision_mode          = options.vision_mode;
    summary.vision_mode_reason   = std::string(vision.reason);
    summary.decision_limits      = Target::decision_limits;
    summary.lora_rank            = lora.rank;
    summary.lora_slots           = lora.slots;
    summary.lora_device_bytes    = lora.device_bytes;
    summary.lora_file_bytes      = lora.file_bytes;
    return ConstructedTarget{.active            = ActiveTarget(std::move(instance)),
                             .load              = std::move(summary),
                             .sampling_defaults = sampling_defaults};
}

} // namespace

#if NINFER_BUILD_QWEN3_8_27B
LoadedQwen3_8_27B::LoadedQwen3_8_27B(std::unique_ptr<Qwen3_8_27B::LoadedModel> stable_model,
                                     PrefixCheckpointPolicy prefix_checkpoint_policy)
    : model(std::move(stable_model)),
      frontend(Qwen3_8_27B::make_frontend(*model, prefix_checkpoint_policy)) {}

LoadedQwen3_8_27B::~LoadedQwen3_8_27B() = default;

Qwen3_8_27BInstance::Qwen3_8_27BInstance(std::unique_ptr<LoadedQwen3_8_27B> stable_loaded,
                                          runtime::KvCapacityResolution resolution,
                                          Qwen3_8_27B::SequencePlan sequence_plan,
                                          DeviceContext& device, std::string_view model_id,
                                          std::string_view weights_id,
                                          std::span<const std::uint8_t> artifact_fingerprint)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
       program(Qwen3_8_27B::create_program(*loaded->model, std::move(sequence_plan), device,
                                           model_id, weights_id, artifact_fingerprint)) {}

Qwen3_8_27BInstance::~Qwen3_8_27BInstance() = default;
#endif

#if NINFER_BUILD_QWEN3_6_35B_A3B
LoadedQwen3_6_35BA3B::LoadedQwen3_6_35BA3B(
    std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> stable_model,
    PrefixCheckpointPolicy prefix_checkpoint_policy)
    : model(std::move(stable_model)),
      frontend(Qwen3_6_35BA3B::make_frontend(*model, prefix_checkpoint_policy)) {}

LoadedQwen3_6_35BA3B::~LoadedQwen3_6_35BA3B() = default;

Qwen3_6_35BA3BInstance::Qwen3_6_35BA3BInstance(std::unique_ptr<LoadedQwen3_6_35BA3B> stable_loaded,
                                               runtime::KvCapacityResolution resolution,
                                               Qwen3_6_35BA3B::SequencePlan sequence_plan,
                                               DeviceContext& device, std::string_view model_id,
                                               std::string_view weights_id,
                                               std::span<const std::uint8_t> artifact_fingerprint)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
       program(Qwen3_6_35BA3B::create_program(*loaded->model, std::move(sequence_plan), device,
                                              model_id, weights_id, artifact_fingerprint)) {}

Qwen3_6_35BA3BInstance::~Qwen3_6_35BA3BInstance() = default;
#endif

#if NINFER_BUILD_INKLING2_MINI
LoadedInkling2Mini::LoadedInkling2Mini(std::unique_ptr<Inkling2Mini::LoadedModel> stable_model,
                                       PrefixCheckpointPolicy prefix_checkpoint_policy)
    : model(std::move(stable_model)),
      frontend(Inkling2Mini::make_frontend(*model, prefix_checkpoint_policy)) {}

LoadedInkling2Mini::~LoadedInkling2Mini() = default;

Inkling2MiniInstance::Inkling2MiniInstance(std::unique_ptr<LoadedInkling2Mini> stable_loaded,
                                           runtime::KvCapacityResolution resolution,
                                           Inkling2Mini::SequencePlan sequence_plan,
                                           DeviceContext& device, std::string_view model_id,
                                           std::string_view weights_id,
                                           std::span<const std::uint8_t> artifact_fingerprint)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
      program(Inkling2Mini::create_program(*loaded->model, std::move(sequence_plan), device,
                                           model_id, weights_id, artifact_fingerprint)) {}

Inkling2MiniInstance::~Inkling2MiniInstance() = default;
#endif

#if NINFER_BUILD_QWEN4_35B_A3B
LoadedQwen4_35BA3B::LoadedQwen4_35BA3B(std::unique_ptr<Qwen4_35BA3B::LoadedModel> stable_model,
                                       PrefixCheckpointPolicy prefix_checkpoint_policy)
    : model(std::move(stable_model)),
      frontend(Qwen4_35BA3B::make_frontend(*model, prefix_checkpoint_policy)) {}

LoadedQwen4_35BA3B::~LoadedQwen4_35BA3B() = default;

Qwen4_35BA3BInstance::Qwen4_35BA3BInstance(std::unique_ptr<LoadedQwen4_35BA3B> stable_loaded,
                                           runtime::KvCapacityResolution resolution,
                                           Qwen4_35BA3B::SequencePlan sequence_plan,
                                           DeviceContext& device, std::string_view model_id,
                                           std::string_view weights_id,
                                           std::span<const std::uint8_t> artifact_fingerprint)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
      program(Qwen4_35BA3B::create_program(*loaded->model, std::move(sequence_plan), device,
                                           model_id, weights_id, artifact_fingerprint)) {}

Qwen4_35BA3BInstance::~Qwen4_35BA3BInstance() = default;
#endif

ConstructedTarget construct_target(const EngineOptions& options, DeviceContext& device) {
    validate_options(options);
    const auto load_start = Clock::now();

    artifact::Reader reader(
        options.artifact_path,
        artifact::FingerprintCacheOptions{.directory = options.continuation_cache.directory,
                                          .cache_namespace =
                                              options.continuation_cache.cache_namespace},
        [&](artifact::FingerprintProgressPhase phase, std::uint64_t done, std::uint64_t total) {
            if (options.load_progress.callback) {
                options.load_progress.callback(
                    phase == artifact::FingerprintProgressPhase::CacheHit ? "fingerprint-cache"
                                                                          : "fingerprint",
                    done, total);
            }
        });
    const auto& identity = reader.identity();
#if NINFER_BUILD_QWEN3_8_27B
    if (identity.model_id == Qwen3_8_27B::model_id) {
        return construct_registered<Qwen3_8_27B, LoadedQwen3_8_27B, Qwen3_8_27BInstance>(
            options, device, reader, load_start, Qwen3_8_27B::target_key);
    }
#endif
#if NINFER_BUILD_QWEN3_6_35B_A3B
    if (identity.model_id == Qwen3_6_35BA3B::model_id) {
        return construct_registered<Qwen3_6_35BA3B, LoadedQwen3_6_35BA3B, Qwen3_6_35BA3BInstance>(
            options, device, reader, load_start, Qwen3_6_35BA3B::target_key);
    }
#endif
#if NINFER_BUILD_INKLING2_MINI
    if (identity.model_id == Inkling2Mini::model_id) {
        return construct_registered<Inkling2Mini, LoadedInkling2Mini, Inkling2MiniInstance>(
            options, device, reader, load_start, Inkling2Mini::target_key);
    }
#endif
#if NINFER_BUILD_QWEN4_35B_A3B
    if (identity.model_id == Qwen4_35BA3B::model_id) {
        return construct_registered<Qwen4_35BA3B, LoadedQwen4_35BA3B, Qwen4_35BA3BInstance>(
            options, device, reader, load_start, Qwen4_35BA3B::target_key);
    }
#endif
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' has no registered target in this NInfer build");
}

} // namespace ninfer::targets
