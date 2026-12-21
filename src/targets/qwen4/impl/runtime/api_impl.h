#pragma once

// Definitions of the Qwen4 family runtime surface (runtime.h). An exact package includes this once
// from the translation unit that explicitly instantiates the family types over its Variant.
//
// Retained lanes, turn checkpoints and continuation images are the Program's (program.h); these
// entries forward to it.

#include <ninfer/targets/qwen4/runtime.h>

#include "core/device.h"
#include "ninfer/ops/sparse_gqa_attention.h"
#include "targets/qwen4/impl/runtime/program.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4 {

namespace detail {

// The widest span qsa_index_prepare/select accept.
inline constexpr std::uint32_t kMaximumSpan = 8192;

template <class Variant>
[[nodiscard]] PlanInputs plan_inputs(const EngineOptions& options,
                                     runtime::lora::StartupSlots lora) {
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Qwen4 max_concurrency must be in [1,8]");
    }
    if (options.max_context == 0 || options.prefill_chunk == 0) {
        throw std::invalid_argument("Qwen4 max_context and prefill_chunk must be nonzero");
    }
    if (options.max_context > Variant::maximum_context) {
        throw std::invalid_argument("Qwen4 max_context " + std::to_string(options.max_context) +
                                    " exceeds the qualified context " +
                                    std::to_string(Variant::maximum_context));
    }
    if (!Variant::qualified_kv_storage(options.kv_cache.value())) {
        throw std::invalid_argument("this Qwen4 target is not qualified for the requested KV cache "
                                    "storage; use bf16, int8, rk8v4 or rk4v4");
    }
    return PlanInputs{
        .capacity        = options.max_context,
        .max_concurrency = options.max_concurrency,
        .prefill_chunk   = std::min({options.prefill_chunk, options.max_context, kMaximumSpan}),
        .codec           = kv_codec(options.kv_cache.value()),
        .features        = startup_features(options),
        .use_cuda_graph  = options.use_cuda_graph,
        .lora            = lora,
    };
}

template <class Variant>
[[nodiscard]] std::unique_ptr<SequencePlannerImpl<Variant>>
make_sequence_planner_impl(const EngineOptions& options, runtime::lora::StartupSlots lora) {
    const PlanInputs inputs           = plan_inputs<Variant>(options, lora);
    const std::uint32_t logical_pages = pages_for_tokens(inputs.capacity);
    const std::uint32_t minimum_pages = std::max(logical_pages, inputs.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(inputs.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Qwen4 KV page count exceeds uint32");
    }
    const auto maximum_pages = static_cast<std::uint32_t>(maximum_pages64);

    auto planner       = std::make_unique<SequencePlannerImpl<Variant>>();
    planner->inputs    = inputs;
    const auto minimum = build_sequence_plan<Variant>(inputs, minimum_pages);
    planner->curve     = runtime::SequenceCapacityCurve{
            .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
            .minimum_main_page_groups             = minimum_pages,
            .maximum_main_page_groups             = maximum_pages,
            .minimum_device_reservation_bytes     = minimum->device_reservation_bytes,
            .bytes_per_additional_main_page_group = 0,
    };
    if (minimum_pages < maximum_pages) {
        const auto adjacent = build_sequence_plan<Variant>(inputs, minimum_pages + 1U);
        if (adjacent->persistent_bytes <= minimum->persistent_bytes) {
            throw std::logic_error("Qwen4 sequence layout has a nonpositive KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->persistent_bytes - minimum->persistent_bytes;
    }
    if (inputs.features.dynamic_vision) {
        planner->curve.allocation_granularity = PagedKVTailBacking::allocation_granularity();
        planner->curve.minimum_padding_bytes  = PagedKVTailBacking::padding(
            minimum->persistent_bytes, planner->curve.allocation_granularity);
    }
    return planner;
}

} // namespace detail

template <class Variant>
SequencePlan<Variant>::SequencePlan(
    std::unique_ptr<detail::SequencePlanImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}
template <class Variant>
SequencePlan<Variant>::SequencePlan(SequencePlan&&) noexcept = default;
template <class Variant>
SequencePlan<Variant>& SequencePlan<Variant>::operator=(SequencePlan&&) noexcept = default;
template <class Variant>
SequencePlan<Variant>::~SequencePlan() = default;

template <class Variant>
std::uint32_t SequencePlan<Variant>::capacity() const noexcept {
    return impl_ != nullptr ? impl_->inputs.capacity : 0;
}

template <class Variant>
std::uint32_t SequencePlan<Variant>::kv_capacity() const noexcept {
    return impl_ != nullptr ? impl_->kv_capacity : 0;
}

template <class Variant>
std::uint32_t SequencePlan<Variant>::max_concurrency() const noexcept {
    return impl_ != nullptr ? impl_->inputs.max_concurrency : 0;
}

template <class Variant>
std::size_t SequencePlan<Variant>::device_reservation_bytes() const noexcept {
    return impl_ != nullptr ? impl_->device_reservation_bytes : 0;
}

template <class Variant>
std::size_t SequencePlan<Variant>::request_transient_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->request_transient_bytes : 0;
}

template <class Variant>
SequencePlanner<Variant>::SequencePlanner(
    std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}
template <class Variant>
SequencePlanner<Variant>::SequencePlanner(SequencePlanner&&) noexcept = default;
template <class Variant>
SequencePlanner<Variant>& SequencePlanner<Variant>::operator=(SequencePlanner&&) noexcept = default;
template <class Variant>
SequencePlanner<Variant>::~SequencePlanner() = default;

template <class Variant>
const runtime::SequenceCapacityCurve& SequencePlanner<Variant>::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ != nullptr ? impl_->curve : empty;
}

template <class Variant>
bool SequencePlanner<Variant>::dynamic_vision_fits(std::uint32_t main_page_groups,
                                                   std::size_t pinned_vision_bytes) const {
    if (impl_ == nullptr) { throw std::logic_error("Qwen4 sequence planner is empty"); }
    const auto layout = detail::plan_persistent<Variant>(impl_->inputs, main_page_groups);
    return PagedKVTailBacking::fits(
        layout.kv.pool,
        detail::vision_lease_layout<Variant>(impl_->inputs, pinned_vision_bytes).bytes,
        detail::kVisionLeasePromptPages);
}

template <class Variant>
SequencePlan<Variant> SequencePlanner<Variant>::finalize(std::uint32_t main_page_groups) && {
    if (impl_ == nullptr) { throw std::logic_error("Qwen4 sequence planner is empty"); }
    const std::size_t expected = impl_->curve.reservation_bytes(main_page_groups);
    auto plan = detail::build_sequence_plan<Variant>(impl_->inputs, main_page_groups);
    if (plan->device_reservation_bytes != expected) {
        throw std::logic_error("Qwen4 sequence layout is not affine in KV page capacity");
    }
    impl_.reset();
    return SequencePlan<Variant>(std::move(plan));
}

template <class Variant>
RequestBasePlan<Variant>::RequestBasePlan(
    std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}
template <class Variant>
RequestBasePlan<Variant>::RequestBasePlan(RequestBasePlan&&) noexcept = default;
template <class Variant>
RequestBasePlan<Variant>& RequestBasePlan<Variant>::operator=(RequestBasePlan&&) noexcept = default;
template <class Variant>
RequestBasePlan<Variant>::~RequestBasePlan() = default;

template <class Variant>
const runtime::RequestPlanSummary& RequestBasePlan<Variant>::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

template <class Variant>
RequestPlan<Variant>::RequestPlan(std::unique_ptr<detail::RequestPlanImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}
template <class Variant>
RequestPlan<Variant>::RequestPlan(RequestPlan&&) noexcept = default;
template <class Variant>
RequestPlan<Variant>& RequestPlan<Variant>::operator=(RequestPlan&&) noexcept = default;
template <class Variant>
RequestPlan<Variant>::~RequestPlan() = default;

template <class Variant>
const runtime::RequestPlanSummary& RequestPlan<Variant>::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

template <class Variant>
Program<Variant>::Program(std::unique_ptr<detail::ProgramImpl<Variant>> impl) noexcept
    : impl_(std::move(impl)) {}
template <class Variant>
Program<Variant>::~Program() noexcept = default;

template <class Variant>
ProgramHost<Variant>::ProgramHost() noexcept = default;
template <class Variant>
ProgramHost<Variant>::ProgramHost(ProgramHost&&) noexcept = default;
template <class Variant>
ProgramHost<Variant>& ProgramHost<Variant>::operator=(ProgramHost&&) noexcept = default;
template <class Variant>
ProgramHost<Variant>::~ProgramHost() = default;

template <class Variant>
RequestBasePlan<Variant>
Program<Variant>::plan_request_base(const PreparedPrompt& prompt,
                                    const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request_base(prompt, options);
}

template <class Variant>
RequestPlan<Variant>
Program<Variant>::plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                                        const RequestBasePlan<Variant>& base,
                                        std::span<const std::uint32_t> capture_depths) {
    return impl_->plan_request_for_lane(lane, prompt, base, capture_depths);
}

template <class Variant>
bool Program<Variant>::can_admit_lane(std::uint32_t lane, const RequestPlan<Variant>& plan,
                                      bool include_encoder) const noexcept {
    return impl_->can_admit_lane(lane, plan, include_encoder);
}

template <class Variant>
bool Program<Variant>::can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                              const RequestPlan<Variant>& plan,
                                                              bool include_encoder) const noexcept {
    return impl_->can_admit_lane_after_retained_eviction(lane, plan, include_encoder);
}

template <class Variant>
runtime::AdmissionResources Program<Variant>::admission_capacity() const noexcept {
    return impl_->admission_capacity();
}

template <class Variant>
const runtime::lora::Bank& Program<Variant>::lora_bank() const {
    return *impl_->model.lora->bank;
}

template <class Variant>
bool Program<Variant>::ensure_adapter_resident(
    std::int32_t adapter, const std::function<void(std::uint32_t)>& release_retained,
    runtime::lora::Replacement* replacement) {
    return impl_->ensure_adapter_resident(adapter, release_retained, replacement);
}

template <class Variant>
std::string Program<Variant>::adapter_scope(std::int32_t adapter) const {
    return impl_->adapter_scope(adapter);
}

template <class Variant>
std::uint64_t Program<Variant>::lora_stage_count() const noexcept {
    return impl_->lora_residency.stage_count();
}

template <class Variant>
double Program<Variant>::lora_stage_seconds() const noexcept {
    return impl_->lora_residency.stage_seconds();
}

template <class Variant>
std::vector<runtime::lora::SlotState> Program<Variant>::lora_slot_states() const {
    return impl_->lora_slot_states();
}

template <class Variant>
std::int32_t Program<Variant>::retained_lane_adapter(std::uint32_t lane) const noexcept {
    return impl_->retained_lane_adapter(lane);
}

template <class Variant>
runtime::PrefillStepResult Program<Variant>::start_prefill_lane(std::uint32_t lane,
                                                                PreparedPrompt&& prompt,
                                                                RequestPlan<Variant>&& plan,
                                                                runtime::TransientRegion transient) {
    return impl_->start_prefill_lane(lane, std::move(prompt), std::move(plan), transient);
}

template <class Variant>
runtime::PrefillStepResult Program<Variant>::advance_prefill_lane(std::uint32_t lane) {
    return impl_->advance_prefill_lane(lane);
}

// ---------------------------------------------------------------------------- decisions

template <class Variant>
RequestBasePlan<Variant>
Program<Variant>::plan_decision_base(const DecisionPrompt& prompt,
                                     const runtime::ResolvedDecisionOptions& options) {
    return impl_->plan_decision_base(prompt, options);
}

template <class Variant>
RequestPlan<Variant>
Program<Variant>::plan_decision_for_lane(std::uint32_t lane, const DecisionPrompt& prompt,
                                         const RequestBasePlan<Variant>& base,
                                         std::span<const std::uint32_t> capture_depths) {
    return impl_->plan_decision_for_lane(lane, prompt, base, capture_depths);
}

template <class Variant>
runtime::PrefillStepResult Program<Variant>::start_decision_lane(std::uint32_t lane,
                                                                 DecisionPrompt&& prompt,
                                                                 RequestPlan<Variant>&& plan,
                                                                 runtime::TransientRegion transient) {
    return impl_->start_decision_lane(lane, std::move(prompt), std::move(plan), transient);
}

template <class Variant>
DecisionOutcome Program<Variant>::take_decision_lane(std::uint32_t lane) {
    return impl_->take_decision_lane(lane);
}

template <class Variant>
bool Program<Variant>::retained_lane_holds_decision(std::uint32_t lane) const noexcept {
    return impl_->retained_lane_holds_decision(lane);
}

template <class Variant>
std::optional<std::string> Program<Variant>::decision_state_alias(const DecisionPrompt& prompt,
                                                                   std::uint32_t depth) const {
    return impl_->decision_state_alias(prompt, depth);
}

template <class Variant>
cache::ContinuationImage
Program<Variant>::export_decision_state_background(std::uint32_t lane) const {
    return impl_->export_decision_state_background(lane);
}

template <class Variant>
std::uint32_t Program<Variant>::preflight_decision_state_metadata(
    const cache::SessionCandidateDescriptor& candidate, const DecisionPrompt& prompt) const noexcept {
    return impl_->preflight_decision_state_metadata(candidate, prompt);
}

template <class Variant>
std::uint32_t Program<Variant>::preflight_decision_state(const cache::ContinuationImage& image,
                                                         const DecisionPrompt& prompt,
                                                         std::int32_t adapter,
                                                         std::uint32_t* divergence) const noexcept {
    return impl_->preflight_decision_state(image, prompt, adapter, divergence);
}

template <class Variant>
std::shared_ptr<DecodedContinuation>
Program<Variant>::decode_decision_state(const cache::ContinuationImage& image) const {
    return impl_->decode_decision_state(image);
}

template <class Variant>
ContinuationRestoreFailure Program<Variant>::import_decision_state_lane(
    std::uint32_t lane, const cache::ContinuationImage& image, const DecodedContinuation& decoded,
    const DecisionPrompt& prompt, std::int32_t adapter,
    runtime::KvPageFootprint entitlement) noexcept {
    return impl_->import_decision_state_lane(lane, image, decoded, prompt, adapter, entitlement);
}

template <class Variant>
runtime::BatchedGeneratedRound
Program<Variant>::decode_batch(std::span<const std::uint32_t> lanes,
                               std::span<const runtime::RoundBudget> budgets) {
    return impl_->decode_batch(lanes, budgets);
}

template <class Variant>
void Program<Variant>::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    impl_->resolve_prefill_lane(lane, terminal);
}

template <class Variant>
void Program<Variant>::retire_lane(std::uint32_t lane) {
    impl_->retire_lane(lane);
}

template <class Variant>
void Program<Variant>::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                             std::span<const std::uint32_t> accepted_tokens,
                                             std::span<const std::uint8_t> terminal,
                                             std::span<const std::uint8_t> cancelled) {
    impl_->resolve_pending_batch(lanes, accepted_tokens, terminal, cancelled);
}

template <class Variant>
void Program<Variant>::abort_lane(std::uint32_t lane) noexcept {
    impl_->abort_lane(lane);
}

// ------------------------------------------------------------ retention and continuation

template <class Variant>
bool Program<Variant>::has_retained_lane(std::uint32_t lane) const noexcept {
    return impl_->has_retained_lane(lane);
}

template <class Variant>
std::size_t Program<Variant>::retained_lane_resident_bytes(std::uint32_t lane) const noexcept {
    return impl_->retained_lane_resident_bytes(lane);
}

template <class Variant>
std::size_t Program<Variant>::retained_lane_reused_bytes(std::uint32_t lane,
                                                         const RequestPlan<Variant>& plan) const noexcept {
    return impl_->retained_lane_reused_bytes(lane, plan);
}

template <class Variant>
void Program<Variant>::evict_retained_lane(std::uint32_t lane) noexcept {
    impl_->evict_retained_lane(lane);
}

template <class Variant>
cache::ContinuationImage Program<Variant>::export_continuation_lane(std::uint32_t lane) const {
    return impl_->export_continuation_lane(lane);
}

template <class Variant>
void Program<Variant>::fence_lane_for_export(std::uint32_t lane) {
    impl_->fence_lane_for_export(lane);
}

template <class Variant>
cache::ContinuationImage
Program<Variant>::export_continuation_lane_background(std::uint32_t lane) const {
    return impl_->export_continuation_lane_background(lane);
}

template <class Variant>
std::vector<PromptBoundaryAlias>
Program<Variant>::boundary_aliases(const PreparedPrompt& prompt) const {
    return impl_->boundary_aliases(prompt);
}

template <class Variant>
std::vector<CapturedContinuation>
Program<Variant>::take_captured_continuations_lane(std::uint32_t lane) {
    return impl_->take_captured_continuations_lane(lane);
}

template <class Variant>
std::uint32_t
Program<Variant>::preflight_continuation_metadata(const cache::SessionCandidateDescriptor& candidate,
                                                  const PreparedPrompt& prompt) const noexcept {
    return impl_->preflight_continuation_metadata(candidate, prompt);
}

template <class Variant>
std::uint32_t Program<Variant>::preflight_continuation(const cache::ContinuationImage& candidate,
                                                       const PreparedPrompt& prompt,
                                                       std::uint32_t* divergence) const noexcept {
    return impl_->preflight_continuation(candidate, prompt, divergence);
}

template <class Variant>
std::shared_ptr<DecodedContinuation>
Program<Variant>::decode_continuation(const cache::ContinuationImage& candidate) const {
    return impl_->decode_continuation(candidate);
}

template <class Variant>
ContinuationRestoreFailure Program<Variant>::import_continuation_lane(
    std::uint32_t lane, const cache::ContinuationImage& candidate,
    const DecodedContinuation& decoded, const PreparedPrompt& prompt, std::int32_t adapter,
    runtime::KvPageFootprint entitlement) noexcept {
    return impl_->import_continuation_lane(lane, candidate, decoded, prompt, adapter, entitlement);
}

template <class Variant>
std::uint32_t Program<Variant>::retained_lane_depth(std::uint32_t lane) const noexcept {
    return impl_->retained_lane_depth(lane);
}

template <class Variant>
std::uint32_t Program<Variant>::retained_lane_boundary_tokens(std::uint32_t lane) const noexcept {
    return impl_->retained_lane_boundary_tokens(lane);
}

template <class Variant>
std::string Program<Variant>::retained_lane_digest(std::uint32_t lane) const {
    return impl_->retained_lane_digest(lane);
}

template <class Variant>
std::vector<SlotCheckpoint> Program<Variant>::retained_lane_checkpoints(std::uint32_t lane) const {
    return impl_->retained_lane_checkpoints(lane);
}

template <class Variant>
runtime::RetainedSessionSnapshot Program<Variant>::save_retained_lane(std::uint32_t lane,
                                                                      std::string_view binding) {
    return impl_->save_retained_lane(lane, binding);
}

template <class Variant>
std::uint32_t
Program<Variant>::restore_retained_lane(std::uint32_t lane, std::span<const std::uint8_t> snapshot,
                                        std::string_view binding,
                                        const std::function<void(std::uint32_t)>& release_retained) {
    return impl_->restore_retained_lane(lane, snapshot, binding, release_retained);
}

// ---------------------------------------------------------------------------- headroom

template <class Variant>
bool Program<Variant>::kv_reservation_fits(std::uint32_t text_pages,
                                           std::uint32_t backend_pages) const noexcept {
    return impl_->kv_reservation_fits(text_pages, backend_pages);
}

template <class Variant>
bool Program<Variant>::try_grow_decode_headroom(std::uint32_t lane) {
    return impl_->try_grow_decode_headroom(lane);
}

template <class Variant>
runtime::KvPageFootprint Program<Variant>::lane_kv_footprint(std::uint32_t lane) const noexcept {
    return impl_->lane_kv_footprint(lane);
}

// --------------------------------------------------------------------------- telemetry

template <class Variant>
GenerationTimings Program<Variant>::generation_timings_lane(std::uint32_t lane) const noexcept {
    return impl_->generation_timings_lane(lane);
}

template <class Variant>
SpeculativeStats Program<Variant>::speculative_stats_lane(std::uint32_t lane) const noexcept {
    return lane < impl_->max_concurrency ? impl_->lanes[lane].speculative : SpeculativeStats{};
}

template <class Variant>
MemorySummary Program<Variant>::memory_summary() const noexcept {
    return impl_->memory_summary();
}

template <class Variant>
void Program<Variant>::reset_memory_peaks() noexcept {
    impl_->reset_memory_peaks();
}

template <class Variant>
bool Program<Variant>::capture_deferred_graph() {
    return impl_->capture_deferred_graph();
}

template <class Variant>
ExpertRouting Program<Variant>::expert_routing_layout() {
    return detail::ProgramImpl<Variant>::expert_routing_layout();
}

template <class Variant>
void Program<Variant>::begin_expert_routing_read() {
    impl_->begin_expert_routing_read();
}

template <class Variant>
bool Program<Variant>::expert_routing_read_ready() const {
    return impl_->expert_routing_read_ready();
}

template <class Variant>
void Program<Variant>::wait_expert_routing_read() const {
    impl_->wait_expert_routing_read();
}

template <class Variant>
std::span<const std::uint32_t> Program<Variant>::expert_routing_counts() const noexcept {
    return impl_->expert_routing_counts();
}

// ------------------------------------------------------------------------------ startup

template <class Variant>
SequencePlanner<Variant> make_sequence_planner(DeviceContext&, const EngineOptions& options,
                                               runtime::lora::StartupSlots lora) {
    return SequencePlanner<Variant>(detail::make_sequence_planner_impl<Variant>(options, lora));
}

template <class Variant>
std::unique_ptr<Program<Variant>>
create_program(const typename Variant::ModelView& model, SequencePlan<Variant>&& plan,
               DeviceContext& device, std::string_view model_id, std::string_view weights_id,
               std::span<const std::uint8_t> artifact_fingerprint, ProgramHost<Variant>& host,
               runtime::GraphCapture capture) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("Qwen4 sequence plan is empty"); }
    if (!(plan.impl_->inputs.features == model.features)) {
        throw std::invalid_argument("Qwen4 loaded model features do not match the sequence plan");
    }
    const runtime::lora::StartupSlots& lora = plan.impl_->inputs.lora;
    if (lora.slots != (model.lora ? model.lora->slots : 0U) ||
        (model.lora && lora.sizing_rank != static_cast<std::uint32_t>(model.lora->rank))) {
        throw std::invalid_argument("Qwen4 adapter bank does not match the sequence plan");
    }
    auto impl = std::make_unique<detail::ProgramImpl<Variant>>(model, *plan.impl_, device, model_id,
                                                               weights_id, artifact_fingerprint,
                                                               host.impl_.get(), capture);
    if (host.impl_ == nullptr) { host.impl_ = impl->take_staging(); }
    plan.impl_.reset();
    return std::make_unique<Program<Variant>>(std::move(impl));
}

} // namespace ninfer::targets::qwen4
