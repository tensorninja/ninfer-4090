#pragma once

#include "ninfer/types.h"
#include "runtime/cache/continuation_cache.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "runtime/lora/slot_residency.h"
#include <ninfer/targets/muse_glimmer/frontend.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::targets::muse_glimmer {

// Owned host payload of a decoded continuation image; opaque outside the family runtime.
struct DecodedContinuation;

// One prompt boundary with its content-addressed continuation alias (see the Qwen3.8 family for
// the executor's use of `publish` and `rewrite_frontier`).
struct PromptBoundaryAlias {
    std::uint32_t depth   = 0;
    bool publish          = false;
    bool rewrite_frontier = false;
    std::string alias;
};

// A complete continuation image captured at one prompt boundary during prefill.
struct CapturedContinuation {
    std::uint32_t depth = 0;
    cache::ContinuationImage image;
};

struct FamilyTypes {
    using DecisionPrompt      = muse_glimmer::DecisionPrompt;
    using DecisionOutcome     = muse_glimmer::DecisionOutcome;
    using PreparedPrompt      = muse_glimmer::PreparedPrompt;
    using OutputSession       = muse_glimmer::OutputSession;
    using PublishedOutput     = muse_glimmer::PublishedOutput;
    using DecodedContinuation = muse_glimmer::DecodedContinuation;
};

namespace detail {
template <class Variant>
struct SequencePlanImpl;
template <class Variant>
struct SequencePlannerImpl;
template <class Variant>
struct RequestPlanImpl;
template <class Variant>
struct RequestBasePlanImpl;
template <class Variant>
class ProgramImpl;
template <class Variant>
struct ProgramHostImpl;
} // namespace detail

template <class Variant>
class SequencePlan {
public:
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl<Variant>> impl) noexcept;
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t request_transient_capacity_bytes() const noexcept;

    std::unique_ptr<detail::SequencePlanImpl<Variant>> impl_;
};

template <class Variant>
class SequencePlanner {
public:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl) noexcept;
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    // A lease must leave one complete logical context outside the tail.
    [[nodiscard]] bool dynamic_vision_fits(std::uint32_t main_page_groups,
                                           std::size_t pinned_vision_bytes) const;
    [[nodiscard]] SequencePlan<Variant> finalize(std::uint32_t main_page_groups) &&;

    std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl_;
};

template <class Variant>
class RequestBasePlan {
public:
    explicit RequestBasePlan(std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl) noexcept;
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

    std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl_;
};

template <class Variant>
class RequestPlan {
public:
    explicit RequestPlan(std::unique_ptr<detail::RequestPlanImpl<Variant>> impl) noexcept;
    RequestPlan(RequestPlan&&) noexcept;
    RequestPlan& operator=(RequestPlan&&) noexcept;
    ~RequestPlan();

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

    std::unique_ptr<detail::RequestPlanImpl<Variant>> impl_;
};

// The pinned host staging of a Program (decode and prefill I/O frames, every lane's turn
// checkpoint, the continuation transfer pipelines). The first Program allocates it from its plan
// and every later Program of the same plan borrows it, so its owner keeps it across suspend and
// resume rebuilds no host allocation. Empty until then.
template <class Variant>
class ProgramHost {
public:
    ProgramHost() noexcept;
    ProgramHost(ProgramHost&&) noexcept;
    ProgramHost& operator=(ProgramHost&&) noexcept;
    ~ProgramHost();

    std::unique_ptr<detail::ProgramHostImpl<Variant>> impl_;
};

// The engine-internal fixed-lane execution surface of the Muse Glimmer family: Text generation
// with prefix reuse and continuation tiers, and System One decisions. The call contract is the
// Qwen3.8 family Program's (src/targets/qwen3_8/export/ninfer/targets/qwen3_8/runtime.h),
// including its LoRA residency and decision calls. Decisions need the LoRA pool, whose adapter
// slots carry the pointer heads.
template <class Variant>
class Program {
public:
    explicit Program(std::unique_ptr<detail::ProgramImpl<Variant>> impl) noexcept;
    ~Program() noexcept;

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;

    [[nodiscard]] RequestBasePlan<Variant>
    plan_request_base(const PreparedPrompt& prompt,
                      const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] RequestPlan<Variant>
    plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                          const RequestBasePlan<Variant>& base,
                          std::span<const std::uint32_t> capture_depths);
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const RequestPlan<Variant>& plan,
                                      bool include_encoder = true) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane, const RequestPlan<Variant>& plan,
                                           bool include_encoder = true) const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;
    // Adapter residency, with the Qwen3.8 family Program's contract: the base weights (-1) are
    // always resident, and a pool adapter must be made resident before a request selecting it is
    // admitted. A running lane pins its adapter's slot; the least recently used unpinned slot is
    // restaged, and retained lanes holding the displaced adapter go out through
    // `release_retained`.
    [[nodiscard]] const runtime::lora::Bank& lora_bank() const;
    [[nodiscard]] bool
    ensure_adapter_resident(std::int32_t adapter,
                            const std::function<void(std::uint32_t)>& release_retained,
                            runtime::lora::Replacement* replacement = nullptr);
    // Stable cache scope for a pool adapter: "base", or its artifact content fingerprint as hex.
    [[nodiscard]] std::string adapter_scope(std::int32_t adapter) const;
    [[nodiscard]] std::uint64_t lora_stage_count() const noexcept;
    [[nodiscard]] double lora_stage_seconds() const noexcept;
    // Each slot's occupant in bank order; empty for a Program without a LoRA bank.
    [[nodiscard]] std::vector<runtime::lora::SlotState> lora_slot_states() const;
    // Pool index of the adapter whose state a retained lane holds; -1 for the base weights and
    // for a lane that retains nothing.
    [[nodiscard]] std::int32_t retained_lane_adapter(std::uint32_t lane) const noexcept;
    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                PreparedPrompt&& prompt,
                                                                RequestPlan<Variant>&& plan,
                                                                runtime::TransientRegion transient);
    // Advances a staged generation prefill or a decision by one unit.
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane);
    // System One decisions: a prefill-only lane whose units are its state chunks, its distinct
    // question images, branch passes and long-branch chunks. take_decision_lane returns the
    // probabilities and, when the plan allows reuse, leaves the state [0, state_tokens) retained
    // for a later decision of the same adapter and prompt-cache partition whose cache mode admits
    // its frontier (runtime/decision/prompt_cache.h). A decision-state image
    // (`@decision/muse_glimmer/v1/` aliases) holds a state prefix at one of the decision's cache
    // boundaries and serves only a decision whose state begins with exactly that prefix under the
    // same adapter. `capture_depths` are the interior boundaries this request builds (ascending);
    // the state prefill captures an image at each, drained through
    // take_captured_continuations_lane.
    [[nodiscard]] RequestBasePlan<Variant>
    plan_decision_base(const DecisionPrompt& prompt,
                       const runtime::ResolvedDecisionOptions& options);
    [[nodiscard]] RequestPlan<Variant>
    plan_decision_for_lane(std::uint32_t lane, const DecisionPrompt& prompt,
                           const RequestBasePlan<Variant>& base,
                           std::span<const std::uint32_t> capture_depths);
    [[nodiscard]] runtime::PrefillStepResult
    start_decision_lane(std::uint32_t lane, DecisionPrompt&& prompt, RequestPlan<Variant>&& plan,
                        runtime::TransientRegion transient);
    [[nodiscard]] DecisionOutcome take_decision_lane(std::uint32_t lane);
    [[nodiscard]] bool retained_lane_holds_decision(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::optional<std::string> decision_state_alias(const DecisionPrompt& prompt,
                                                                  std::uint32_t depth) const;
    [[nodiscard]] cache::ContinuationImage
    export_decision_state_background(std::uint32_t lane) const;
    [[nodiscard]] std::uint32_t
    preflight_decision_state_metadata(const cache::SessionCandidateDescriptor& candidate,
                                      const DecisionPrompt& prompt) const noexcept;
    [[nodiscard]] std::uint32_t
    preflight_decision_state(const cache::ContinuationImage& image, const DecisionPrompt& prompt,
                             std::int32_t adapter,
                             std::uint32_t* divergence_tokens = nullptr) const noexcept;
    [[nodiscard]] std::shared_ptr<DecodedContinuation>
    decode_decision_state(const cache::ContinuationImage& image) const;
    [[nodiscard]] ContinuationRestoreFailure
    import_decision_state_lane(std::uint32_t lane, const cache::ContinuationImage& image,
                               const DecodedContinuation& decoded, const DecisionPrompt& prompt,
                               std::int32_t adapter, runtime::KvPageFootprint entitlement) noexcept;
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets);
    void resolve_prefill_lane(std::uint32_t lane, bool terminal);
    void retire_lane(std::uint32_t lane);
    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted_tokens,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled);
    void abort_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::size_t retained_lane_resident_bytes(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::size_t
    retained_lane_reused_bytes(std::uint32_t lane, const RequestPlan<Variant>& plan) const noexcept;
    void evict_retained_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] cache::ContinuationImage export_continuation_lane(std::uint32_t lane) const;
    void fence_lane_for_export(std::uint32_t lane);
    [[nodiscard]] cache::ContinuationImage
    export_continuation_lane_background(std::uint32_t lane) const;
    [[nodiscard]] std::vector<PromptBoundaryAlias>
    boundary_aliases(const PreparedPrompt& prompt) const;
    [[nodiscard]] std::vector<CapturedContinuation>
    take_captured_continuations_lane(std::uint32_t lane);
    [[nodiscard]] std::uint32_t
    preflight_continuation_metadata(const cache::SessionCandidateDescriptor& candidate,
                                    const PreparedPrompt& prompt) const noexcept;
    [[nodiscard]] std::uint32_t
    preflight_continuation(const cache::ContinuationImage& image, const PreparedPrompt& prompt,
                           std::uint32_t* divergence_tokens = nullptr) const noexcept;
    [[nodiscard]] std::shared_ptr<DecodedContinuation>
    decode_continuation(const cache::ContinuationImage& image) const;
    [[nodiscard]] ContinuationRestoreFailure
    import_continuation_lane(std::uint32_t lane, const cache::ContinuationImage& image,
                             const DecodedContinuation& decoded, const PreparedPrompt& prompt,
                             std::int32_t adapter, runtime::KvPageFootprint entitlement) noexcept;
    [[nodiscard]] bool kv_reservation_fits(std::uint32_t text_pages,
                                           std::uint32_t backend_pages) const noexcept;
    [[nodiscard]] bool try_grow_decode_headroom(std::uint32_t lane);
    [[nodiscard]] runtime::KvPageFootprint lane_kv_footprint(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t retained_lane_depth(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t retained_lane_boundary_tokens(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::string retained_lane_digest(std::uint32_t lane) const;
    [[nodiscard]] std::vector<SlotCheckpoint> retained_lane_checkpoints(std::uint32_t lane) const;
    [[nodiscard]] runtime::RetainedSessionSnapshot save_retained_lane(std::uint32_t lane,
                                                                      std::string_view binding);
    [[nodiscard]] std::uint32_t
    restore_retained_lane(std::uint32_t lane, std::span<const std::uint8_t> snapshot,
                          std::string_view binding,
                          const std::function<void(std::uint32_t)>& release_retained);
    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;
    // Captures one decode graph that a Deferred construction has not captured yet, for the
    // executor's idle time; false when none is left.
    [[nodiscard]] bool capture_deferred_graph();

private:
    std::unique_ptr<detail::ProgramImpl<Variant>> impl_;
};

template <class Variant>
[[nodiscard]] SequencePlanner<Variant> make_sequence_planner(DeviceContext& device,
                                                             const EngineOptions& options,
                                                             runtime::lora::StartupSlots lora);

// `host` is empty or holds the staging of an earlier Program of the same plan.
template <class Variant>
[[nodiscard]] std::unique_ptr<Program<Variant>>
create_program(const typename Variant::ModelView& model, SequencePlan<Variant>&& plan,
               DeviceContext& device, std::string_view model_id, std::string_view weights_id,
               std::span<const std::uint8_t> artifact_fingerprint, ProgramHost<Variant>& host,
               runtime::GraphCapture capture);

} // namespace ninfer::targets::muse_glimmer
