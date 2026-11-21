#pragma once

// Inkling2 family Program: per-lane state, request lifecycle, chunked prefill, batched decode and
// the 48-visit schedule. Instantiated only by exact packages (their Variant supplies the
// configuration, the populated model view and the three leaf families).

#include <ninfer/targets/inkling2/leaf_calls.h>
#include <ninfer/targets/inkling2/runtime.h>
#include <ninfer/targets/inkling2/schedule.h>

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/block_attention_residual.h"
#include "ninfer/ops/embedding_rmsnorm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/relative_attention.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/short_conv.h"
#include "ninfer/ops/softcap.h"
#include "targets/inkling2/impl/runtime/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::targets::inkling2::detail {

// Output tokens reserved at admission; the rest of `max_tokens` is acquired per round
// (`try_grow_decode_headroom`) in steps of kDecodeGrowthChunkTokens, as in the Qwen3.8 family.
inline constexpr std::uint32_t kDecodeReservationWindow = 4096;
inline constexpr std::uint32_t kDecodeGrowthChunkTokens = 512;
// Device memory held back for instantiated decode graphs.
inline constexpr std::size_t kGraphAllowanceBytes = std::size_t{192} << 20;

template <class Variant>
struct SequencePlanImpl {
    PlanInputs inputs;
    std::uint32_t page_groups            = 0;
    std::uint32_t kv_capacity            = 0;
    std::size_t persistent_bytes         = 0;
    std::size_t workspace_bytes          = 0;
    std::size_t graph_allowance_bytes    = 0;
    std::size_t device_reservation_bytes = 0;
};

template <class Variant>
struct SequencePlannerImpl {
    PlanInputs inputs;
    runtime::SequenceCapacityCurve curve;
};

template <class Variant>
struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    bool allow_prefix_reuse           = false;
};

template <class Variant>
struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    // Resident prefix the request continues (zero for a cold prefill).
    std::uint32_t reuse_base = 0;
};

template <class Variant>
[[nodiscard]] std::unique_ptr<SequencePlanImpl<Variant>>
build_sequence_plan(const PlanInputs& inputs, std::uint32_t page_groups) {
    using Text                  = typename Variant::TextConfig;
    auto plan                   = std::make_unique<SequencePlanImpl<Variant>>();
    plan->inputs                = inputs;
    plan->page_groups           = page_groups;
    plan->kv_capacity           = page_groups * static_cast<std::uint32_t>(kPagedKVPageSize);
    plan->persistent_bytes      = plan_persistent<Text>(inputs, page_groups).bytes;
    plan->workspace_bytes       = workspace_bytes<Variant>(inputs);
    plan->graph_allowance_bytes = inputs.use_cuda_graph ? kGraphAllowanceBytes : 0;
    plan->device_reservation_bytes =
        plan->persistent_bytes + plan->workspace_bytes + plan->graph_allowance_bytes;
    return plan;
}

// Decode graph envelopes: the largest execution frontier each captured profile serves (its
// attention envelope is that frontier plus one). Ranges follow the relative-attention split policy:
// the sliding grid saturates at 1088 visible keys, the global grid is 32-key splits below 4096 and
// 256-key splits above, so later ranges double.
[[nodiscard]] inline std::vector<std::uint32_t> decode_graph_frontiers(std::uint32_t capacity) {
    std::vector<std::uint32_t> out;
    for (const std::uint32_t end : {127U, 511U, 1087U, 2047U, 4095U, 8191U, 16383U, 32767U, 65535U,
                                    131071U, 262143U, 524287U, 1048575U}) {
        if (end >= capacity - 1U) { break; }
        out.push_back(end);
    }
    out.push_back(capacity - 1U);
    return out;
}

// One captured decode round for B rows whose largest frontier is at most `max_frontier`.
struct DecodeGraphProfile {
    std::uint32_t max_frontier = 0;
    DecodeGraphDefinition definition;
};

// The executable of one batch size and the profile currently installed in it.
struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    DecodeGraphExecutable executable;
    std::size_t installed = 0;
};

enum class Lifecycle : std::uint8_t {
    Empty,
    Prefilling,
    Active,
    Pending,
    Complete,
};

enum class PendingKind : std::uint8_t {
    None,
    Begin,
    Ordinary,
};

// One lane: its model continuation (KV pages, frontiers, ledger) and the request it serves. The
// lane's fixed state (rings and conv slots) lives in the Program's persistent region at the lane
// index.
struct LaneState {
    Lifecycle lifecycle = Lifecycle::Empty;
    std::optional<PagedKVAllocation> kv;
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    bool retained = false;

    PendingKind pending        = PendingKind::None;
    std::uint32_t pending_base = 0;
    ops::SamplingConfig sampling;
    GenerationTimings timings;
    std::uint32_t kv_page_ceiling = 0;

    std::optional<PreparedPrompt> prompt;
    std::uint32_t cursor        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t reuse_base    = 0;
};

// The rows and addressing of one forward span: W columns for each of B lanes.
struct SpanControl {
    std::int32_t width = 1;
    std::int32_t batch = 1;
    // B = 1 prefill uses the sequence conv form on `conv_slot`; decode uses the snapshot form.
    bool sequence          = true;
    std::int32_t conv_slot = 0;
    Tensor tokens;     // I32 [W*B]
    Tensor positions;  // I32 [W,B]
    Tensor selectors;  // I32 [B]: lane = ring lane = block-table row
    Tensor conv_slots; // I32 [B]
    std::int32_t max_visible   = 1;
    std::int32_t readout_first = 0;
    std::int32_t readout       = 1;
    Tensor logical_positions; // I32 [R]
    const ops::SamplingConfig* sampling = nullptr;
    std::int32_t purpose                = ops::kSamplePurposeDecode;
};

template <class Variant>
class ProgramImpl {
public:
    using Text         = typename Variant::TextConfig;
    using Model        = typename Variant::ModelView;
    using SlidingLayer = typename Model::SlidingLayer;
    using GlobalLayer  = typename Model::GlobalLayer;
    using Geometry     = LaneStateGeometry<Text>;
    using Clock        = std::chrono::steady_clock;
    using BasePlan     = RequestBasePlan<Variant>;
    using Plan         = RequestPlan<Variant>;

    static constexpr float kEps = Text::rms_epsilon;

    ProgramImpl(const Model& model_in, const SequencePlanImpl<Variant>& plan,
                DeviceContext& device_in, std::string_view model_id_in,
                std::string_view weights_id_in, std::span<const std::uint8_t> fingerprint_in)
        : model(model_in), device(device_in), model_id(model_id_in), weights_id(weights_id_in),
          artifact_fingerprint(fingerprint_in.begin(), fingerprint_in.end()), inputs(plan.inputs),
          capacity(plan.inputs.capacity), kv_capacity(plan.kv_capacity),
          max_concurrency(plan.inputs.max_concurrency), prefill_chunk(plan.inputs.prefill_chunk),
          codec(plan.inputs.codec), layout(plan_persistent<Text>(plan.inputs, plan.page_groups)),
          persistent(layout.bytes), workspace(plan.workspace_bytes),
          graph_allowance_bytes(plan.graph_allowance_bytes), ingress_host(sizeof(DecodeIngress)),
          prefill_host(layout.prefill_io.region.bytes),
          egress_host(sizeof(std::int32_t) * kMaximumConcurrency) {
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        rings.emplace(backing, layout.rings);
        pool.emplace(backing, layout.pool);
        for (std::size_t index = 0; index < layout.conv.size(); ++index) {
            conv[index] = layout.conv[index].bind(backing);
        }
        token_counts   = layout.token_counts.bind(backing);
        blend_sync     = layout.blend_sync.bind(backing);
        prefill_io     = layout.prefill_io.bind(backing);
        ingress_device = layout.decode_ingress.bind(backing);
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        ingress  = static_cast<DecodeIngress*>(ingress_host.data());
        *ingress = DecodeIngress{};
        egress   = static_cast<std::int32_t*>(egress_host.data());
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) { lanes[lane] = LaneState{}; }
        device.synchronize();
        if (inputs.use_cuda_graph) { prepare_decode_graphs(); }
    }

    ProgramImpl(const ProgramImpl&)            = delete;
    ProgramImpl& operator=(const ProgramImpl&) = delete;

    ~ProgramImpl() noexcept {
        try {
            device.synchronize();
        } catch (...) {}
    }

    // ----------------------------------------------------------------------------- planning

    [[nodiscard]] BasePlan plan_request_base(const PreparedPrompt& prompt,
                                             const runtime::ResolvedExecutionOptions& options) {
        const std::size_t size = prompt.token_ids.size();
        if (size == 0) { throw std::invalid_argument("prompt must contain tokens"); }
        if (size > capacity) {
            throw std::invalid_argument("prompt exceeds configured context capacity");
        }
        for (const TokenId id : prompt.token_ids) {
            if (id < 0 || id >= Text::token_domain) {
                throw std::invalid_argument("prompt contains a token outside the model vocabulary");
            }
        }
        if (options.adapter != -1) {
            throw std::invalid_argument("the Inkling2 family registers no LoRA adapters");
        }
        auto base                             = std::make_unique<RequestBasePlanImpl<Variant>>();
        base->summary.prompt_tokens           = static_cast<std::uint32_t>(size);
        base->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t capacity_output   = capacity - base->summary.prompt_tokens + 1U;
        base->summary.effective_output_tokens =
            std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                                   ? FinishReason::OutputLimit
                                                   : FinishReason::ContextCapacity;
        base->summary.transient_alignment    = 1;
        base->summary.transient_bytes        = 0;
        base->sampling                       = translate_sampling(options.sampling);
        base->allow_prefix_reuse             = options.allow_prefix_reuse;
        const std::uint32_t full_output      = base->summary.effective_output_tokens == 0
                                                   ? 0U
                                                   : base->summary.effective_output_tokens - 1U;
        base->kv_page_entitlement            = pages_for_tokens(
            base->summary.prompt_tokens + std::min(full_output, kDecodeReservationWindow));
        base->kv_page_ceiling   = pages_for_tokens(base->summary.prompt_tokens + full_output);
        base->summary.admission = runtime::AdmissionResources{
            .active_lanes = 1, .main_kv_pages = base->kv_page_entitlement, .backend_kv_pages = 0};
        base->summary.service_work_quanta = service_work(base->summary, 0);
        return BasePlan(std::move(base));
    }

    [[nodiscard]] Plan plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                                             const BasePlan& base_plan,
                                             std::span<const std::uint32_t> capture_depths) {
        (void)prompt;
        (void)capture_depths;
        require_lane(lane);
        if (running(lanes[lane])) {
            throw std::logic_error("cannot plan a request while the lane is active");
        }
        if (base_plan.impl_ == nullptr) { throw std::logic_error("request base plan is empty"); }
        const RequestBasePlanImpl<Variant>& base = *base_plan.impl_;
        auto plan                                = std::make_unique<RequestPlanImpl<Variant>>();
        plan->summary                            = base.summary;
        plan->sampling                           = base.sampling;
        plan->kv_page_entitlement                = base.kv_page_entitlement;
        plan->kv_page_ceiling                    = base.kv_page_ceiling;
        plan->reuse_base                         = 0;
        return Plan(std::move(plan));
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const Plan& plan) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        const std::uint32_t old = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        return pool->can_replace_entitlement(old, plan.impl_->kv_page_entitlement);
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                              const Plan& plan) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        std::uint32_t reclaimable = 0;
        for (std::uint32_t other = 0; other < max_concurrency; ++other) {
            if (other != lane && lanes[other].retained && lanes[other].kv) {
                reclaimable += lanes[other].kv->page_entitlement();
            }
        }
        const std::uint32_t old    = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        const std::uint32_t needed = plan.impl_->kv_page_entitlement;
        if (needed > pool->logical_page_capacity() || old + reclaimable > pool->entitled_pages()) {
            return false;
        }
        const std::uint32_t committed = pool->entitled_pages() - old - reclaimable;
        return needed <= pool->page_group_count() - committed;
    }

    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept {
        return runtime::AdmissionResources{.active_lanes     = max_concurrency,
                                           .main_kv_pages    = pool->page_group_count(),
                                           .backend_kv_pages = 0};
    }

    [[nodiscard]] bool kv_reservation_fits(std::uint32_t pages,
                                           std::uint32_t backend) const noexcept {
        return pages != 0 && backend == 0 && pool->can_reserve(pages);
    }

    // ------------------------------------------------------------------------------ prefill

    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                PreparedPrompt&& prompt,
                                                                Plan&& plan_in,
                                                                runtime::TransientRegion) {
        require_lane(lane);
        if (plan_in.impl_ == nullptr) { throw std::invalid_argument("request plan is empty"); }
        const RequestPlanImpl<Variant>& plan = *plan_in.impl_;
        LaneState& state                     = lanes[lane];
        if (running(state)) { throw std::logic_error("staged prefill requires a free lane"); }
        const auto prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
        if (prompt_tokens != plan.summary.prompt_tokens) {
            throw std::invalid_argument("request plan does not describe the prepared prompt");
        }
        const auto started = Clock::now();
        try {
            state.kv.reset();
            state.retained = false;
            state.kv.emplace(pool->reserve(plan.kv_page_entitlement));
            state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
            state.kv->materialize_tokens(prompt_tokens, device.stream);
            reset_conv(lane);
            install_sampling(lane, plan.sampling);
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.timings            = {};
            state.kv_page_ceiling    = plan.kv_page_ceiling;
            state.pending            = PendingKind::None;
            state.prompt_tokens      = prompt_tokens;
            state.reuse_base         = plan.reuse_base;
            state.cursor             = plan.reuse_base;
            state.prompt.emplace(std::move(prompt));
            state.lifecycle = Lifecycle::Prefilling;
            state.timings.prefill_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
            return advance_prefill(lane);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
    }

    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane) {
        require_lane(lane);
        if (lanes[lane].lifecycle != Lifecycle::Prefilling) {
            throw std::logic_error("advance_prefill_lane requires a prefilling lane");
        }
        try {
            return advance_prefill(lane);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
    }

    void resolve_prefill_lane(std::uint32_t lane, bool terminal) {
        require_lane(lane);
        if (lanes[lane].pending != PendingKind::Begin) {
            throw std::logic_error("resolve_prefill_lane requires a pending prefill token");
        }
        resolve_pending(lane, terminal);
    }

    // ------------------------------------------------------------------------------- decode

    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> batch_lanes,
                 std::span<const runtime::RoundBudget> budgets) {
        const auto rows = static_cast<std::int32_t>(batch_lanes.size());
        if (rows == 0 || batch_lanes.size() > max_concurrency ||
            budgets.size() != batch_lanes.size()) {
            throw std::invalid_argument("decode batch membership is invalid");
        }
        std::int32_t max_visible = 1;
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::uint32_t lane = batch_lanes[row];
            require_lane(lane);
            if (std::find(batch_lanes.begin(),
                          batch_lanes.begin() + static_cast<std::ptrdiff_t>(row),
                          lane) != batch_lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
                throw std::invalid_argument("decode batch contains a duplicate lane");
            }
            const LaneState& state = lanes[lane];
            if (state.lifecycle != Lifecycle::Active ||
                budgets[row].generated_tokens_remaining == 0 || !state.kv ||
                state.execution_frontier >= capacity ||
                state.ledger_frontier != state.execution_frontier + 1 ||
                state.ledger.size() != state.ledger_frontier) {
                throw std::logic_error("decode batch row is not decode-ready");
            }
            max_visible =
                std::max(max_visible, static_cast<std::int32_t>(state.execution_frontier) + 1);
        }
        const auto start = Clock::now();
        try {
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                const std::uint32_t lane = batch_lanes[row];
                LaneState& state         = lanes[lane];
                const auto frontier      = static_cast<std::int32_t>(state.execution_frontier);
                ingress->tokens[row]     = state.ledger.back();
                ingress->positions[row]  = frontier;
                ingress->selectors[row]  = static_cast<std::int32_t>(lane);
                ingress->conv_slots[row] = committed_conv_slot(lane);
                ingress->logical_positions[row] = frontier + 1;
                ingress->sampling[row]          = state.sampling;
                state.kv->materialize_tokens(state.execution_frontier + 1, device.stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(ingress_device.data, ingress, sizeof(DecodeIngress),
                                       cudaMemcpyHostToDevice, device.stream));
            if (inputs.use_cuda_graph) {
                launch_decode_graph(rows, static_cast<std::uint32_t>(max_visible - 1));
            } else {
                run_span_and_sample(decode_span(rows, max_visible));
            }
            device.synchronize();
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                LaneState& state    = lanes[batch_lanes[row]];
                const TokenId token = egress[row];
                validate_token(token);
                state.pending_base = state.execution_frontier;
                state.ledger.push_back(token);
                state.pending   = PendingKind::Ordinary;
                state.lifecycle = Lifecycle::Pending;
                state.timings.decode_seconds += seconds;
            }
            return runtime::BatchedGeneratedRound{
                .tokens = std::span<const TokenId>(egress, batch_lanes.size())};
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            for (const std::uint32_t lane : batch_lanes) {
                if (lane < max_concurrency) { clear_lane(lane); }
            }
            throw;
        }
    }

    void resolve_pending_batch(std::span<const std::uint32_t> batch_lanes,
                               std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled) {
        if (batch_lanes.empty() || batch_lanes.size() > max_concurrency ||
            accepted.size() != batch_lanes.size() || terminal.size() != batch_lanes.size() ||
            cancelled.size() != batch_lanes.size()) {
            throw std::invalid_argument("pending batch resolution has inconsistent membership");
        }
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::uint32_t lane = batch_lanes[row];
            require_lane(lane);
            if (lanes[lane].lifecycle != Lifecycle::Pending ||
                lanes[lane].pending != PendingKind::Ordinary) {
                throw std::logic_error("pending batch no longer matches Program state");
            }
            if (cancelled[row] != 0) {
                clear_lane(lane);
                continue;
            }
            if (accepted[row] != 1) {
                throw std::logic_error("a non-speculative round commits its single token");
            }
            resolve_pending(lane, terminal[row] != 0);
        }
    }

    void retire_lane(std::uint32_t lane) {
        require_lane(lane);
        LaneState& state = lanes[lane];
        if (state.lifecycle != Lifecycle::Active || state.pending != PendingKind::None) {
            throw std::logic_error("retire_lane requires an active lane at a round boundary");
        }
        complete_lane(lane);
    }

    void abort_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency) { clear_lane(lane); }
    }

    [[nodiscard]] bool try_grow_decode_headroom(std::uint32_t lane) {
        if (lane >= max_concurrency) { return false; }
        LaneState& state = lanes[lane];
        if (!state.kv || !state.kv->valid()) { return false; }
        const auto required_tokens   = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(state.execution_frontier) + 1ULL));
        const std::uint32_t required = pages_for_tokens(required_tokens);
        const std::uint32_t current  = state.kv->page_entitlement();
        if (required <= current) { return true; }
        if (required > state.kv_page_ceiling) { return false; }
        const std::uint32_t chunked =
            std::min(capacity, required_tokens + kDecodeGrowthChunkTokens);
        for (const std::uint32_t tokens : {chunked, required_tokens}) {
            const std::uint32_t pages = std::max(
                current, std::clamp(pages_for_tokens(tokens), required, state.kv_page_ceiling));
            if (!pool->can_replace_entitlement(current, pages)) { continue; }
            std::array<PagedKVResize, 1> change{
                PagedKVResize{.allocation       = &*state.kv,
                              .mapped_pages     = state.kv->mapped_page_count(),
                              .page_entitlement = pages}};
            resize_paged_kv_bundle(change);
            return true;
        }
        return false;
    }

    // ----------------------------------------------------------------- retention and images

    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept {
        return lane < max_concurrency && lanes[lane].retained;
    }

    [[nodiscard]] std::size_t retained_lane_resident_bytes(std::uint32_t) const noexcept {
        return 0;
    }

    [[nodiscard]] std::size_t retained_lane_reused_bytes(std::uint32_t,
                                                         const Plan&) const noexcept {
        return 0;
    }

    void evict_retained_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency && lanes[lane].retained) { clear_lane(lane); }
    }

    [[nodiscard]] runtime::KvPageFootprint
    retained_lane_kv_footprint(std::uint32_t lane) const noexcept {
        if (!has_retained_lane(lane) || !lanes[lane].kv) { return {}; }
        return runtime::KvPageFootprint{.text_pages = lanes[lane].kv->page_entitlement()};
    }

    [[nodiscard]] std::uint32_t retained_lane_depth(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) ? lanes[lane].execution_frontier : 0U;
    }

    [[nodiscard]] std::uint32_t retained_lane_boundary_tokens(std::uint32_t) const noexcept {
        return 0;
    }

    [[nodiscard]] std::string retained_lane_digest(std::uint32_t) const { return {}; }

    [[nodiscard]] std::vector<SlotCheckpoint> retained_lane_checkpoints(std::uint32_t) const {
        return {};
    }

    [[nodiscard]] cache::ContinuationImage export_continuation_lane(std::uint32_t) const {
        throw std::logic_error("the Inkling2 Program retains no continuation to export");
    }

    void fence_lane_for_export(std::uint32_t) {}

    [[nodiscard]] cache::ContinuationImage
    export_continuation_lane_background(std::uint32_t) const {
        throw std::logic_error("the Inkling2 Program retains no continuation to export");
    }

    [[nodiscard]] std::vector<PromptBoundaryAlias> boundary_aliases(const PreparedPrompt&) const {
        return {};
    }

    [[nodiscard]] std::vector<CapturedContinuation>
    take_captured_continuations_lane(std::uint32_t) {
        return {};
    }

    [[nodiscard]] std::uint32_t
    preflight_continuation_metadata(const cache::SessionCandidateDescriptor&,
                                    const PreparedPrompt&) const noexcept {
        return 0;
    }

    [[nodiscard]] std::uint32_t preflight_continuation(const cache::ContinuationImage&,
                                                       const PreparedPrompt&,
                                                       std::uint32_t* divergence) const noexcept {
        if (divergence != nullptr) { *divergence = 0; }
        return 0;
    }

    [[nodiscard]] std::shared_ptr<DecodedContinuation>
    decode_continuation(const cache::ContinuationImage&) const {
        throw std::runtime_error("the Inkling2 Program has no continuation image codec");
    }

    [[nodiscard]] ContinuationRestoreFailure
    import_continuation_lane(std::uint32_t, const cache::ContinuationImage&,
                             const DecodedContinuation&, const PreparedPrompt&, std::int32_t,
                             runtime::KvPageFootprint) noexcept {
        return ContinuationRestoreFailure::MetadataMismatch;
    }

    [[nodiscard]] runtime::RetainedSessionSnapshot save_retained_lane(std::uint32_t,
                                                                      std::string_view) {
        throw std::runtime_error("the Inkling2 Program retains no session to save");
    }

    [[nodiscard]] std::uint32_t restore_retained_lane(std::uint32_t, std::span<const std::uint8_t>,
                                                      std::string_view,
                                                      const std::function<void(std::uint32_t)>&) {
        throw std::runtime_error("the Inkling2 Program cannot restore saved sessions");
    }

    // -------------------------------------------------------------------------- telemetry

    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept {
        return lane < max_concurrency ? lanes[lane].timings : GenerationTimings{};
    }

    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept {
        return {};
    }

    [[nodiscard]] MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.device      = device.device;
        out.max_context = capacity;
        out.kv_capacity = kv_capacity;
        out.kv_cache    = codec.storage;
        if (model.weights_arena != nullptr) {
            const DeviceArena& weights = *model.weights_arena;
            out.weights =
                ArenaMemorySummary{weights.capacity(), weights.used(), weights.peak_used()};
        }
        out.sequence =
            ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
        out.workspace =
            ArenaMemorySummary{workspace.capacity(), workspace.used(), workspace.peak_used()};
        out.cuda_graph_allowance_bytes = graph_allowance_bytes;
        out.cuda_graph_observed_bytes  = graph_observed_bytes;
        out.kv_payload_bytes           = layout.pool.payload_bytes() + layout.rings.payload_bytes();
        out.text_kv_bytes              = layout.pool.payload_bytes();
        return out;
    }

    void reset_memory_peaks() noexcept {
        if (model.weights_arena != nullptr) { model.weights_arena->reset_peak(); }
        persistent.reset_peak();
        workspace.reset_peak();
    }

    // ------------------------------------------------------------------------------ state

    const Model& model;
    DeviceContext& device;
    // Continuation identity (unit D's compatibility key).
    const std::string model_id;
    const std::string weights_id;
    const std::vector<std::uint8_t> artifact_fingerprint;
    const PlanInputs inputs;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const std::uint32_t prefill_chunk;
    const KvCodec codec;
    const PersistentLayout<Text> layout;

    DeviceArena persistent;
    WorkspaceArena workspace;
    const std::size_t graph_allowance_bytes;
    std::optional<CyclicKVCache> rings;
    std::optional<PagedKVPool> pool;
    std::array<Tensor, PersistentLayout<Text>::kConvTensors> conv{};
    Tensor token_counts;
    Tensor blend_sync; // zeroed with the persistent region; every blend leaves it zero
    Tensor prefill_io;
    DeviceSpan ingress_device;

    PinnedHostBuffer ingress_host;
    PinnedHostBuffer prefill_host;
    PinnedHostBuffer egress_host;
    DecodeIngress* ingress = nullptr;
    std::int32_t* egress   = nullptr;

    std::array<LaneState, kMaximumConcurrency> lanes{};

    // Decode graphs by batch size (index B-1), captured at construction.
    std::array<DecodeGraphFamily, kMaximumConcurrency> decode_graphs{};
    std::size_t graph_observed_bytes = 0;

private:
    static void require_lane_index(std::uint32_t lane, std::uint32_t lanes_count) {
        if (lane >= lanes_count) { throw std::out_of_range("request lane is out of range"); }
    }

    void require_lane(std::uint32_t lane) const { require_lane_index(lane, max_concurrency); }

    [[nodiscard]] static bool running(const LaneState& state) noexcept {
        return state.lifecycle == Lifecycle::Prefilling || state.lifecycle == Lifecycle::Active ||
               state.lifecycle == Lifecycle::Pending;
    }

    [[nodiscard]] static std::int32_t committed_conv_slot(std::uint32_t lane) noexcept {
        return static_cast<std::int32_t>(lane * Geometry::conv_slots);
    }

    [[nodiscard]] std::uint64_t service_work(const runtime::RequestPlanSummary& summary,
                                             std::uint32_t reuse_base) const noexcept {
        const std::uint32_t suffix = summary.prompt_tokens - reuse_base;
        const std::uint64_t prefill =
            suffix == 0 ? 1ULL : 1ULL + (static_cast<std::uint64_t>(suffix) - 1ULL) / prefill_chunk;
        const std::uint64_t decode =
            summary.effective_output_tokens == 0 ? 0ULL : summary.effective_output_tokens - 1ULL;
        return prefill + decode;
    }

    [[nodiscard]] static ops::SamplingConfig
    translate_sampling(const ResolvedSamplingParameters& in) {
        if (!(in.temperature >= 0.0F) || !(in.top_p > 0.0F) || !(in.min_p >= 0.0F)) {
            throw std::invalid_argument("sampling parameters are out of range");
        }
        return ops::SamplingConfig{.temperature       = in.temperature,
                                   .top_k             = in.top_k,
                                   .top_p             = in.top_p,
                                   .min_p             = in.min_p,
                                   .presence_penalty  = in.presence_penalty,
                                   .frequency_penalty = in.frequency_penalty,
                                   .seed              = in.seed,
                                   .token_counts      = nullptr};
    }

    void install_sampling(std::uint32_t lane, const ops::SamplingConfig& config) {
        Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(lane), 1);
        CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream));
        LaneState& state     = lanes[lane];
        state.sampling       = config;
        const bool penalties = config.presence_penalty != 0.0F || config.frequency_penalty != 0.0F;
        state.sampling.token_counts = penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    }

    // Zeroes every conv stream of the lane's committed slot: a sequence starts from zero history.
    void reset_conv(std::uint32_t lane) {
        const std::int32_t slot = committed_conv_slot(lane);
        for (Tensor& states : conv) {
            Tensor view = states.slice(2, slot, 1);
            CUDA_CHECK(cudaMemsetAsync(view.data, 0, view.bytes(), device.stream));
        }
    }

    static void validate_token(TokenId token) {
        if (token < 0 || token >= Text::token_domain) {
            throw RoundFault("sampled token " + std::to_string(token) +
                             " is outside the vocabulary");
        }
    }

    void clear_lane(std::uint32_t lane) noexcept {
        LaneState& state = lanes[lane];
        state.kv.reset();
        state.prompt.reset();
        state.ledger.clear();
        state.execution_frontier = 0;
        state.ledger_frontier    = 0;
        state.retained           = false;
        state.pending            = PendingKind::None;
        state.lifecycle          = Lifecycle::Empty;
    }

    // A finished request: the lane releases its pages. Retention of finished sessions joins with
    // the continuation-state transactions.
    void complete_lane(std::uint32_t lane) noexcept {
        GenerationTimings timings = lanes[lane].timings;
        clear_lane(lane);
        lanes[lane].timings   = timings;
        lanes[lane].lifecycle = Lifecycle::Complete;
    }

    void resolve_pending(std::uint32_t lane, bool terminal) {
        LaneState& state = lanes[lane];
        if (state.lifecycle != Lifecycle::Pending) {
            throw std::logic_error("pending resolution requires a pending round");
        }
        if (state.pending == PendingKind::Begin) {
            state.execution_frontier = state.prompt_tokens;
            state.ledger_frontier    = state.prompt_tokens + 1;
        } else {
            state.execution_frontier = state.pending_base + 1;
            state.ledger_frontier    = state.pending_base + 2;
        }
        if (state.ledger.size() != state.ledger_frontier) {
            throw std::logic_error("resolved round did not establish a valid frontier");
        }
        state.pending = PendingKind::None;
        if (terminal) {
            complete_lane(lane);
            return;
        }
        state.kv->trim_tokens(state.execution_frontier);
        state.lifecycle = Lifecycle::Active;
    }

    [[nodiscard]] runtime::PrefillStepResult advance_prefill(std::uint32_t lane) {
        LaneState& state          = lanes[lane];
        const auto started        = Clock::now();
        const std::uint32_t begin = state.cursor;
        const std::uint32_t end   = std::min(state.prompt_tokens, begin + prefill_chunk);
        const auto width          = static_cast<std::int32_t>(end - begin);
        const bool last           = end == state.prompt_tokens;

        auto* host = static_cast<std::int32_t*>(prefill_host.data());
        const std::span<const TokenId> ids(state.prompt->token_ids);
        for (std::int32_t column = 0; column < width; ++column) {
            host[column]                 = ids[begin + static_cast<std::uint32_t>(column)];
            host[prefill_chunk + column] = static_cast<std::int32_t>(begin) + column;
        }
        host[2 * prefill_chunk] = static_cast<std::int32_t>(lane);
        CUDA_CHECK(cudaMemcpyAsync(prefill_io.data, host, prefill_io.bytes(),
                                   cudaMemcpyHostToDevice, device.stream));
        if (last) {
            ingress->logical_positions[0] = static_cast<std::int32_t>(state.prompt_tokens);
            ingress->sampling[0]          = state.sampling;
            CUDA_CHECK(cudaMemcpyAsync(ingress_device.data, ingress, sizeof(DecodeIngress),
                                       cudaMemcpyHostToDevice, device.stream));
        }

        const auto base = static_cast<std::int32_t>(prefill_chunk);
        auto* io        = static_cast<std::int32_t*>(prefill_io.data);
        SpanControl span;
        span.width             = width;
        span.batch             = 1;
        span.sequence          = true;
        span.conv_slot         = committed_conv_slot(lane);
        span.tokens            = Tensor(io, DType::I32, {width});
        span.positions         = Tensor(io + base, DType::I32, {width, 1});
        span.selectors         = Tensor(io + 2 * base, DType::I32, {1});
        span.max_visible       = static_cast<std::int32_t>(end);
        span.readout_first     = width - 1;
        span.readout           = 1;
        span.logical_positions = logical_positions_tensor(1);
        span.sampling          = sampling_device();
        span.purpose           = ops::kSamplePurposePrefill;
        if (last) {
            run_span_and_sample(span);
        } else {
            run_span(span, nullptr);
        }
        device.synchronize();
        state.cursor = end;
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        runtime::PrefillStepResult result;
        result.summary                 = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                                               .reused_prompt_tokens = state.reuse_base,
                                                               .prefix_reuse_path    = PrefixReusePath::FullReset};
        result.processed_prompt_tokens = end - begin;
        result.host_input_consumed     = true;
        if (!last) { return result; }

        const TokenId token = egress[0];
        validate_token(token);
        state.ledger.push_back(token);
        state.prompt.reset();
        state.pending   = PendingKind::Begin;
        state.lifecycle = Lifecycle::Pending;
        result.complete = true;
        result.round    = runtime::GeneratedRound{.tokens = std::span<const TokenId>(egress, 1)};
        return result;
    }

    [[nodiscard]] Tensor logical_positions_tensor(std::int32_t rows) const {
        auto* base = static_cast<std::uint8_t*>(ingress_device.data) +
                     offsetof(DecodeIngress, logical_positions);
        return Tensor(base, DType::I32, {rows});
    }

    [[nodiscard]] const ops::SamplingConfig* sampling_device() const {
        return reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<std::uint8_t*>(ingress_device.data) + offsetof(DecodeIngress, sampling));
    }

    [[nodiscard]] SpanControl decode_span(std::int32_t rows, std::int32_t max_visible) const {
        auto* base       = static_cast<std::uint8_t*>(ingress_device.data);
        const auto field = [&](std::size_t offset) {
            return reinterpret_cast<std::int32_t*>(base + offset);
        };
        SpanControl span;
        span.width       = 1;
        span.batch       = rows;
        span.sequence    = false;
        span.tokens      = Tensor(field(offsetof(DecodeIngress, tokens)), DType::I32, {rows});
        span.positions   = Tensor(field(offsetof(DecodeIngress, positions)), DType::I32, {1, rows});
        span.selectors   = Tensor(field(offsetof(DecodeIngress, selectors)), DType::I32, {rows});
        span.conv_slots  = Tensor(field(offsetof(DecodeIngress, conv_slots)), DType::I32, {rows});
        span.max_visible = max_visible;
        span.readout_first     = 0;
        span.readout           = rows;
        span.logical_positions = logical_positions_tensor(rows);
        span.sampling          = sampling_device();
        span.purpose           = ops::kSamplePurposeDecode;
        return span;
    }

    // Captures every decode profile of every batch size and instantiates one executable per batch
    // size. Profiles of one batch size share their topology and differ only in the attention
    // envelope, so switching profiles is an executable update. The workspace is empty here and at
    // every decode round, so the captured scratch addresses are the replayed ones.
    void prepare_decode_graphs() {
        std::size_t free_before = 0;
        std::size_t total       = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
        const std::vector<std::uint32_t> frontiers = decode_graph_frontiers(capacity);
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            DecodeGraphFamily& family = decode_graphs[batch - 1];
            family.profiles.resize(frontiers.size());
            for (std::size_t index = 0; index < frontiers.size(); ++index) {
                DecodeGraphProfile& profile = family.profiles[index];
                profile.max_frontier        = frontiers[index];
                const SpanControl span =
                    decode_span(static_cast<std::int32_t>(batch),
                                static_cast<std::int32_t>(frontiers[index] + 1));
                profile.definition.capture(device.stream, [&] { run_span_and_sample(span); });
            }
            family.executable.instantiate(family.profiles.front().definition);
            family.installed = 0;
            family.executable.upload(device.stream);
        }
        device.synchronize();
        std::size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        graph_observed_bytes = free_before > free_after ? free_before - free_after : 0;
    }

    void launch_decode_graph(std::int32_t rows, std::uint32_t max_frontier) {
        DecodeGraphFamily& family = decode_graphs[static_cast<std::size_t>(rows - 1)];
        const auto it             = std::find_if(family.profiles.begin(), family.profiles.end(),
                                                 [&](const DecodeGraphProfile& profile) {
                                         return max_frontier <= profile.max_frontier;
                                     });
        if (it == family.profiles.end()) {
            throw std::logic_error("decode frontier exceeds CUDA Graph coverage");
        }
        const auto index = static_cast<std::size_t>(it - family.profiles.begin());
        if (family.installed != index) {
            family.executable.update(it->definition);
            family.installed = index;
        }
        family.executable.launch(device.stream);
    }

    // Runs the span and samples its readout columns into `egress` (host, after the caller's
    // synchronization).
    void run_span_and_sample(const SpanControl& span) {
        auto scope          = workspace.scope();
        SpanBuffers buffers = allocate_span<Text>(workspace, span.width, span.batch, span.readout);
        run_visits(span, buffers);
        readout(span, buffers);
        CUDA_CHECK(cudaMemcpyAsync(egress, buffers.sampled.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(span.readout),
                                   cudaMemcpyDeviceToHost, device.stream));
    }

    void run_span(const SpanControl& span, SpanBuffers*) {
        auto scope          = workspace.scope();
        SpanBuffers buffers = allocate_span<Text>(workspace, span.width, span.batch, span.readout);
        run_visits(span, buffers);
    }

    // ------------------------------------------------------------------ the visit schedule

    struct StackState {
        std::int32_t blocks  = 0; // completed blocks: slabs [0, blocks)
        std::int32_t partial = 0; // slab of the running partial
    };

    [[nodiscard]] static Tensor slab(const SpanBuffers& b, std::int32_t index) {
        return b.stack.slice(2, index, 1);
    }

    [[nodiscard]] static Tensor slabs(const SpanBuffers& b, std::int32_t first,
                                      std::int32_t count) {
        return count == 0 ? Tensor() : b.stack.slice(2, first, count);
    }

    // Vision seam: image placeholder rows of `embeddings` are replaced here, after the embedding
    // RMSNorm and before visit 0. Text-only spans leave them unchanged.
    void scatter_vision(const SpanControl&, Tensor&) {}

    // DSpark seam: the drafter's target features are the outputs of visits 4, 22 and 40 and the
    // final normed hidden of every committed position. Nothing consumes them without a drafter.
    void capture_visit_output(const SpanControl&, int, const Tensor&) {}

    void run_visits(const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream = device.stream;
        Tensor x0           = slab(b, 0);
        ops::embedding_rmsnorm(span.tokens, model.embedding, model.embedding_norm, kEps, x0,
                               stream);
        scatter_vision(span, x0);
        StackState stack;
        for (int index = 0; index < kVisits<Text>; ++index) {
            const Visit& visit = kSchedule<Text>[static_cast<std::size_t>(index)];
            if (visit.restarts_pass) {
                // The bank is the previous pass's block and final partial (slabs 2 and 3); the
                // stack restarts from the prelude's state ([E], P = b0 in slab 1).
                if (stack.blocks != 3 || stack.partial != 3) {
                    throw std::logic_error("core pass ended with an unexpected stack");
                }
                const Tensor source = slabs(b, 2, 2);
                Tensor bank         = slabs(b, kBankSlab, 2);
                CUDA_CHECK(cudaMemcpyAsync(bank.data, source.data,
                                           2 * static_cast<std::size_t>(slab(b, 0).bytes()),
                                           cudaMemcpyDeviceToDevice, stream));
                stack = StackState{.blocks = 1, .partial = 1};
            }
            if (visit.global) {
                run_visit(model.global[static_cast<std::size_t>(Text::global_index(visit.layer))],
                          visit, index, span, b, stack);
            } else {
                run_visit(model.sliding[static_cast<std::size_t>(Text::sliding_index(visit.layer))],
                          visit, index, span, b, stack);
            }
            capture_visit_output(span, index, slab(b, stack.partial));
        }
        if (stack.blocks != 4 || stack.partial != 4) {
            throw std::logic_error("coda ended with an unexpected stack");
        }
        // Final read over [E, b0, c^2, P^2, d] for the readout columns only.
        const Tensor blocks = slabs(b, 0, stack.blocks).slice(1, span.readout_first, span.readout);
        const Tensor last   = slab(b, stack.partial).slice(1, span.readout_first, span.readout);
        const std::array<Tensor, 1> norm{model.final_norm};
        Tensor hidden = b.hidden;
        ops::block_attention_residual(blocks, last, Tensor(), model.queries.output, norm, kEps,
                                      kEps, hidden, stream);
    }

    void readout(const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream = device.stream;
        ops::linear_fp32(b.hidden, model.unembed, b.logits, stream);
        Tensor real = b.logits.slice(0, 0, Text::token_domain);
        ops::tanh_softcap(real, Text::logit_softcap, real, stream);
        ops::sample(b.logits, b.sampled, Text::token_domain, span.sampling, span.logical_positions,
                    span.purpose, workspace, stream);
    }

    // One conv stream of one visit, in the span's form.
    void conv_static(const SpanControl& span, int visit, std::size_t stream_index, const Tensor& x,
                     const Tensor& weight, const Tensor& residual, const Tensor& addend,
                     Tensor& out) {
        Tensor& states              = conv[static_cast<std::size_t>(visit) * 4 + stream_index];
        const std::int32_t channels = x.ne[0];
        const Tensor taps           = weight.view({Text::conv_kernel, channels});
        if (span.sequence) {
            Tensor state = states.slice(2, span.conv_slot, 1);
            ops::short_conv(x, taps, state, state, residual, addend, out, device.stream);
            return;
        }
        const auto shaped = [&](const Tensor& t) {
            return t.data == nullptr ? Tensor() : t.view({channels, span.width, span.batch});
        };
        const ops::ShortConvSnapshotStream one{.x        = shaped(x),
                                               .weight   = taps,
                                               .states   = states,
                                               .residual = shaped(residual),
                                               .addend   = shaped(addend),
                                               .out      = shaped(out)};
        ops::short_conv_snapshot({&one, 1}, Tensor(), span.conv_slots, span.conv_slots,
                                 device.stream);
    }

    // The key and value convolutions of one visit (k_lin -> k_conv, v_lin -> v_conv). `key_weight`
    // and `value_weight` are the static taps; the dynamic (global) form adds the per-token taps.
    // The snapshot form convolves both streams in one launch.
    template <bool Dynamic>
    void conv_key_value(const SpanControl& span, int visit, const Tensor& key_weight,
                        const Tensor& value_weight, SpanBuffers& b) {
        const std::int32_t channels = b.k_lin.ne[0];
        const auto states           = [&](std::size_t stream_index) -> Tensor& {
            return conv[static_cast<std::size_t>(visit) * 4 + stream_index];
        };
        const auto weight = [&](const Tensor& w) {
            return Dynamic ? w : w.view({Text::conv_kernel, channels});
        };
        if (span.sequence) {
            const auto one = [&](std::size_t stream_index, const Tensor& x, const Tensor& w,
                                 const Tensor& taps, Tensor& out) {
                Tensor state = states(stream_index).slice(2, span.conv_slot, 1);
                if constexpr (Dynamic) {
                    ops::dynamic_short_conv(x, taps, w, state, state, out, device.stream);
                } else {
                    ops::short_conv(x, weight(w), state, state, Tensor(), Tensor(), out,
                                    device.stream);
                }
            };
            one(kConvKey, b.k_lin, key_weight, b.key_taps, b.k_conv);
            one(kConvValue, b.v_lin, value_weight, b.value_taps, b.v_conv);
            return;
        }
        const auto stream = [&](std::size_t stream_index, const Tensor& x, const Tensor& w,
                                const Tensor& taps, const Tensor& out) {
            return ops::ShortConvSnapshotStream{
                .x      = x.view({channels, span.width, span.batch}),
                .weight = weight(w),
                .taps   = Dynamic ? taps.view({taps.ne[0], span.width, span.batch}) : Tensor(),
                .states = states(stream_index),
                .out    = out.view({channels, span.width, span.batch})};
        };
        const std::array<ops::ShortConvSnapshotStream, 2> streams{
            stream(kConvKey, b.k_lin, key_weight, b.key_taps, b.k_conv),
            stream(kConvValue, b.v_lin, value_weight, b.value_taps, b.v_conv)};
        if constexpr (Dynamic) {
            ops::dynamic_short_conv_snapshot(streams, Tensor(), span.conv_slots, span.conv_slots,
                                             device.stream);
        } else {
            ops::short_conv_snapshot(streams, Tensor(), span.conv_slots, span.conv_slots,
                                     device.stream);
        }
    }

    [[nodiscard]] PagedKVBatchLayerView global_view(std::uint32_t slot) const {
        const std::size_t stride = codec.quantized() ? 4U : 2U;
        const std::size_t base   = static_cast<std::size_t>(slot) * stride;
        return PagedKVBatchLayerView{
            .k_pages       = pool->plane(base),
            .v_pages       = pool->plane(base + 1),
            .k_scale_pages = codec.quantized() ? pool->plane(base + 2) : Tensor(),
            .v_scale_pages = codec.quantized() ? pool->plane(base + 3) : Tensor(),
            .block_tables  = pool->block_tables(),
            .head_dim      = Text::head_dim,
            .num_kv_heads  = Text::kv_heads,
            .dtype         = codec.dtype,
            .quant_group   = codec.quant_group,
            .packed_v      = codec.packed_v,
            .rotate_k      = codec.rotate_k,
            .rotate_v      = codec.rotate_v,
            .packed_k      = codec.packed_k,
            .e8_root       = codec.e8_root,
        };
    }

    // The two reads of the four messages of core layer `layer` over the bank, in stream order
    // (k, v, q, mlp).
    std::array<ops::BlockAttentionResidualRead, 2> message_reads(int layer, SpanBuffers& b) {
        const std::int32_t j  = layer - Text::core_begin;
        const Tensor bank     = slabs(b, kBankSlab, 1);
        const Tensor bank_end = slab(b, kBankSlab + 1);
        return {ops::BlockAttentionResidualRead{
                    .blocks  = bank,
                    .last    = bank_end,
                    .queries = model.queries.cross_pass_kv.slice(1, 2 * j, 2),
                    .out     = b.messages.slice(2, 0, 2),
                },
                ops::BlockAttentionResidualRead{
                    .blocks  = bank,
                    .last    = bank_end,
                    .queries = model.queries.cross_pass.slice(1, 2 * j, 2),
                    .out     = b.messages.slice(2, 2, 2),
                }};
    }

    template <class Layer>
    void run_visit(const Layer& w, const Visit& visit, int index, const SpanControl& span,
                   SpanBuffers& b, StackState& stack) {
        constexpr bool kGlobal            = std::is_same_v<Layer, GlobalLayer>;
        cudaStream_t stream               = device.stream;
        const int layer                   = visit.layer;
        const std::int32_t queries        = kGlobal ? 3 : 1;
        const std::array<Tensor, 3> norms = [&] {
            if constexpr (kGlobal) {
                return std::array<Tensor, 3>{w.query_input_norm, w.key_input_norm,
                                             w.value_input_norm};
            } else {
                return std::array<Tensor, 3>{w.attention_norm, w.attention_norm, w.attention_norm};
            }
        }();
        const auto input     = [&](std::int32_t q) { return b.inputs.slice(2, q, 1); };
        const Tensor partial = slab(b, stack.partial);
        const Tensor blocks  = slabs(b, 0, stack.blocks);

        // Attention inputs.
        if (layer == 0) {
            Tensor out = input(0);
            ops::rmsnorm(partial, norms[0], kEps, false, out, stream);
        } else if (!visit.controlled) {
            Tensor out = b.inputs.slice(2, 0, queries);
            ops::block_attention_residual(
                blocks, partial, Tensor(),
                model.queries.attention[static_cast<std::size_t>(layer - 1)],
                std::span<const Tensor>(norms.data(), static_cast<std::size_t>(queries)), kEps,
                kEps, out, stream);
        } else {
            // The attention read (when it runs) and the two message reads, in one launch.
            const auto messages = message_reads(layer, b);
            std::array<ops::BlockAttentionResidualRead, 3> reads{};
            std::size_t read_count    = 0;
            const auto attention_read = [&](const Tensor& out) {
                reads[read_count++] = ops::BlockAttentionResidualRead{
                    .blocks  = blocks,
                    .last    = partial,
                    .queries = model.queries.attention[static_cast<std::size_t>(layer - 1)],
                    .out     = out,
                };
            };
            std::array<Tensor, 3> dest;
            if (visit.restarts_pass) {
                // Layer 6's unnormed input over [E, P_prelude] is the same for passes 1 and 2.
                if constexpr (kGlobal) {
                    throw std::logic_error("the first core layer must be a sliding layer");
                }
                if (visit.pass == 1) { attention_read(b.prelude_mix); }
                dest = {b.prelude_mix, b.prelude_mix, b.prelude_mix};
            } else {
                attention_read(b.attn_mix.slice(2, 0, queries));
                const auto mix = [&](std::int32_t q) { return b.attn_mix.slice(2, q, 1); };
                dest           = kGlobal ? std::array<Tensor, 3>{mix(0), mix(1), mix(2)}
                                         : std::array<Tensor, 3>{mix(0), mix(0), mix(0)};
            }
            reads[read_count++] = messages[0];
            reads[read_count++] = messages[1];
            ops::block_attention_residual(
                std::span<const ops::BlockAttentionResidualRead>(reads.data(), read_count), kEps,
                kEps, stream);
            const auto message = [&](std::int32_t m) { return b.messages.slice(2, m, 1); };
            const std::array<ControllerStreamCall, 3> calls{
                ControllerStreamCall{0, dest[0], message(2), norms[0], input(0)},
                ControllerStreamCall{1, dest[1], message(0), norms[1], input(1)},
                ControllerStreamCall{2, dest[2], message(1), norms[2], input(2)},
            };
            Variant::blend(model.controllers[static_cast<std::size_t>(layer - Text::core_begin)],
                           calls, blend_sync, stream);
        }
        const bool shared_input = layer == 0 || (!kGlobal && !visit.controlled);
        const Tensor xq         = input(0);
        const Tensor xk         = shared_input ? input(0) : input(1);
        const Tensor xv         = shared_input ? input(0) : input(2);

        // Attention.
        AttentionProjections projections{.q          = b.q,
                                         .k          = b.k_lin,
                                         .v          = b.v_lin,
                                         .r          = b.r,
                                         .gate       = b.gate,
                                         .sink       = b.sink,
                                         .key_taps   = b.key_taps,
                                         .value_taps = b.value_taps};
        Variant::project_attention(w.projection, xq, xk, xv, projections, stream);
        if constexpr (kGlobal) {
            conv_key_value<true>(span, index, w.key_conv_static_taps, w.value_conv_static_taps, b);
        } else {
            conv_key_value<false>(span, index, w.key_conv, w.value_conv, b);
        }
        const std::int32_t width = span.width;
        const std::int32_t rows  = span.batch;
        Tensor q3                = b.q.view({Text::query_size, width, rows});
        Tensor r3                = b.r.view({Text::relative_size, width, rows});
        const Tensor k3          = b.k_conv.view({Text::kv_size, width, rows});
        const Tensor v3          = b.v_conv.view({Text::kv_size, width, rows});
        const Tensor sink3       = b.sink.view({Text::query_heads, width, rows});
        const Tensor gate3       = b.gate.view({Text::query_size, width, rows});
        Tensor attention3        = b.attention.view({Text::query_size, width, rows});
        const ops::RelativeAttentionBatch batch{
            .positions = span.positions, .selectors = span.selectors, .valid = Tensor()};
        const ops::RelativeAttentionCache cache = [&]() -> ops::RelativeAttentionCache {
            if constexpr (kGlobal) {
                return global_view(visit.global_slot);
            } else {
                return ops::RelativeSlidingCache{.ring = rings->layer_view(visit.sliding_slot),
                                                 .displaced_k = b.displaced_k,
                                                 .displaced_v = b.displaced_v};
            }
        }();
        ops::relative_attention_prologue(q3, k3, v3, r3, w.geometry.query_clip_scale,
                                         w.geometry.relative_clip_scale, batch, cache, stream);
        ops::relative_attention(q3, r3, w.geometry.relative_profile, sink3, gate3, batch, cache,
                                span.max_visible, workspace, attention3, stream);
        Variant::project_output(w.projection, b.attention, b.projected, stream);
        conv_static(span, index, kConvAttention, b.projected, w.sublayers.attention_conv, Tensor(),
                    Tensor(), b.attn_out);

        // MLP input.
        const std::array<Tensor, 1> mlp_norm{w.sublayers.mlp_norm};
        const std::span<const Tensor> mlp_norms =
            visit.controlled ? std::span<const Tensor>() : std::span<const Tensor>(mlp_norm);
        Tensor mlp_target = visit.controlled ? b.mlp_mix : b.mlp_in;
        if (visit.starts_block) {
            if (stack.partial != stack.blocks) {
                throw std::logic_error("block boundary with the partial outside its slab");
            }
            ops::block_attention_residual(slabs(b, 0, stack.blocks + 1), b.attn_out, Tensor(),
                                          model.queries.mlp[static_cast<std::size_t>(layer)],
                                          mlp_norms, kEps, kEps, mlp_target, stream);
        } else {
            ops::block_attention_residual(blocks, partial, b.attn_out,
                                          model.queries.mlp[static_cast<std::size_t>(layer)],
                                          mlp_norms, kEps, kEps, mlp_target, stream);
        }
        if (visit.controlled) {
            const std::array<ControllerStreamCall, 1> call{ControllerStreamCall{
                3, b.mlp_mix, b.messages.slice(2, 3, 1), w.sublayers.mlp_norm, b.mlp_in}};
            Variant::blend(model.controllers[static_cast<std::size_t>(layer - Text::core_begin)],
                           call, blend_sync, stream);
        }

        // MoE, its conv and the residual update.
        Variant::post_mixer(w.post_mixer, b.mlp_in, b.moe, workspace, stream);
        if (visit.starts_block) {
            stack.blocks += 1;
            Tensor out = slab(b, kScratchSlab);
            conv_static(span, index, kConvMlp, b.moe, w.sublayers.mlp_conv, Tensor(), b.attn_out,
                        out);
            stack.partial = kScratchSlab;
        } else {
            const std::int32_t target = stack.partial == kScratchSlab ? stack.blocks : kScratchSlab;
            Tensor out                = slab(b, target);
            conv_static(span, index, kConvMlp, b.moe, w.sublayers.mlp_conv, partial, b.attn_out,
                        out);
            stack.partial = target;
        }
    }
};

} // namespace ninfer::targets::inkling2::detail
