#pragma once

// Muse Glimmer family Program: per-lane state, request lifecycle, chunked prefill, batched decode
// and the 52-layer Text schedule. Instantiated only by exact packages (their Variant supplies the
// configuration, the populated model view and the leaf families).
//
// Every projection reads per-token INT8 activations (the checkpoint's trained profile) in every
// phase, so a token's numerics never depend on the phase or width of the call it runs in.

#include <ninfer/targets/muse_glimmer/runtime.h>

#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/cyclic_kv_cache.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/pinned_transfer.h"
#include "core/state_pieces.h"
#include "ninfer/ops/affine_linear.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/kv_cache_append_prefix.h"
#include "ninfer/ops/qk_rmsnorm_rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/softcap.h"
#include "ninfer/ops/token_logprobs.h"
#include "runtime/contract/logprob_rows.h"
#include "runtime/generation/speculative_stats.h"
#include "targets/muse_glimmer/impl/runtime/continuation_image.h"
#include "targets/muse_glimmer/impl/runtime/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::muse_glimmer::detail {

// Output tokens reserved at admission; the rest of `max_tokens` is acquired per round
// (`try_grow_decode_headroom`) in steps of kDecodeGrowthChunkTokens, as in the Qwen3.8 family.
inline constexpr std::uint32_t kDecodeReservationWindow = 4096;
inline constexpr std::uint32_t kDecodeGrowthChunkTokens = 512;
// Device memory held back for each instantiated decode graph executable (one per batch size and
// frontier profile). Measured at about 6.3 MiB each on the 30B package (452 MiB for 8 x 9).
inline constexpr std::size_t kGraphExecutableAllowanceBytes = std::size_t{8} << 20;
// Pinned staging of each continuation transfer pipeline (two slots).
inline constexpr std::size_t kContinuationTransferBytes = std::size_t{16} << 20;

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
    // How the request scores its tokens when it asked for log probabilities.
    std::optional<runtime::LogprobScoring> logprobs;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    // The caller allows prefix reuse and the prompt carries its identity: the request may continue
    // a resident state, captures and retains its own, and publishes.
    bool reusable = false;
    // Depths of the prompt's publish boundaries strictly inside the prompt.
    std::vector<std::uint32_t> publish_depths;
};

template <class Variant>
struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::optional<runtime::LogprobScoring> logprobs;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    // Resident prefix the request continues (zero for a cold prefill).
    std::uint32_t reuse_base = 0;
    PrefixReusePath reuse    = PrefixReusePath::FullReset;
    bool reusable            = false;
    // Publish boundaries this lane prefills through, each exported as a prefix image.
    std::vector<std::uint32_t> capture_frontiers;
};

// Decode graph envelopes: the largest execution frontier each captured profile serves (its global
// attention envelope is that frontier plus one). The head-128 split-KV grid grows with the visible
// keys until it saturates at 16384 keys for one row (fewer for wider batches), so the ranges
// double up to there and one profile covers the rest of the context.
[[nodiscard]] inline std::vector<std::uint32_t> decode_graph_frontiers(std::uint32_t capacity) {
    std::vector<std::uint32_t> out;
    for (const std::uint32_t end : {127U, 255U, 511U, 1023U, 2047U, 4095U, 8191U, 16383U}) {
        if (end >= capacity - 1U) { break; }
        out.push_back(end);
    }
    out.push_back(capacity - 1U);
    return out;
}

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
    plan->graph_allowance_bytes = inputs.use_cuda_graph
                                      ? kGraphExecutableAllowanceBytes * inputs.max_concurrency *
                                            decode_graph_frontiers(inputs.capacity).size()
                                      : 0;
    plan->device_reservation_bytes =
        plan->persistent_bytes + plan->workspace_bytes + plan->graph_allowance_bytes;
    return plan;
}

// One captured decode round for B rows whose largest frontier is at most `max_frontier`. The
// attention Ops choose their split-KV schedule (grid and combine pass) from the envelope, so
// profiles differ in topology and each keeps its own executable.
struct DecodeGraphProfile {
    std::uint32_t max_frontier = 0;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
};

// The profiles of one batch size.
struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    // What every profile's round leaves for scoring, recorded at capture (layout.h RoundReadout).
    RoundReadout readout;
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

// The lane's sliding rings at the end of its latest prompt, held in the lane's pinned host buffer
// (a ring cannot rewind: decode overwrites the oldest row it holds). The global KV below it stays
// in the lane's pages. The capture runs on the checkpoint stream; the decode round at
// `frontier + 1` is the first to overwrite a row it copies.
struct TurnCheckpoint {
    bool valid             = false;
    std::uint32_t frontier = 0;
    // The device has not yet been ordered after the capture's ring copies.
    bool pending = false;
};

// One lane: its model continuation (KV pages, frontiers, ledger, turn checkpoint) and the request
// it serves. The lane's rings live in the Program's persistent region at the lane index.
struct LaneState {
    Lifecycle lifecycle = Lifecycle::Empty;
    std::optional<PagedKVAllocation> kv;
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    bool retained = false;
    TurnCheckpoint checkpoint;

    PendingKind pending        = PendingKind::None;
    std::uint32_t pending_base = 0;
    ops::SamplingConfig sampling;
    // Set when the request scores its tokens; every round that samples one of its tokens then
    // runs token_logprobs over the logits it was sampled from.
    std::optional<runtime::LogprobScoring> logprobs;
    GenerationTimings timings;
    std::uint32_t kv_page_ceiling = 0;

    std::optional<PreparedPrompt> prompt;
    std::uint32_t cursor        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t reuse_base    = 0;
    PrefixReusePath reuse       = PrefixReusePath::FullReset;
    // The request allows reuse: its prompt end is checkpointed and the lane retained at the end.
    bool reusable = false;
    std::vector<std::uint32_t> capture_frontiers;
    std::vector<CapturedContinuation> captured;
};

// The per-lane synchronization of continuation transfers.
struct LaneEvents {
    CudaEvent checkpoint_ring;
    CudaEvent export_fence;
};

// The rows and addressing of one forward span: W columns for each of B lanes.
struct SpanControl {
    std::int32_t width = 1;
    std::int32_t batch = 1;
    Tensor tokens;        // I32 [W*B]
    Tensor positions;     // I32 [W,B]
    Tensor selectors;     // I32 [B]: lane = ring lane = block-table row
    Tensor commit_counts; // I32 [B]: ring columns each row commits, the last ones of its span
    // Ring columns a row commits (the span's last min(W, 2048)), the commit Op's envelope.
    std::int32_t commit_columns = 1;
    // Global attention envelope: the largest final position plus one over the rows.
    std::uint32_t max_visible  = 1;
    std::int32_t readout_first = 0;
    std::int32_t readout       = 1;
    Tensor logical_positions; // I32 [R]
    const ops::SamplingConfig* sampling = nullptr;
    std::int32_t purpose                = ops::kSamplePurposeDecode;
};

// Qualification hook (tests and parity tools): receives every layer's output residual (BF16
// [hidden, W*B]) and each readout's final softcapped logits (FP32 [vocab_rows, R]) as
// stream-ordered device views, during eager spans only. Serving leaves it unset.
class SpanObserver {
public:
    virtual ~SpanObserver()                                      = default;
    virtual void layer_output(int layer, const Tensor& residual) = 0;
    virtual void readout(const Tensor& logits)                   = 0;
};

template <class Variant>
class ProgramImpl {
public:
    using Text     = typename Variant::TextConfig;
    using Model    = typename Variant::ModelView;
    using Layer    = typename Model::Layer;
    using Geometry = LaneStateGeometry<Text>;
    using Clock    = std::chrono::steady_clock;
    using BasePlan = RequestBasePlan<Variant>;
    using Plan     = RequestPlan<Variant>;

    static constexpr float kEps      = Text::rms_epsilon;
    static constexpr float kPostEps  = Text::post_norm_epsilon;
    static constexpr float kScale    = 0.08838834764831845F; // 1 / sqrt(head_dim)
    static constexpr std::int32_t kD = Text::hidden;

    static_assert(Text::head_dim == 128 && Text::kv_heads == 2 && Text::query_heads == 32,
                  "the family's attention Ops are registered for 32/2 heads of 128");

    ProgramImpl(const Model& model_in, const SequencePlanImpl<Variant>& plan,
                DeviceContext& device_in, std::string_view model_id_in,
                std::string_view weights_id_in, std::span<const std::uint8_t> fingerprint_in)
        : model(model_in), device(device_in), model_id(model_id_in), weights_id(weights_id_in),
          artifact_fingerprint(fingerprint_in.begin(), fingerprint_in.end()), inputs(plan.inputs),
          capacity(plan.inputs.capacity), kv_capacity(plan.kv_capacity),
          max_concurrency(plan.inputs.max_concurrency), prefill_chunk(plan.inputs.prefill_chunk),
          codec(plan.inputs.codec), layout(plan_persistent<Text>(plan.inputs, plan.page_groups)),
          persistent(layout.bytes + 256U), workspace(plan.workspace_bytes),
          graph_allowance_bytes(plan.graph_allowance_bytes), ingress_host(sizeof(DecodeIngress)),
          prefill_host(layout.prefill_io.region.bytes),
          egress_host(sizeof(std::int32_t) * kMaximumConcurrency),
          logprob_host(layout.logprob_records.bytes) {
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        rings.emplace(backing, layout.rings);
        pool.emplace(backing, layout.pool);
        token_counts   = layout.token_counts.bind(backing);
        prefill_io     = layout.prefill_io.bind(backing);
        ingress_device = layout.decode_ingress.bind(backing);
        logprob_records =
            static_cast<ops::LogprobRecord*>(layout.logprob_records.bind(backing).data);
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        ingress  = static_cast<DecodeIngress*>(ingress_host.data());
        *ingress = DecodeIngress{};
        ingress->commit_counts.fill(1);
        egress           = static_cast<std::int32_t*>(egress_host.data());
        continuation_key = image::compatibility_key(
            image::KeyInputs{.model_id             = model_id,
                             .weights_id           = weights_id,
                             .artifact_fingerprint = artifact_fingerprint,
                             .kv_storage           = static_cast<std::uint8_t>(codec.storage),
                             .page_tokens          = static_cast<std::uint32_t>(kPagedKVPageSize),
                             .ring_rows            = Geometry::ring_rows,
                             .window_rows          = Geometry::window_rows,
                             .sliding      = static_cast<std::uint32_t>(Text::sliding_layers),
                             .global       = static_cast<std::uint32_t>(Text::global_layers),
                             .kv_heads     = static_cast<std::uint32_t>(Text::kv_heads),
                             .head_dim     = static_cast<std::uint32_t>(Text::head_dim),
                             .token_domain = static_cast<std::uint32_t>(Text::vocab_rows)});
        checkpoint_host.reserve(max_concurrency);
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            checkpoint_host.emplace_back(lane_state_bytes(Geometry::window_rows));
        }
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
        if (prompt.has_media()) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        for (const TokenId id : prompt.token_ids) {
            if (id < 0 || id >= Text::vocab_rows) {
                throw std::invalid_argument("prompt contains a token outside the model vocabulary");
            }
        }
        if (options.adapter != -1) {
            throw std::invalid_argument("Muse Glimmer serves no LoRA adapters");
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
        base->logprobs                       = options.logprobs;
        base->reusable                       = options.allow_prefix_reuse && prompt.reusable;
        for (const PromptBoundary& boundary : prompt.boundaries) {
            if (boundary.publish && boundary.depth != 0 && boundary.depth < size) {
                base->publish_depths.push_back(boundary.depth);
            }
        }
        const std::uint32_t full_output = base->summary.effective_output_tokens == 0
                                              ? 0U
                                              : base->summary.effective_output_tokens - 1U;
        const auto reach                = [&](std::uint32_t output) {
            return pages_for_tokens(std::min(capacity, base->summary.prompt_tokens + output));
        };
        base->kv_page_entitlement = reach(std::min(full_output, kDecodeReservationWindow));
        base->kv_page_ceiling     = reach(full_output);
        base->summary.admission   = runtime::AdmissionResources{
              .active_lanes = 1, .main_kv_pages = base->kv_page_entitlement, .backend_kv_pages = 0};
        base->summary.service_work_quanta = service_work(base->summary, 0);
        return BasePlan(std::move(base));
    }

    // Continues the lane's retained state when the prompt extends it: at the execution frontier
    // when the prompt repeats the whole ledger, else at the turn checkpoint (the previous prompt's
    // end) when the client re-rendered the generated turn differently. The rings cannot rewind,
    // so there is no other resident depth.
    [[nodiscard]] Plan plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                                             const BasePlan& base_plan,
                                             std::span<const std::uint32_t> capture_depths) {
        require_lane(lane);
        if (running(lanes[lane])) {
            throw std::logic_error("cannot plan a request while the lane is active");
        }
        if (base_plan.impl_ == nullptr) { throw std::logic_error("request base plan is empty"); }
        const RequestBasePlanImpl<Variant>& base = *base_plan.impl_;
        auto plan                                = std::make_unique<RequestPlanImpl<Variant>>();
        plan->summary                            = base.summary;
        plan->sampling                           = base.sampling;
        plan->logprobs                           = base.logprobs;
        plan->kv_page_entitlement                = base.kv_page_entitlement;
        plan->kv_page_ceiling                    = base.kv_page_ceiling;
        plan->reusable                           = base.reusable;
        const LaneState& state                   = lanes[lane];
        const std::span<const TokenId> tokens(prompt.token_ids);
        if (base.reusable && state.retained && state.kv) {
            if (image::continues(tokens, state.ledger, state.execution_frontier)) {
                plan->reuse      = PrefixReusePath::AppendAtFrontier;
                plan->reuse_base = state.execution_frontier;
            } else if (state.checkpoint.valid &&
                       image::continues(tokens, state.ledger, state.checkpoint.frontier)) {
                plan->reuse      = PrefixReusePath::RestoreTurnCheckpoint;
                plan->reuse_base = state.checkpoint.frontier;
            }
        }
        std::uint32_t previous = 0;
        for (const std::uint32_t depth : capture_depths) {
            if (depth <= previous) {
                throw std::invalid_argument("capture depths must be strictly ascending");
            }
            previous = depth;
            if (std::find(base.publish_depths.begin(), base.publish_depths.end(), depth) ==
                base.publish_depths.end()) {
                throw std::invalid_argument(
                    "capture depth is not a publish boundary of the prompt");
            }
            if (depth > plan->reuse_base) { plan->capture_frontiers.push_back(depth); }
        }
        plan->summary.reusable_prompt_tokens  = plan->reuse_base;
        plan->summary.admission.main_kv_pages = plan->kv_page_entitlement;
        plan->summary.service_work_quanta =
            service_work(plan->summary, plan->reuse_base) + plan->capture_frontiers.size();
        return Plan(std::move(plan));
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const Plan& plan,
                                      bool = true) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        const std::uint32_t old = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        return pool->can_replace_entitlement(old, plan.impl_->kv_page_entitlement);
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane, const Plan& plan,
                                                              bool = true) const noexcept {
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
            if (plan.reuse == PrefixReusePath::FullReset) {
                state.kv.reset();
                state.checkpoint = {};
                state.kv.emplace(pool->reserve(plan.kv_page_entitlement));
                state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
            } else {
                const bool append = plan.reuse == PrefixReusePath::AppendAtFrontier;
                if (!state.retained || !state.kv ||
                    (append ? state.execution_frontier != plan.reuse_base
                            : !state.checkpoint.valid ||
                                  state.checkpoint.frontier != plan.reuse_base)) {
                    throw std::logic_error("request plan no longer matches the retained lane");
                }
                order_after_checkpoint(lane);
                if (!append) {
                    buffer_to_lane(lane, plan.reuse_base, checkpoint_host[lane].data(),
                                   device.stream);
                }
                state.kv->trim_tokens(plan.reuse_base);
                state.kv->set_page_entitlement(
                    std::max(state.kv->mapped_page_count(), plan.kv_page_entitlement));
                state.checkpoint = {};
            }
            state.retained = false;
            state.kv->materialize_tokens(prompt_tokens, device.stream);
            install_sampling(lane, plan.sampling);
            state.logprobs = plan.logprobs;
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.timings            = {};
            state.kv_page_ceiling    = plan.kv_page_ceiling;
            state.pending            = PendingKind::None;
            state.prompt_tokens      = prompt_tokens;
            state.reuse_base         = plan.reuse_base;
            state.reuse              = plan.reuse;
            state.reusable           = plan.reusable;
            state.capture_frontiers  = plan.capture_frontiers;
            state.captured.clear();
            state.cursor = plan.reuse_base;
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
        std::uint32_t max_visible = 1;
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
            max_visible = std::max(max_visible, state.execution_frontier + 1U);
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
                ingress->logical_positions[row] = frontier + 1;
                ingress->sampling[row]          = state.sampling;
                state.kv->materialize_tokens(state.execution_frontier + 1U, device.stream);
                order_decode_after_checkpoint(state, lane);
            }
            CUDA_CHECK(cudaMemcpyAsync(ingress_device.data, ingress, sizeof(DecodeIngress),
                                       cudaMemcpyHostToDevice, device.stream));
            if (inputs.use_cuda_graph) {
                launch_graph(rows, max_visible - 1U);
            } else {
                run_span_and_sample(decode_span(rows, max_visible));
            }
            const std::span<const ops::LogprobRecord> logprobs =
                score_round(batch_lanes, inputs.use_cuda_graph
                                             ? graphs[static_cast<std::size_t>(rows - 1)].readout
                                             : readout);
            device.synchronize();
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                LaneState& state    = lanes[batch_lanes[row]];
                const TokenId token = egress[row];
                validate_token(token);
                state.pending_base = state.execution_frontier;
                state.lifecycle    = Lifecycle::Pending;
                state.pending      = PendingKind::Ordinary;
                state.timings.decode_seconds += seconds;
                state.ledger.push_back(token);
            }
            return runtime::BatchedGeneratedRound{
                .tokens   = std::span<const TokenId>(egress, batch_lanes.size()),
                .logprobs = logprobs};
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
            LaneState& state = lanes[lane];
            if (state.lifecycle != Lifecycle::Pending || state.pending != PendingKind::Ordinary) {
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

    [[nodiscard]] std::size_t retained_lane_resident_bytes(std::uint32_t lane) const noexcept {
        if (!has_retained_lane(lane) || !lanes[lane].kv) { return 0; }
        const LaneState& state = lanes[lane];
        return static_cast<std::size_t>(state.kv->mapped_page_count()) *
                   pool->page_payload_bytes() +
               lane_state_bytes(state.execution_frontier);
    }

    [[nodiscard]] std::size_t retained_lane_reused_bytes(std::uint32_t lane,
                                                         const Plan& plan) const noexcept {
        if (!has_retained_lane(lane) || plan.impl_ == nullptr ||
            plan.impl_->reuse == PrefixReusePath::FullReset) {
            return 0;
        }
        const std::uint32_t depth = plan.impl_->reuse_base;
        return static_cast<std::size_t>(pages_for_tokens(depth)) * pool->page_payload_bytes() +
               lane_state_bytes(depth);
    }

    void evict_retained_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency && lanes[lane].retained) { clear_lane(lane); }
    }

    [[nodiscard]] runtime::KvPageFootprint lane_kv_footprint(std::uint32_t lane) const noexcept {
        if (lane >= max_concurrency || !lanes[lane].kv) { return {}; }
        return runtime::KvPageFootprint{.text_pages = lanes[lane].kv->page_entitlement()};
    }

    [[nodiscard]] std::uint32_t retained_lane_depth(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) ? static_cast<std::uint32_t>(lanes[lane].ledger.size()) : 0U;
    }

    [[nodiscard]] std::uint32_t retained_lane_boundary_tokens(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) && lanes[lane].checkpoint.valid
                   ? lanes[lane].checkpoint.frontier
                   : 0U;
    }

    [[nodiscard]] std::string retained_lane_digest(std::uint32_t lane) const {
        return has_retained_lane(lane) ? image::ledger_digest(lanes[lane].ledger) : std::string();
    }

    [[nodiscard]] std::vector<SlotCheckpoint> retained_lane_checkpoints(std::uint32_t lane) const {
        if (retained_lane_boundary_tokens(lane) == 0) { return {}; }
        const LaneState& state = lanes[lane];
        return {SlotCheckpoint{
            .frontier       = state.checkpoint.frontier,
            .session_digest = image::ledger_digest(
                std::span<const TokenId>(state.ledger).first(state.checkpoint.frontier))}};
    }

    [[nodiscard]] cache::ContinuationImage export_continuation_lane(std::uint32_t lane) const {
        return export_lane_image(lane, continuation_transfer, device.stream);
    }

    void fence_lane_for_export(std::uint32_t lane) {
        require_lane(lane);
        CUDA_CHECK(cudaEventRecord(events[lane].export_fence.get(), device.stream));
    }

    // Runs on the publication worker against the lane's fenced, untouched state.
    [[nodiscard]] cache::ContinuationImage
    export_continuation_lane_background(std::uint32_t lane) const {
        require_lane(lane);
        CUDA_CHECK(cudaStreamWaitEvent(export_stream.get(), events[lane].export_fence.get(), 0));
        return export_lane_image(lane, export_transfer, export_stream.get());
    }

    [[nodiscard]] std::vector<PromptBoundaryAlias>
    boundary_aliases(const PreparedPrompt& prompt) const {
        return image::boundary_aliases(continuation_key, prompt);
    }

    [[nodiscard]] std::vector<CapturedContinuation>
    take_captured_continuations_lane(std::uint32_t lane) {
        if (lane >= max_concurrency) { return {}; }
        return std::exchange(lanes[lane].captured, {});
    }

    // A negative filter over the descriptor's prefix digests; never authorizes an import.
    [[nodiscard]] std::uint32_t
    preflight_continuation_metadata(const cache::SessionCandidateDescriptor& candidate,
                                    const PreparedPrompt& prompt) const {
        constexpr std::size_t kDigest = artifact::Sha256Digest{}.size();
        if (!prompt.reusable || candidate.status != cache::CacheLookupStatus::Hit ||
            candidate.image_format_version != image::kImageVersion ||
            candidate.compatibility_key != continuation_key || candidate.frontier_tokens == 0 ||
            candidate.frontier_tokens > capacity ||
            candidate.frontier_prefix_digest.size() != kDigest ||
            candidate.boundary_tokens > candidate.frontier_tokens ||
            (candidate.boundary_tokens == 0) != candidate.boundary_prefix_digest.empty() ||
            (candidate.boundary_tokens != 0 &&
             candidate.boundary_prefix_digest.size() != kDigest)) {
            return 0;
        }
        const std::span<const TokenId> tokens(prompt.token_ids);
        const auto frontier = static_cast<std::uint32_t>(candidate.frontier_tokens);
        const auto boundary = static_cast<std::uint32_t>(candidate.boundary_tokens);
        if (frontier < tokens.size() &&
            image::prefix_digest(tokens, frontier) == candidate.frontier_prefix_digest) {
            return frontier;
        }
        if (boundary != 0 && boundary < tokens.size() &&
            image::prefix_digest(tokens, boundary) == candidate.boundary_prefix_digest) {
            return boundary;
        }
        return 0;
    }

    // The depth an import of `candidate` would let the prompt continue from (zero: none). Checks
    // identity, metadata, digests and segment inventory; the payload is decoded only by
    // decode_continuation.
    [[nodiscard]] std::uint32_t preflight_continuation(const cache::ContinuationImage& candidate,
                                                       const PreparedPrompt& prompt,
                                                       std::uint32_t* divergence) const {
        if (divergence != nullptr) { *divergence = 0; }
        if (!prompt.reusable) { return 0; }
        const ImageFacts facts = validate_image(candidate);
        if (divergence != nullptr) {
            *divergence = image::common_prefix(prompt.token_ids, facts.ledger);
        }
        return reusable_depth(facts, prompt);
    }

    [[nodiscard]] std::shared_ptr<DecodedContinuation>
    decode_continuation(const cache::ContinuationImage& candidate) const {
        const image::FrontierMetadata metadata =
            image::decode_frontier(candidate.frontier_metadata);
        const std::optional<std::uint32_t> boundary =
            image::decode_boundary(candidate.boundary_metadata);
        const std::uint32_t frontier = metadata.execution_frontier;
        if (frontier > capacity || (boundary && *boundary > frontier)) {
            throw std::invalid_argument("continuation image frontier exceeds the context");
        }
        auto out       = std::make_shared<DecodedContinuation>();
        out->global_kv = image::decode_paged(candidate.segments, *pool, frontier);
        out->lane      = lane_segment(candidate, image::kLaneSegment, frontier);
        if (boundary) {
            out->checkpoint = lane_segment(candidate, image::kCheckpointSegment, *boundary);
        }
        return out;
    }

    [[nodiscard]] ContinuationRestoreFailure
    import_continuation_lane(std::uint32_t lane, const cache::ContinuationImage& candidate,
                             const DecodedContinuation& decoded, const PreparedPrompt& prompt,
                             std::int32_t adapter, runtime::KvPageFootprint entitlement) {
        using Failure = ContinuationRestoreFailure;
        if (lane >= max_concurrency || running(lanes[lane]) || lanes[lane].retained ||
            lanes[lane].kv) {
            return Failure::LaneUnavailable;
        }
        if (adapter != -1) { return Failure::MetadataMismatch; }
        ImageFacts facts;
        try {
            facts = validate_image(candidate);
        } catch (const std::exception&) { return Failure::MetadataMismatch; }
        if (reusable_depth(facts, prompt) == 0) { return Failure::VerifyDepthMismatch; }
        if (decoded.global_kv.valid_tokens != facts.frontier ||
            decoded.lane.size() != lane_state_bytes(facts.frontier) ||
            decoded.checkpoint.has_value() != facts.boundary.has_value() ||
            (facts.boundary && decoded.checkpoint->size() != lane_state_bytes(*facts.boundary))) {
            return Failure::MetadataMismatch;
        }
        const std::uint32_t pages =
            std::max(pages_for_tokens(facts.frontier), entitlement.text_pages);
        if (!kv_reservation_fits(pages, 0)) { return Failure::KvReservationExhausted; }
        try {
            install_image(lane, std::move(facts), decoded, pages);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            return Failure::DecodeFailed;
        }
        return Failure::None;
    }

    // A slot snapshot is the lane's continuation image in the cache's wire form, bound to the
    // caller's model binding.
    [[nodiscard]] runtime::RetainedSessionSnapshot save_retained_lane(std::uint32_t lane,
                                                                      std::string_view binding) {
        require_lane(lane);
        if (running(lanes[lane])) {
            throw std::logic_error("cannot snapshot a lane with an active request");
        }
        if (!lanes[lane].retained || !lanes[lane].kv) {
            throw std::invalid_argument("lane holds no retained session");
        }
        if (binding.size() > image::kMaximumBinding) {
            throw std::invalid_argument("session snapshot model binding is too long");
        }
        runtime::RetainedSessionSnapshot snapshot;
        snapshot.bytes = image::encode_snapshot(
            binding, export_lane_image(lane, continuation_transfer, device.stream));
        snapshot.tokens         = static_cast<std::uint32_t>(lanes[lane].ledger.size());
        snapshot.session_digest = image::ledger_digest(lanes[lane].ledger);
        return snapshot;
    }

    [[nodiscard]] std::uint32_t restore_retained_lane(std::uint32_t lane,
                                                      std::span<const std::uint8_t> snapshot,
                                                      std::string_view binding,
                                                      const std::function<void(std::uint32_t)>&) {
        require_lane(lane);
        if (running(lanes[lane])) {
            throw std::logic_error("cannot restore into a lane with an active request");
        }
        if (lanes[lane].retained || lanes[lane].kv) {
            throw std::logic_error("cannot restore into a lane holding a retained session");
        }
        const cache::ContinuationImage restored = image::decode_snapshot(snapshot, binding);
        ImageFacts facts                        = validate_image(restored);
        const std::shared_ptr<DecodedContinuation> decoded = decode_continuation(restored);
        const std::uint32_t pages                          = pages_for_tokens(facts.frontier);
        if (!kv_reservation_fits(pages, 0)) {
            throw std::invalid_argument(
                "session snapshot does not fit the free KV capacity; evict other sessions first");
        }
        const auto tokens = static_cast<std::uint32_t>(facts.ledger.size());
        try {
            install_image(lane, std::move(facts), *decoded, pages);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
        return tokens;
    }

    // -------------------------------------------------------------------------- telemetry

    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept {
        return lane < max_concurrency ? lanes[lane].timings : GenerationTimings{};
    }

    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t) const {
        return runtime::initial_speculative_stats(SpeculativeBackend::None, 0);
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
    // Continuation identity.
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
    Tensor token_counts;
    Tensor prefill_io;
    DeviceSpan ingress_device;

    PinnedHostBuffer ingress_host;
    PinnedHostBuffer prefill_host;
    PinnedHostBuffer egress_host;
    DecodeIngress* ingress = nullptr;
    std::int32_t* egress   = nullptr;
    // A round's scores: device records at their round columns and their host copy.
    ops::LogprobRecord* logprob_records = nullptr;
    PinnedHostBuffer logprob_host;
    // What the latest eager round left for scoring (a graph family keeps its own).
    RoundReadout readout;

    std::array<LaneState, kMaximumConcurrency> lanes{};

    // Decode graphs by batch size (index B-1), captured at construction.
    std::array<DecodeGraphFamily, kMaximumConcurrency> graphs{};
    std::size_t graph_observed_bytes = 0;

    SpanObserver* observer = nullptr;

    // Continuation identity and transfers.
    cache::Bytes continuation_key;
    // Turn-checkpoint lane states, one pinned buffer per lane, declared before the streams that
    // write them so the streams drain first on destruction.
    std::vector<PinnedHostBuffer> checkpoint_host;
    mutable PinnedTransferBuffer continuation_transfer{kContinuationTransferBytes};
    mutable PinnedTransferBuffer export_transfer{kContinuationTransferBytes};
    CudaStream checkpoint_stream;
    CudaStream export_stream;
    CudaEvent checkpoint_fork;
    std::array<LaneEvents, kMaximumConcurrency> events;

    // Runs `span` eagerly and samples its readout into `egress` (host, after the caller's
    // synchronization). Public for the qualification tools, which drive spans directly.
    void run_span_and_sample(const SpanControl& span) {
        auto scope = workspace.scope();
        SpanBuffers buffers =
            allocate_span<Variant>(workspace, span.width, span.batch, span.readout);
        readout = RoundReadout{
            .logits = buffers.logits, .tokens = buffers.sampled, .reserved = workspace.used()};
        run_layers(span, buffers);
        compute_logits(span, buffers);
        ops::sample(buffers.logits, buffers.sampled, Text::vocab_rows, kCandidates, span.sampling,
                    span.logical_positions, span.purpose, workspace, device.stream);
        CUDA_CHECK(cudaMemcpyAsync(egress, buffers.sampled.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(span.readout),
                                   cudaMemcpyDeviceToHost, device.stream));
    }

private:
    static void require_lane_index(std::uint32_t lane, std::uint32_t lanes_count) {
        if (lane >= lanes_count) { throw std::out_of_range("request lane is out of range"); }
    }

    void require_lane(std::uint32_t lane) const { require_lane_index(lane, max_concurrency); }

    [[nodiscard]] static bool running(const LaneState& state) noexcept {
        return state.lifecycle == Lifecycle::Prefilling || state.lifecycle == Lifecycle::Active ||
               state.lifecycle == Lifecycle::Pending;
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
        // The Top64 sampler bounds every row to its 64 best candidates: top_k 0 (no truncation)
        // and any top_k above 64 sample from those 64.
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

    static void validate_token(TokenId token) {
        if (token < 0 || token >= Text::vocab_rows) {
            throw RoundFault("sampled token " + std::to_string(token) +
                             " is outside the vocabulary");
        }
    }

    // An in-flight checkpoint capture may still read the lane. Its bytes are never used, and every
    // later host access to the buffer first settles the lane's last capture.
    void clear_lane(std::uint32_t lane) noexcept {
        LaneState& state = lanes[lane];
        state.kv.reset();
        state.prompt.reset();
        state.ledger.clear();
        state.execution_frontier = 0;
        state.ledger_frontier    = 0;
        state.retained           = false;
        state.checkpoint         = {};
        state.reusable           = false;
        state.capture_frontiers.clear();
        state.captured.clear();
        state.logprobs.reset();
        state.pending   = PendingKind::None;
        state.lifecycle = Lifecycle::Empty;
    }

    // A finished request. A reusable one leaves the lane retained: its pages through the
    // execution frontier, its ledger (with the sampled, unexecuted last token) and its turn
    // checkpoint. Otherwise the lane releases everything.
    void complete_lane(std::uint32_t lane) noexcept {
        LaneState& state                = lanes[lane];
        const GenerationTimings timings = state.timings;
        if (state.reusable && state.kv && state.execution_frontier != 0) {
            try {
                state.kv->trim_tokens(state.execution_frontier);
                state.kv->cancel_unmapped_entitlement();
                state.prompt.reset();
                state.capture_frontiers.clear();
                state.logprobs.reset();
                state.pending   = PendingKind::None;
                state.retained  = true;
                state.lifecycle = Lifecycle::Complete;
                return;
            } catch (...) {}
        }
        clear_lane(lane);
        state.timings   = timings;
        state.lifecycle = Lifecycle::Complete;
    }

    // ------------------------------------------------------------ continuation state transfer

    [[nodiscard]] static std::uint32_t lane_rows(std::uint32_t frontier) noexcept {
        return std::min(frontier, Geometry::window_rows);
    }

    // The ring rows a query at `frontier` reads, of every sliding layer.
    [[nodiscard]] static std::size_t lane_state_bytes(std::uint32_t frontier) noexcept {
        return static_cast<std::size_t>(Text::sliding_layers) * 2U * Text::kv_heads *
               lane_rows(frontier) * Geometry::kv_row_bytes;
    }

    [[nodiscard]] std::vector<StatePiece> lane_pieces(std::uint32_t lane,
                                                      std::uint32_t frontier) const {
        constexpr std::size_t row   = Geometry::kv_row_bytes;
        constexpr auto heads        = static_cast<std::size_t>(Text::kv_heads);
        const std::uint32_t ring    = rings->capacity();
        const std::size_t pitch     = static_cast<std::size_t>(rings->padded_capacity()) * row;
        const std::uint32_t rows    = lane_rows(frontier);
        const std::uint32_t first   = (frontier - rows) % ring;
        const std::uint32_t leading = std::min(rows, ring - first);
        std::vector<StatePiece> out;
        std::size_t offset = 0;
        for (std::uint32_t layer = 0; layer < static_cast<std::uint32_t>(Text::sliding_layers);
             ++layer) {
            const CyclicKVCacheLayerView view = rings->layer_view(layer);
            for (const Tensor& plane : {view.k, view.v}) {
                auto* base = static_cast<std::uint8_t*>(plane.data) + lane * heads * pitch;
                out.push_back(
                    {base + first * row, pitch, offset, rows * row, leading * row, heads});
                if (leading < rows) {
                    out.push_back({base, pitch, offset + leading * row, rows * row,
                                   (rows - leading) * row, heads});
                }
                offset += heads * rows * row;
            }
        }
        if (offset != lane_state_bytes(frontier)) {
            throw std::logic_error("lane state layout does not match its byte count");
        }
        return out;
    }

    void lane_to_bytes(std::uint32_t lane, std::uint32_t frontier, cache::Bytes& out,
                       PinnedTransferBuffer& transfer, cudaStream_t stream) const {
        out.resize(lane_state_bytes(frontier));
        pieces_to_bytes(lane_pieces(lane, frontier), out, transfer, stream);
    }

    void bytes_to_lane(std::uint32_t lane, std::uint32_t frontier, const cache::Bytes& in,
                       PinnedTransferBuffer& transfer, cudaStream_t stream) {
        if (in.size() != lane_state_bytes(frontier)) {
            throw std::invalid_argument("continuation lane state has an incompatible extent");
        }
        bytes_to_pieces(lane_pieces(lane, frontier), in, transfer, stream);
    }

    void lane_to_buffer(std::uint32_t lane, std::uint32_t frontier, void* buffer,
                        cudaStream_t stream) const {
        pieces_to_buffer(lane_pieces(lane, frontier), buffer, stream);
    }

    void buffer_to_lane(std::uint32_t lane, std::uint32_t frontier, const void* buffer,
                        cudaStream_t stream) {
        buffer_to_pieces(lane_pieces(lane, frontier), buffer, stream);
    }

    // ------------------------------------------------------------------- turn checkpoints

    // Captures the rings at `frontier` (the prompt end) into the lane's pinned buffer on the
    // checkpoint stream, overlapping the first decode round.
    void capture_checkpoint(std::uint32_t lane, std::uint32_t frontier) {
        cudaStream_t stream = checkpoint_stream.get();
        CUDA_CHECK(cudaEventRecord(checkpoint_fork.get(), device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, checkpoint_fork.get(), 0));
        lane_to_buffer(lane, frontier, checkpoint_host[lane].data(), stream);
        CUDA_CHECK(cudaEventRecord(events[lane].checkpoint_ring.get(), stream));
        lanes[lane].checkpoint =
            TurnCheckpoint{.valid = true, .frontier = frontier, .pending = true};
    }

    // Orders the device stream after a pending capture before the lane's state is rewritten.
    void order_after_checkpoint(std::uint32_t lane) {
        TurnCheckpoint& checkpoint = lanes[lane].checkpoint;
        if (checkpoint.pending) {
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint_ring.get(), 0));
            checkpoint.pending = false;
        }
    }

    // The round at frontier E commits position E into the ring row of E - 2048, which the
    // checkpoint at F holds once E - 2048 >= F - 2047, that is from E = F + 1 on.
    void order_decode_after_checkpoint(LaneState& state, std::uint32_t lane) {
        if (state.checkpoint.pending && state.execution_frontier > state.checkpoint.frontier) {
            order_after_checkpoint(lane);
        }
    }

    // The lane's checkpoint bytes once its capture has landed, for a host reader or writer.
    [[nodiscard]] std::uint8_t* settled_checkpoint_host(std::uint32_t lane) const {
        CUDA_CHECK(cudaEventSynchronize(events[lane].checkpoint_ring.get()));
        return static_cast<std::uint8_t*>(checkpoint_host[lane].data());
    }

    // ------------------------------------------------------------------- continuation images

    // The state of the lane at `frontier` as an image whose ledger is `ledger` (the executed
    // tokens, plus the sampled token of a completed turn), with the turn checkpoint at `boundary`.
    [[nodiscard]] cache::ContinuationImage build_image(std::uint32_t lane, std::uint32_t frontier,
                                                       std::span<const TokenId> ledger,
                                                       std::optional<std::uint32_t> boundary,
                                                       PinnedTransferBuffer& transfer,
                                                       cudaStream_t stream) const {
        const LaneState& state = lanes[lane];
        cache::ContinuationImage out;
        out.format_version         = image::kImageVersion;
        out.compatibility_key      = continuation_key;
        out.frontier_tokens        = frontier;
        out.boundary_tokens        = boundary.value_or(0);
        out.prefix_identity        = image::encode_prefix(ledger);
        out.frontier_prefix_digest = image::prefix_digest(ledger, frontier);
        if (boundary) { out.boundary_prefix_digest = image::prefix_digest(ledger, *boundary); }
        out.frontier_metadata = image::encode_frontier(
            image::FrontierMetadata{.execution_frontier = frontier,
                                    .ledger_frontier = static_cast<std::uint32_t>(ledger.size())});
        out.boundary_metadata = image::encode_boundary(boundary);
        image::emit_paged(out.segments,
                          export_paged_kv_logical(*state.kv, frontier, transfer, stream));
        cache::Bytes current;
        lane_to_bytes(lane, frontier, current, transfer, stream);
        out.segments.emplace(image::kLaneSegment, std::move(current));
        if (boundary) {
            const std::uint8_t* host = settled_checkpoint_host(lane);
            out.segments.emplace(image::kCheckpointSegment,
                                 cache::Bytes(host, host + lane_state_bytes(*boundary)));
        }
        return out;
    }

    [[nodiscard]] cache::ContinuationImage export_lane_image(std::uint32_t lane,
                                                             PinnedTransferBuffer& transfer,
                                                             cudaStream_t stream) const {
        require_lane(lane);
        const LaneState& state       = lanes[lane];
        const std::uint32_t frontier = state.execution_frontier;
        if (!state.retained || !state.kv || frontier == 0 ||
            (state.ledger.size() != frontier && state.ledger.size() != frontier + 1U) ||
            (state.checkpoint.valid && state.checkpoint.frontier > frontier)) {
            throw std::logic_error("lane is not a complete exportable continuation");
        }
        return build_image(lane, frontier, state.ledger,
                           state.checkpoint.valid ? std::optional(state.checkpoint.frontier)
                                                  : std::nullopt,
                           transfer, stream);
    }

    struct ImageFacts {
        std::uint32_t frontier = 0;
        std::optional<std::uint32_t> boundary;
        std::vector<TokenId> ledger;
    };

    // Identity, metadata, prefix digests and segment inventory of an image; throws on mismatch.
    [[nodiscard]] ImageFacts validate_image(const cache::ContinuationImage& candidate) const {
        if (candidate.format_version != image::kImageVersion ||
            candidate.compatibility_key != continuation_key) {
            throw std::invalid_argument("continuation image is incompatible with this Engine");
        }
        const image::FrontierMetadata metadata =
            image::decode_frontier(candidate.frontier_metadata);
        ImageFacts facts;
        facts.frontier = metadata.execution_frontier;
        facts.boundary = image::decode_boundary(candidate.boundary_metadata);
        if (facts.frontier > capacity || candidate.frontier_tokens != facts.frontier ||
            candidate.boundary_tokens != facts.boundary.value_or(0) ||
            (facts.boundary && *facts.boundary > facts.frontier)) {
            throw std::invalid_argument("continuation image frontiers are inconsistent");
        }
        facts.ledger = image::decode_prefix(candidate.prefix_identity,
                                            static_cast<std::size_t>(capacity) + 1U);
        if (facts.ledger.size() != metadata.ledger_frontier ||
            std::any_of(facts.ledger.begin(), facts.ledger.end(),
                        [](TokenId token) { return token < 0 || token >= Text::vocab_rows; })) {
            throw std::invalid_argument("continuation image ledger is invalid");
        }
        if (image::prefix_digest(facts.ledger, facts.frontier) !=
                candidate.frontier_prefix_digest ||
            (facts.boundary ? image::prefix_digest(facts.ledger, *facts.boundary) !=
                                  candidate.boundary_prefix_digest
                            : !candidate.boundary_prefix_digest.empty())) {
            throw std::invalid_argument("continuation image prefix digests do not match");
        }
        if (!image::has_inventory(
                candidate,
                image::segment_inventory(pool->plane_count(), facts.boundary.has_value()))) {
            throw std::invalid_argument("continuation image segment inventory differs");
        }
        return facts;
    }

    [[nodiscard]] static std::uint32_t reusable_depth(const ImageFacts& facts,
                                                      const PreparedPrompt& prompt) noexcept {
        if (image::continues(prompt.token_ids, facts.ledger, facts.frontier)) {
            return facts.frontier;
        }
        if (facts.boundary && image::continues(prompt.token_ids, facts.ledger, *facts.boundary)) {
            return *facts.boundary;
        }
        return 0;
    }

    [[nodiscard]] cache::Bytes lane_segment(const cache::ContinuationImage& candidate,
                                            std::string_view name, std::uint32_t frontier) const {
        const auto found = candidate.segments.find(std::string(name));
        if (found == candidate.segments.end() ||
            found->second.size() != lane_state_bytes(frontier)) {
            throw std::invalid_argument("continuation lane state is missing or missized");
        }
        return found->second;
    }

    // Installs a validated, decoded image into a free lane as its retained continuation: the
    // global KV, the rings at the frontier and the turn checkpoint.
    void install_image(std::uint32_t lane, ImageFacts&& facts, const DecodedContinuation& decoded,
                       std::uint32_t pages) {
        LaneState& state         = lanes[lane];
        std::uint8_t* checkpoint = settled_checkpoint_host(lane);
        state.checkpoint         = {};
        state.kv.emplace(pool->reserve(pages));
        import_paged_kv_logical(*state.kv, decoded.global_kv, continuation_transfer, device.stream);
        state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
        bytes_to_lane(lane, facts.frontier, decoded.lane, continuation_transfer, device.stream);
        device.synchronize();
        if (facts.boundary) {
            std::memcpy(checkpoint, decoded.checkpoint->data(), decoded.checkpoint->size());
            state.checkpoint = TurnCheckpoint{.valid = true, .frontier = *facts.boundary};
        }
        state.ledger             = std::move(facts.ledger);
        state.execution_frontier = facts.frontier;
        state.ledger_frontier    = static_cast<std::uint32_t>(state.ledger.size());
        state.prompt.reset();
        state.pending   = PendingKind::None;
        state.timings   = {};
        state.reusable  = false;
        state.retained  = true;
        state.lifecycle = Lifecycle::Complete;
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
        std::uint32_t end         = std::min(state.prompt_tokens, begin + prefill_chunk);
        // A chunk ends on every capture frontier so the lane's state there can be exported.
        const auto capture =
            std::find_if(state.capture_frontiers.begin(), state.capture_frontiers.end(),
                         [&](std::uint32_t depth) { return depth > begin; });
        if (capture != state.capture_frontiers.end()) { end = std::min(end, *capture); }
        const auto width = static_cast<std::int32_t>(end - begin);
        const bool last  = end == state.prompt_tokens;
        // The chunk commits its last min(W, 2048) columns to each ring.
        const std::int32_t commit = std::min(width, static_cast<std::int32_t>(Geometry::ring_rows));

        auto* host = static_cast<std::int32_t*>(prefill_host.data());
        const std::span<const TokenId> ids(state.prompt->token_ids);
        for (std::int32_t column = 0; column < width; ++column) {
            host[column]                 = ids[begin + static_cast<std::uint32_t>(column)];
            host[prefill_chunk + column] = static_cast<std::int32_t>(begin) + column;
        }
        host[2 * prefill_chunk]     = static_cast<std::int32_t>(lane);
        host[2 * prefill_chunk + 1] = commit;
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
        span.tokens            = Tensor(io, DType::I32, {width});
        span.positions         = Tensor(io + base, DType::I32, {width, 1});
        span.selectors         = Tensor(io + 2 * base, DType::I32, {1});
        span.commit_counts     = Tensor(io + 2 * base + 1, DType::I32, {1});
        span.commit_columns    = commit;
        span.max_visible       = end;
        span.readout_first     = width - 1;
        span.readout           = 1;
        span.logical_positions = logical_positions_tensor(1);
        span.sampling          = sampling_device();
        span.purpose           = ops::kSamplePurposePrefill;
        std::span<const ops::LogprobRecord> logprobs;
        if (last) {
            run_span_and_sample(span);
            logprobs = score_round(std::span<const std::uint32_t>(&lane, 1), readout);
        } else {
            run_span(span);
        }
        device.synchronize();
        state.cursor = end;
        if (capture != state.capture_frontiers.end() && *capture == end) {
            state.captured.push_back(
                CapturedContinuation{.depth = end,
                                     .image = build_image(lane, end, ids.first(end), std::nullopt,
                                                          continuation_transfer, device.stream)});
        }
        if (last && state.reusable) { capture_checkpoint(lane, end); }
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        runtime::PrefillStepResult result;
        result.summary                 = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                                               .reused_prompt_tokens = state.reuse_base,
                                                               .prefix_reuse_path    = state.reuse};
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
        result.round    = runtime::GeneratedRound{.tokens   = std::span<const TokenId>(egress, 1),
                                                  .logprobs = logprobs};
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

    // An I32 view of `shape` at `offset` in the device ingress.
    [[nodiscard]] Tensor ingress_i32(std::size_t offset,
                                     std::initializer_list<std::int32_t> shape) const {
        auto* base = static_cast<std::uint8_t*>(ingress_device.data) + offset;
        return Tensor(base, DType::I32, shape);
    }

    [[nodiscard]] SpanControl decode_span(std::int32_t rows, std::uint32_t max_visible) const {
        SpanControl span;
        span.width             = 1;
        span.batch             = rows;
        span.tokens            = ingress_i32(offsetof(DecodeIngress, tokens), {rows});
        span.positions         = ingress_i32(offsetof(DecodeIngress, positions), {1, rows});
        span.selectors         = ingress_i32(offsetof(DecodeIngress, selectors), {rows});
        span.commit_counts     = ingress_i32(offsetof(DecodeIngress, commit_counts), {rows});
        span.commit_columns    = 1;
        span.max_visible       = max_visible;
        span.readout_first     = 0;
        span.readout           = rows;
        span.logical_positions = logical_positions_tensor(rows);
        span.sampling          = sampling_device();
        span.purpose           = ops::kSamplePurposeDecode;
        return span;
    }

    // Captures every decode profile of every batch size and instantiates one executable per batch
    // size, one executable for each global attention envelope. The workspace is empty
    // here and at every decode round, so the captured scratch addresses are the replayed ones.
    void prepare_decode_graphs() {
        std::size_t free_before = 0;
        std::size_t total       = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
        const std::vector<std::uint32_t> frontiers = decode_graph_frontiers(capacity);
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            DecodeGraphFamily& family = graphs[batch - 1];
            family.profiles.resize(frontiers.size());
            for (std::size_t index = 0; index < frontiers.size(); ++index) {
                DecodeGraphProfile& profile = family.profiles[index];
                profile.max_frontier        = frontiers[index];
                const auto rows             = static_cast<std::int32_t>(batch);
                const std::uint32_t visible = frontiers[index] + 1U;
                profile.definition.capture(
                    device.stream, [&] { run_span_and_sample(decode_span(rows, visible)); });
                if (index != 0 && (readout.logits.data != family.readout.logits.data ||
                                   readout.reserved != family.readout.reserved)) {
                    throw std::logic_error("decode graph profiles disagree on their readout");
                }
                family.readout = readout;
                profile.executable.instantiate(profile.definition);
                profile.executable.upload(device.stream);
            }
        }
        device.synchronize();
        std::size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        graph_observed_bytes = free_before > free_after ? free_before - free_after : 0;
    }

    void launch_graph(std::int32_t rows, std::uint32_t max_frontier) {
        DecodeGraphFamily& family = graphs[static_cast<std::size_t>(rows - 1)];
        const auto it             = std::find_if(family.profiles.begin(), family.profiles.end(),
                                                 [&](const DecodeGraphProfile& profile) {
                                         return max_frontier <= profile.max_frontier;
                                     });
        if (it == family.profiles.end()) {
            throw std::logic_error("decode frontier exceeds CUDA Graph coverage");
        }
        it->executable.launch(device.stream);
    }

    // Once a round body is enqueued: token_logprobs over the logits `view` left in the workspace
    // for the rows of `batch_lanes` that score their tokens, then one copy of the round's records
    // to the pinned host buffer. Enqueues nothing and returns an empty span when no row asked;
    // the caller synchronizes before reading the records.
    [[nodiscard]] std::span<const ops::LogprobRecord>
    score_round(std::span<const std::uint32_t> batch_lanes, const RoundReadout& view) {
        ops::TokenLogprobRows rows{.cols_per_row = 1, .candidates = kCandidates};
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const auto& lane = lanes[batch_lanes[row]];
            if (!lane.logprobs) { continue; }
            runtime::enable_logprob_row(rows, static_cast<std::int32_t>(row), *lane.logprobs,
                                        lane.sampling);
        }
        if (rows.enabled == 0) { return {}; }
        const std::size_t columns = batch_lanes.size();
        if (columns > max_concurrency || static_cast<std::size_t>(view.logits.ne[1]) != columns ||
            static_cast<std::size_t>(view.tokens.ne[0]) != columns || workspace.used() != 0) {
            throw std::logic_error("round log probability readout does not match the round");
        }
        // The round's logits and tokens lie below `reserved`; the Op's scratch goes above them.
        auto scope = workspace.scope();
        (void)workspace.alloc_bytes(view.reserved);
        ops::token_logprobs(view.logits, view.tokens, nullptr, Text::vocab_rows, rows,
                            logprob_records, workspace, device.stream);
        CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logprob_records,
                                   columns * sizeof(ops::LogprobRecord), cudaMemcpyDeviceToHost,
                                   device.stream));
        return {static_cast<const ops::LogprobRecord*>(logprob_host.data()), columns};
    }

    void run_span(const SpanControl& span) {
        auto scope = workspace.scope();
        SpanBuffers buffers =
            allocate_span<Variant>(workspace, span.width, span.batch, span.readout);
        run_layers(span, buffers);
    }

    // ------------------------------------------------------------------ the layer schedule

    [[nodiscard]] PagedKVBatchLayerView global_view(int global) const {
        const std::size_t stride = planes_per_global_layer(codec);
        const std::size_t base   = static_cast<std::size_t>(global) * stride;
        const bool fq4           = codec.fractional_q4;
        return PagedKVBatchLayerView{
            .k_pages       = pool->plane(base),
            .v_pages       = pool->plane(base + 1),
            .k_scale_pages = fq4 ? pool->plane(base + 2) : Tensor(),
            .v_scale_pages = fq4 ? pool->plane(base + 3) : Tensor(),
            .block_tables  = pool->block_tables(),
            .head_dim      = Text::head_dim,
            .num_kv_heads  = Text::kv_heads,
            .dtype         = codec.dtype,
            .quant_group   = codec.quant_group,
            .fractional_q4 = fq4,
        };
    }

    void run_layers(const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream = device.stream;
        ops::fractional_embedding(span.tokens, model.embedding, true, b.x, stream);
        for (int layer = 0; layer < Text::layers; ++layer) {
            if (Text::is_global(layer)) {
                run_layer<true>(model.global[static_cast<std::size_t>(Text::global_index(layer))],
                                Text::global_index(layer), span, b);
            } else {
                run_layer<false>(
                    model.sliding[static_cast<std::size_t>(Text::sliding_index(layer))],
                    Text::sliding_index(layer), span, b);
            }
            if (observer != nullptr) { observer->layer_output(layer, b.x); }
        }
    }

    template <bool kGlobal>
    void run_layer(const Layer& w, int slot, const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream    = device.stream;
        const std::int32_t t   = span.width * span.batch;
        const ops::TokenInt8 x = token_int8<Text>(b, kD, t);

        // Attention: centered input norm into the token codec, the four projections, the
        // weightless q/k norm with the query multiplier (and RoPE on sliding layers).
        ops::rmsnorm_token_int8(b.x, w.input_norm, kEps, true, x, nullptr, stream);
        Variant::project_attention(w.attention, x, b.q, b.k, b.v, b.gate, stream);
        Tensor q4 = b.q.view({Text::head_dim, Text::query_heads, span.width, span.batch});
        Tensor k4 = b.k.view({Text::head_dim, Text::kv_heads, span.width, span.batch});
        Tensor v4 = b.v.view({Text::head_dim, Text::kv_heads, span.width, span.batch});
        ops::qk_rmsnorm_rope(span.positions, kEps, Text::query_scale,
                             kGlobal ? 0.0F : Text::rope_theta, q4, k4, stream);
        Tensor out4 = b.attention.view({Text::head_dim, Text::query_heads, span.width, span.batch});
        if constexpr (kGlobal) {
            ops::gqa_attention(q4, k4, v4, span.positions, Tensor(), span.selectors, kScale,
                               global_view(slot), global_envelope(span.max_visible), workspace,
                               out4, stream);
        } else {
            const CyclicKVCacheLayerView ring = rings->layer_view(static_cast<std::uint32_t>(slot));
            ops::causal_swa(q4, k4, v4, span.positions, Tensor(), span.selectors, kScale, ring,
                            workspace, out4, stream);
            commit_ring(span, k4, v4, ring);
        }

        // Gated output projection and the post-attention residual.
        const ops::TokenInt8 gated = token_int8<Text>(b, Text::query_size, t);
        ops::sigmoid_gate_token_int8(b.attention, b.gate, gated, nullptr, stream);
        Variant::project_output(w.attention, gated, b.projected, stream);
        ops::centered_rmsnorm_add(b.projected, w.post_attention_norm, kPostEps, b.x, stream);

        // Dense SwiGLU feed-forward and the post-feed-forward residual.
        ops::rmsnorm_token_int8(b.x, w.pre_feedforward_norm, kEps, true, x, nullptr, stream);
        const ops::TokenInt8 product = token_int8<Text>(b, Text::intermediate, t);
        Variant::feed_forward(w.feed_forward, x, b.mlp, product, b.projected, stream);
        ops::centered_rmsnorm_add(b.projected, w.post_feedforward_norm, kPostEps, b.x, stream);
    }

    // Commits each row's last `commit_columns` K/V columns of a sliding layer to its ring, after
    // the layer's attention read the committed rows below them.
    void commit_ring(const SpanControl& span, const Tensor& k4, const Tensor& v4,
                     const CyclicKVCacheLayerView& ring) {
        const std::int32_t first = span.width - span.commit_columns;
        const std::int32_t cols  = span.commit_columns;
        const auto columns       = [&](const Tensor& t) {
            auto* data = static_cast<std::uint8_t*>(t.data) +
                         static_cast<std::size_t>(first) * Text::kv_size * sizeof(std::uint16_t);
            return Tensor(data, DType::BF16, {Text::head_dim, Text::kv_heads, cols, span.batch});
        };
        const Tensor positions =
            span.batch == 1 ? Tensor(static_cast<std::int32_t*>(span.positions.data) + first,
                                     DType::I32, {cols, 1})
                            : span.positions;
        const auto count = static_cast<std::uint32_t>(cols);
        ops::kv_cache_append_prefix(
            columns(k4), columns(v4), positions, span.commit_counts, span.selectors,
            ops::KVCacheAppendPrefixExecutionEnvelope{.min_count = count, .max_count = count}, ring,
            device.stream);
    }

    // The softcapped FP32 logits of the readout columns: plain final RMSNorm into the token codec,
    // the output head, then 20 * tanh(z * multiplier / 20).
    void compute_logits(const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream = device.stream;
        const Tensor hidden(static_cast<std::uint8_t*>(b.x.data) +
                                static_cast<std::size_t>(span.readout_first) * kD *
                                    sizeof(std::uint16_t),
                            DType::BF16, {kD, span.readout});
        const ops::TokenInt8 x = token_int8<Text>(b, kD, span.readout);
        ops::rmsnorm_token_int8(hidden, model.final_norm, kEps, false, x, nullptr, stream);
        const std::array<ops::AffineProjection, 1> head{
            ops::AffineProjection{.weight = model.output_head, .out = b.head}};
        ops::fractional_linear(x, head, stream);
        ops::scaled_tanh_softcap(b.head, Text::output_multiplier, Text::logit_softcap, b.logits,
                                 stream);
        if (observer != nullptr) { observer->readout(b.logits); }
    }
};

} // namespace ninfer::targets::muse_glimmer::detail
