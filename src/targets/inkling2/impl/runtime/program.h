#pragma once

// Inkling2 family Program: per-lane state, request lifecycle, chunked prefill, batched decode and
// the 48-visit schedule. Instantiated only by exact packages (their Variant supplies the
// configuration, the populated model view and the three leaf families).

#include <ninfer/targets/inkling2/leaf_calls.h>
#include <ninfer/targets/inkling2/runtime.h>
#include <ninfer/targets/inkling2/schedule.h>

#include "core/arena.h"
#include "runtime/contract/vision_lease.h"
#include "core/cuda_handles.h"
#include "core/cyclic_kv_cache.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/pinned_transfer.h"
#include "core/state_pieces.h"
#include "runtime/decision/plan.h"
#include "runtime/generation/row_commit.h"
#include "runtime/generation/speculative_stats.h"
#include "ninfer/ops/block_attention_residual.h"
#include "ninfer/ops/embedding_rmsnorm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/pointer_head.h"
#include "ninfer/ops/relative_attention.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/short_conv.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/softcap.h"
#include "ninfer/ops/speculative_round.h"
#include "targets/inkling2/impl/runtime/continuation_image.h"
#include "targets/inkling2/impl/runtime/dspark.h"
#include "targets/inkling2/impl/runtime/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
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
    // Ranked alternatives per scored token when the request asked for log probabilities.
    std::optional<std::uint32_t> logprobs;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    // The caller allows prefix reuse and the prompt carries its identity: the request may continue
    // a resident state, captures and retains its own, and publishes.
    bool reusable = false;
    // Pool index of the selected LoRA adapter; -1 for the base weights.
    std::int32_t adapter = -1;
    // Depths of the prompt's publish boundaries strictly inside the prompt.
    std::vector<std::uint32_t> publish_depths;
    // A System One decision's unit sequence; empty for a generation request.
    std::shared_ptr<const runtime::decision::DecisionPlan> decision;
};

template <class Variant>
struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::optional<std::uint32_t> logprobs;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    // Resident prefix the request continues (zero for a cold prefill).
    std::uint32_t reuse_base = 0;
    PrefixReusePath reuse    = PrefixReusePath::FullReset;
    bool reusable            = false;
    std::int32_t adapter     = -1;
    // Publish boundaries this lane prefills through, each exported as a prefix image.
    std::vector<std::uint32_t> capture_frontiers;
    std::shared_ptr<const runtime::decision::DecisionPlan> decision;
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
    // With a LoRA bank every decode graph has an adapted twin.
    plan->graph_allowance_bytes =
        inputs.use_cuda_graph ? kGraphAllowanceBytes * (inputs.lora_enabled() ? 2U : 1U) : 0;
    plan->device_reservation_bytes =
        plan->persistent_bytes + plan->workspace_bytes + plan->graph_allowance_bytes;
    if (inputs.features.dynamic_vision) {
        plan->device_reservation_bytes += PagedKVTailBacking::padding(
            plan->persistent_bytes, PagedKVTailBacking::allocation_granularity());
    }
    return plan;
}

// The device bytes a dynamic Vision lease of `pinned_vision_bytes` encoder weights takes.
template <class Variant>
[[nodiscard]] runtime::VisionLeaseLayout vision_lease_layout(const PlanInputs& inputs,
                                                             std::size_t pinned_vision_bytes) {
    using Text = typename Variant::TextConfig;
    return runtime::VisionLeaseLayout(
        pinned_vision_bytes, encoder_workspace(inputs),
        sizeof(std::uint16_t) * Text::hidden *
            static_cast<std::size_t>(std::min(inputs.capacity, inputs.features.vision_max_tokens)));
}

// Whether `page_groups` of KV leave room for that lease and an image prompt.
template <class Variant>
[[nodiscard]] bool dynamic_vision_fits(const PlanInputs& inputs, std::uint32_t page_groups,
                                       std::size_t pinned_vision_bytes) {
    using Text = typename Variant::TextConfig;
    return PagedKVTailBacking::fits(
        plan_persistent<Text>(inputs, page_groups).pool,
        vision_lease_layout<Variant>(inputs, pinned_vision_bytes).bytes);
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
    Speculative,
};

// The decode schedule's weight prefetches, one side stream each.
enum class PrefetchKind : std::uint8_t {
    AttentionInput,
    AttentionOutput,
};

// The lane state at the end of the lane's latest prompt, held in the lane's pinned host buffer
// (the rings cannot rewind past `verify_columns` positions and decode rewrites the conv state in
// place). The global KV below it stays in the lane's pages. A capture is two ordered copies on the
// checkpoint stream: the conv state, which the lane's first decode round rewrites, then the ring
// window, which the round at `frontier + verify_columns` starts to overwrite.
struct TurnCheckpoint {
    bool valid             = false;
    std::uint32_t frontier = 0;
    // The device has not yet been ordered after the capture's conv / ring copies.
    bool conv_pending = false;
    bool ring_pending = false;
};

// A System One decision in flight on a lane: its prompt, its unit sequence and the cursor through
// it (state chunks, then branch passes, then long-branch chunks).
struct DecisionRun {
    DecisionPrompt prompt;
    std::shared_ptr<const runtime::decision::DecisionPlan> plan;
    DecisionOutcome outcome;
    std::uint32_t state_cursor = 0;
    std::size_t next_pass      = 0;
    std::size_t next_long      = 0;
    // The long branch in flight: its next column and the option keys it has projected.
    std::uint32_t long_cursor = 0;
    std::uint32_t long_keys   = 0;
    // The first image row of each distinct question image in the lane's image rows: a state
    // image's own rows for an image that repeats one, else rows after the state's.
    std::vector<std::uint32_t> branch_rows;
    bool complete = false;
};

// Image rows that replace a span's placeholder embeddings: span columns
// [column, column + count) take image rows [row, row + count).
struct ImageRowRun {
    std::int32_t column = 0;
    std::int32_t row    = 0;
    std::int32_t count  = 0;
};

// One lane: its model continuation (KV pages, frontiers, ledger, turn checkpoint) and the request
// it serves. The lane's fixed state (rings and conv slots) lives in the Program's persistent
// region at the lane index.
struct LaneState {
    std::unique_ptr<runtime::VisionLease> vision_lease;
    Lifecycle lifecycle = Lifecycle::Empty;
    std::optional<PagedKVAllocation> kv;
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    std::vector<ImageIdentity> media;
    bool retained = false;
    TurnCheckpoint checkpoint;
    // The committed conv slot among the lane's slots. A DSpark round snapshots every verify column
    // into the lane's other slots and commits by selecting one.
    std::uint32_t conv_slot = 0;
    // Pool index of the LoRA adapter the lane's state was produced under (-1: base weights).
    std::int32_t adapter = -1;

    PendingKind pending        = PendingKind::None;
    std::uint32_t pending_base = 0;
    // A pending DSpark round: its licensed tokens and the slot of its first column's snapshot.
    std::uint32_t pending_produced = 0;
    std::uint32_t pending_snapshot = 0;
    SpeculativeStats speculative;
    ops::SamplingConfig sampling;
    // Ranked alternatives when the request scores its tokens; every round that licenses one of
    // its tokens then runs token_logprobs over the logits that licensed it.
    std::optional<std::uint32_t> logprobs;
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

    std::optional<DecisionRun> decision;
    // The retained state is a decision state: the global KV and the sliding-visit rings and conv
    // slot at the frontier of the state row `ledger`, with no sampled token, turn checkpoint or
    // draft context. `decision_digest` is its decision preprocessing profile.
    bool decision_state = false;
    artifact::Sha256Digest decision_digest{};
    // The prompt-cache partition (`prompt_cache_key`) of the request that left a decision state.
    std::string decision_partition;
};

// The per-lane synchronization of continuation transfers.
struct LaneEvents {
    CudaEvent checkpoint_conv;
    CudaEvent checkpoint_ring;
    CudaEvent export_fence;
};

// Which half of the expert route counters a span's visits add to: prompt reads of every kind, or
// decode and speculative-verify columns.
enum class RoutePhase : std::uint8_t { Prefill = 0, Decode = 1 };

// The rows and addressing of one forward span: W columns for each of B lanes.
struct SpanControl {
    Tensor image_rows; // one lane, [hidden, cell capacity]
    std::vector<ImageRowRun> image_runs;
    std::int32_t width = 1;
    std::int32_t batch = 1;
    // B = 1 prefill uses the sequence conv form on `conv_slot`; decode uses the snapshot form.
    bool sequence          = true;
    std::int32_t conv_slot = 0;
    Tensor tokens;     // I32 [W*B]
    Tensor positions;  // I32 [W,B]
    Tensor selectors;  // I32 [B]: lane = ring lane = block-table row
    Tensor conv_slots; // I32 [B]: each row's initial conv slot
    Tensor conv_bases; // I32 [B]: the slot of each row's first column snapshot
    // DSpark: the columns whose draft context each row commits (`ring_counts` of them from
    // `ring_first` on in the sliding draft layers) and, for W > 1, the column whose feature it
    // keeps.
    Tensor draft_counts;
    Tensor ring_counts;
    std::int32_t ring_first = 0;
    Tensor feature_columns;
    std::int32_t max_visible   = 1;
    std::int32_t readout_first = 0;
    std::int32_t readout       = 1;
    Tensor logical_positions; // I32 [R]
    const ops::SamplingConfig* sampling = nullptr;
    std::int32_t purpose                = ops::kSamplePurposeDecode;
    // I32 [T]: each column's adapter slot (-1: base). Absent when no column uses an adapter, and
    // the span then emits no LoRA launch.
    Tensor adapters;
    // A decision branch pass (B = 1): I32 [2,S] segments of the packed branches, each continuing
    // the lane's committed state at `segment_frontier` without writing it (the segmented forms of
    // the attention and conv Ops). Empty for every other span.
    Tensor segments;
    std::int32_t segment_frontier = 0;
    RoutePhase route_phase        = RoutePhase::Prefill;
};

// Qualification hook (tests and parity tools): receives every visit's output partial (BF16
// [hidden, W*B]) and each readout's final hidden (BF16 [hidden, R]) and softcapped logits (FP32
// [vocab_rows, R]) as stream-ordered device views, during eager spans only. Serving leaves it
// unset.
class SpanObserver {
public:
    virtual ~SpanObserver()                                          = default;
    virtual void visit_output(int visit, const Tensor& partial)      = 0;
    virtual void readout(const Tensor& hidden, const Tensor& logits) = 0;

    // A DSpark round's proposals: drafts I32 [B,K] and their BF16 logits [vocab_rows,B,K].
    virtual void draft(const Tensor& /*drafts*/, const Tensor& /*logits*/) {}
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
    using Drafter      = DSpark<Variant>;

    static constexpr float kEps = Text::rms_epsilon;
    // Egress: a round's licensed tokens [W,B], then its per-row counts [B].
    static constexpr std::size_t kEgressCounts = kMaximumConcurrency * kDSparkBlock;

    static_assert(Variant::DSparkConfig::block_size == static_cast<int>(kDSparkBlock) &&
                      Variant::DSparkConfig::markov_rank == kDSparkMarkovRank &&
                      Variant::DSparkConfig::kv_heads == Text::kv_heads &&
                      Variant::DSparkConfig::head_dim == Text::head_dim &&
                      kDSparkBlock <= Text::verify_columns,
                  "the DSpark state shares the family's KV geometry and verify slack");

    ProgramImpl(const Model& model_in, const SequencePlanImpl<Variant>& plan,
                DeviceContext& device_in, std::string_view model_id_in,
                std::string_view weights_id_in, std::span<const std::uint8_t> fingerprint_in)
        : model(model_in), device(device_in), model_id(model_id_in), weights_id(weights_id_in),
          artifact_fingerprint(fingerprint_in.begin(), fingerprint_in.end()), inputs(plan.inputs),
          capacity(plan.inputs.capacity), kv_capacity(plan.kv_capacity),
          max_concurrency(plan.inputs.max_concurrency), prefill_chunk(plan.inputs.prefill_chunk),
          codec(plan.inputs.codec), layout(plan_persistent<Text>(plan.inputs, plan.page_groups)),
          lease_layout(vision_lease_layout<Variant>(
              inputs, model.pinned_vision ? model.pinned_vision->size() : std::size_t{0})),
          tail(layout.bytes, layout.pool, lease_layout.bytes),
          persistent(tail.persistent_arena(layout.bytes)), workspace(plan.workspace_bytes),
          graph_allowance_bytes(plan.graph_allowance_bytes),
          draft_tokens(plan.inputs.features.dspark_draft_tokens),
          ingress_host(sizeof(DecodeIngress)), prefill_host(layout.prefill_io.region.bytes),
          egress_host(sizeof(std::int32_t) * (kEgressCounts + kMaximumConcurrency)),
          logprob_host(layout.logprob_records.bytes) {
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        rings.emplace(backing, layout.rings);
        pool.emplace(backing, layout.pool);
        for (std::size_t index = 0; index < layout.conv.size(); ++index) {
            conv[index] = layout.conv[index].bind(backing);
        }
        token_counts   = layout.token_counts.bind(backing);
        blend_sync     = layout.blend_sync.bind(backing);
        route_counts   = layout.route_counts.bind(backing);
        prefill_io     = layout.prefill_io.bind(backing);
        if (model.pinned_vision) {
            pool->configure_tail(tail.tail_pages());
            leased_weights = model.bind_vision(lease_layout.weights.bind(tail.alias()));
            encoder_work.emplace(lease_layout.scratch.bind(tail.alias()));
            image_rows = Tensor(
                lease_layout.output.bind(tail.alias()).data, DType::BF16,
                {Text::hidden,
                 static_cast<int>(std::min(capacity, inputs.features.vision_max_tokens)), 1});
        } else if (inputs.features.vision) {
            image_rows = layout.image_rows.bind(backing);
        }
        if (inputs.lora.has_decision_head) {
            decision_host.emplace(sizeof(float) *
                                  std::max<std::size_t>(prefill_chunk, kMaximumDecisionOptions));
            decision_keys = layout.decision_keys.bind(backing);
        }
        if (inputs.lora.embedding_head_dim != 0) {
            embedding_host.emplace(sizeof(float) * inputs.lora.embedding_head_dim *
                                   static_cast<std::size_t>(embedding_readouts(prefill_chunk)));
        }
        if (inputs.lora.has_decision_head || inputs.lora.embedding_head_dim != 0) {
            decision_saved = layout.decision_saved.bind(backing);
        }
        ingress_device  = layout.decode_ingress.bind(backing);
        logprob_records = static_cast<ops::LogprobRecord*>(layout.logprob_records.bind(backing).data);
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        if (inputs.features.dspark) { bind_dspark(backing); }
        ingress  = static_cast<DecodeIngress*>(ingress_host.data());
        *ingress = DecodeIngress{};
        egress   = static_cast<std::int32_t*>(egress_host.data());
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) { lanes[lane] = LaneState{}; }
        continuation_key = image::compatibility_key(
            image::KeyInputs{.model_id             = model_id,
                             .weights_id           = weights_id,
                             .artifact_fingerprint = artifact_fingerprint,
                             .kv_storage           = static_cast<std::uint8_t>(codec.storage),
                             .page_tokens          = static_cast<std::uint32_t>(kPagedKVPageSize),
                             .window       = static_cast<std::uint32_t>(Text::sliding_window),
                             .ring_rows    = Geometry::ring_rows,
                             .sliding      = static_cast<std::uint32_t>(kSlidingVisits<Text>),
                             .global       = static_cast<std::uint32_t>(kGlobalVisits<Text>),
                             .kv_heads     = static_cast<std::uint32_t>(Text::kv_heads),
                             .head_dim     = static_cast<std::uint32_t>(Text::head_dim),
                             .conv_bytes   = Geometry::conv_slot_bytes,
                             .token_domain = static_cast<std::uint32_t>(Text::token_domain),
                             .dspark       = inputs.features.dspark});
        decision_key =
            image::decision_state_compatibility_key(continuation_key, target_plane_count());
        checkpoint_host.reserve(max_concurrency);
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            checkpoint_host.emplace_back(lane_state_bytes(Text::sliding_window));
        }
        if (model.lora) { lora_residency = runtime::lora::SlotResidency(model.lora->slots); }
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
        if (!prompt.images.empty() &&
            (!inputs.features.vision || (!model.vision && !leased_weights))) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        for (const TokenId id : prompt.token_ids) {
            if (id < 0 || id >= Text::token_domain) {
                throw std::invalid_argument("prompt contains a token outside the model vocabulary");
            }
        }
        if (options.adapter != -1 &&
            (!model.lora || options.adapter < 0 ||
             static_cast<std::size_t>(options.adapter) >= model.lora->kinds.size() ||
             model.lora->kinds[static_cast<std::size_t>(options.adapter)] !=
                 LoraAdapterKind::Generative)) {
            throw std::invalid_argument("selected LoRA adapter is not a generative pool adapter");
        }
        auto base                             = std::make_unique<RequestBasePlanImpl<Variant>>();
        base->adapter                         = options.adapter;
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
        const std::uint32_t full_output      = base->summary.effective_output_tokens == 0
                                                   ? 0U
                                                   : base->summary.effective_output_tokens - 1U;
        // A DSpark round writes up to `draft_tokens` positions past the committed frontier.
        const auto reach = [&](std::uint32_t output) {
            return pages_for_tokens(
                std::min(capacity, base->summary.prompt_tokens + output + draft_tokens));
        };
        base->kv_page_entitlement = reach(std::min(full_output, kDecodeReservationWindow));
        base->kv_page_ceiling     = reach(full_output);
        base->summary.admission   = runtime::AdmissionResources{
              .active_lanes = 1, .main_kv_pages = base->kv_page_entitlement, .backend_kv_pages = 0};
        base->summary.service_work_quanta =
            service_work(base->summary, 0) + (base->reusable && !prompt.media.empty());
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
        plan->adapter                            = base.adapter;
        const LaneState& state                   = lanes[lane];
        const std::span<const TokenId> tokens(prompt.token_ids);
        // A state produced under another adapter encodes other weights and continues nothing; a
        // decision state lacks the sampled token and the draft context a turn continues.
        if (base.reusable && state.retained && state.kv && !state.decision_state &&
            state.adapter == base.adapter) {
            if (image::continues(tokens, state.ledger, state.execution_frontier, prompt.media,
                                 state.media)) {
                plan->reuse      = PrefixReusePath::AppendAtFrontier;
                plan->reuse_base = state.execution_frontier;
            } else if (state.checkpoint.valid &&
                       image::continues(tokens, state.ledger, state.checkpoint.frontier,
                                        prompt.media, state.media)) {
                plan->reuse      = PrefixReusePath::RestoreTurnCheckpoint;
                plan->reuse_base = state.checkpoint.frontier;
            }
        }
        if (state.kv && state.kv->tail_page_count() && media_after(prompt, plan->reuse_base)) {
            plan->reuse      = PrefixReusePath::FullReset;
            plan->reuse_base = 0;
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
        plan->summary.reusable_prompt_tokens = plan->reuse_base;
        const bool needs_encoder             = media_after(prompt, plan->reuse_base);
        plan->summary.kv_tail_pages          = needs_encoder ? tail.tail_pages() : 0;
        plan->summary.admission.main_kv_pages =
            plan->kv_page_entitlement + plan->summary.kv_tail_pages;
        plan->summary.service_work_quanta    = service_work(plan->summary, plan->reuse_base) +
                                            plan->capture_frontiers.size() +
                                            (base.reusable && !prompt.media.empty() &&
                                             plan->reuse_base < prompt.token_ids.size() - 1);
        return Plan(std::move(plan));
    }

    bool lease_fits(std::uint32_t lane, const Plan& plan, bool evict) const noexcept {
        const auto& main = *pool;
        if (!plan.impl_->summary.kv_tail_pages) { return true; }
        if (main.tail_busy()) { return false; }
        std::uint32_t credit = 0, tail_credit = 0;
        for (std::uint32_t n = 0; n < max_concurrency; ++n) {
            if (!lanes[n].kv || (n != lane && !(evict && lanes[n].retained))) { continue; }
            const auto& allocation = *lanes[n].kv;
            credit += allocation.page_entitlement();
            if (n != lane || plan.impl_->reuse == PrefixReusePath::FullReset) {
                tail_credit += allocation.tail_page_count();
            }
        }
        return main.mapped_tail_pages() == tail_credit &&
               plan.impl_->summary.admission.main_kv_pages <=
                   main.page_group_count() - (main.entitled_pages() - credit);
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const Plan& plan,
                                      bool include_encoder = true) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        if (include_encoder && !lease_fits(lane, plan, false)) { return false; }
        const std::uint32_t old = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        return pool->can_replace_entitlement(old, plan.impl_->kv_page_entitlement);
    }

    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane, const Plan& plan,
                                           bool include_encoder = true) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        if (include_encoder && !lease_fits(lane, plan, true)) { return false; }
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
                state.conv_slot = 0;
                reset_conv(lane);
            } else {
                const bool append = plan.reuse == PrefixReusePath::AppendAtFrontier;
                if (!state.retained || !state.kv || state.adapter != plan.adapter ||
                    (append ? state.execution_frontier != plan.reuse_base
                            : !state.checkpoint.valid ||
                                  state.checkpoint.frontier != plan.reuse_base)) {
                    throw std::logic_error("request plan no longer matches the retained lane");
                }
                order_after_checkpoint(lane);
                if (!append) {
                    buffer_to_lane(lane, plan.reuse_base, chat_ring_layers(),
                                   checkpoint_host[lane].data(), device.stream);
                }
                state.kv->trim_tokens(plan.reuse_base);
                state.kv->set_page_entitlement(
                    std::max(state.kv->mapped_page_count(), plan.kv_page_entitlement));
                state.checkpoint = {};
            }
            state.retained       = false;
            state.decision_state = false;
            state.adapter        = plan.adapter;
            if (plan.summary.kv_tail_pages) { acquire_vision(state); }
            state.kv->materialize_tokens(prompt_tokens, device.stream);
            install_sampling(lane, plan.sampling);
            state.logprobs = plan.logprobs;
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.media              = prompt.media;
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.timings            = {};
            state.speculative        = initial_speculative_stats();
            state.kv_page_ceiling    = plan.kv_page_ceiling;
            state.pending            = PendingKind::None;
            state.prompt_tokens      = prompt_tokens;
            state.reuse_base         = plan.reuse_base;
            state.reuse              = plan.reuse;
            state.reusable           = plan.reusable;
            state.capture_frontiers  = plan.capture_frontiers;
            state.captured.clear();
            state.cursor             = plan.reuse_base;
            state.prompt.emplace(std::move(prompt));
            state.lifecycle = Lifecycle::Prefilling;
            state.timings.prefill_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
            encode_uncached_images(lane, *state.prompt, plan.reuse_base);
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
            if constexpr (Variant::supports_decisions) {
                if (lanes[lane].decision) { return advance_decision(lane); }
            }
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
        // A DSpark round verifies `draft_tokens` proposals in a span one wider; a batch with a row
        // too close to the context end runs an ordinary round instead.
        const std::int32_t width =
            dspark && static_cast<std::uint32_t>(max_visible) - 1U + draft_tokens + 1U <= capacity
                ? static_cast<std::int32_t>(draft_tokens) + 1
                : 1;
        const bool speculative = width > 1;
        const auto start       = Clock::now();
        try {
            // A round no row adapts runs the base schedule, which emits no LoRA launch.
            bool adapted = false;
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                const std::uint32_t lane = batch_lanes[row];
                LaneState& state         = lanes[lane];
                const auto frontier      = static_cast<std::int32_t>(state.execution_frontier);
                stage_dspark_row(row, rows, lane, frontier, width);
                if (model.lora) {
                    const std::int32_t slot = lora_residency.slot_of(state.adapter);
                    adapted                 = adapted || slot >= 0;
                    std::fill_n(ingress->adapter_slots.begin() +
                                    static_cast<std::ptrdiff_t>(row) * width,
                                width, slot);
                }
                ingress->tokens[row]     = state.ledger.back();
                ingress->positions[row]  = frontier;
                ingress->selectors[row]  = static_cast<std::int32_t>(lane);
                ingress->conv_slots[row] = committed_conv_slot(lane);
                ingress->logical_positions[row] = frontier + 1;
                ingress->sampling[row]          = state.sampling;
                state.kv->materialize_tokens(
                    state.execution_frontier + static_cast<std::uint32_t>(width), device.stream);
                order_decode_after_checkpoint(state, lane, width);
            }
            CUDA_CHECK(cudaMemcpyAsync(ingress_device.data, ingress, sizeof(DecodeIngress),
                                       cudaMemcpyHostToDevice, device.stream));
            // The last position a row's span writes bounds the graph's attention envelope.
            const auto reach = static_cast<std::uint32_t>(max_visible - 1 + width - 1);
            GraphFamilies& families =
                graphs[graph_index(speculative ? GraphKind::Speculative : GraphKind::Decode,
                                   adapted)];
            if (inputs.use_cuda_graph) {
                launch_graph(families, rows, reach);
            } else if (speculative) {
                run_speculative_round(rows, static_cast<std::int32_t>(reach) + 1, adapted);
            } else {
                run_span_and_sample(decode_span(rows, max_visible, adapted));
            }
            // Licensed position j of row b was sampled from verify column j of that row.
            const std::span<const ops::LogprobRecord> logprobs = score_round(
                batch_lanes, inputs.use_cuda_graph
                                 ? families[static_cast<std::size_t>(rows - 1)].readout
                                 : readout);
            device.synchronize();
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                LaneState& state   = lanes[batch_lanes[row]];
                state.pending_base = state.execution_frontier;
                state.lifecycle    = Lifecycle::Pending;
                state.timings.decode_seconds += seconds;
                if (!speculative) {
                    const TokenId token = egress[row];
                    validate_token(token);
                    state.ledger.push_back(token);
                    state.pending = PendingKind::Ordinary;
                    if (dspark) { runtime::record_speculative_round(state.speculative, 0, 0); }
                    continue;
                }
                const std::int32_t count = egress[kEgressCounts + row];
                if (count < 1 || count > width) {
                    throw RoundFault("DSpark round licensed " + std::to_string(count) +
                                     " tokens for a verify span of " + std::to_string(width));
                }
                // A round verifies its whole span; the row produces no more than its budget.
                const auto verified = static_cast<std::uint32_t>(count);
                const std::uint32_t produced =
                    std::min(verified, budgets[row].generated_tokens_remaining);
                for (std::uint32_t column = 0; column < produced; ++column) {
                    const TokenId token = egress[row * static_cast<std::size_t>(width) + column];
                    validate_token(token);
                    state.ledger.push_back(token);
                }
                state.pending           = PendingKind::Speculative;
                state.pending_produced  = produced;
                state.pending_snapshot  = snapshot_index(state.conv_slot);
                runtime::record_speculative_round(state.speculative, draft_tokens, verified - 1U);
            }
            if (!speculative) {
                return runtime::BatchedGeneratedRound{
                    .tokens   = std::span<const TokenId>(egress, batch_lanes.size()),
                    .logprobs = logprobs};
            }
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                egress[kEgressCounts + row] =
                    static_cast<std::int32_t>(lanes[batch_lanes[row]].pending_produced);
            }
            return runtime::BatchedGeneratedRound{
                .tokens = std::span<const TokenId>(egress, static_cast<std::size_t>(width) *
                                                               batch_lanes.size()),
                .row_counts =
                    std::span<const std::int32_t>(egress + kEgressCounts, batch_lanes.size()),
                .row_stride = static_cast<std::uint32_t>(width),
                .logprobs   = logprobs};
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
            if (state.lifecycle != Lifecycle::Pending ||
                (state.pending != PendingKind::Ordinary &&
                 state.pending != PendingKind::Speculative)) {
                throw std::logic_error("pending batch no longer matches Program state");
            }
            if (cancelled[row] != 0) {
                clear_lane(lane);
                continue;
            }
            if (state.pending == PendingKind::Ordinary) {
                if (accepted[row] != 1) {
                    throw std::logic_error("a non-speculative round commits its single token");
                }
                resolve_pending(lane, terminal[row] != 0);
                continue;
            }
            // Only a terminal row may keep a strict prefix: the drafter's feature and context
            // describe the whole licensed run.
            if (!runtime::row_commit_is_licensed(false, accepted[row], state.pending_produced,
                                                 terminal[row] != 0)) {
                throw RoundFault("DSpark row committed " + std::to_string(accepted[row]) + " of " +
                                 std::to_string(state.pending_produced) + " licensed tokens");
            }
            resolve_speculative(lane, accepted[row], terminal[row] != 0);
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
            capacity, static_cast<std::uint64_t>(state.execution_frontier) + 1ULL + draft_tokens));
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

    // --------------------------------------------------- System One decisions (decision_impl.h)

    [[nodiscard]] BasePlan plan_decision_base(const DecisionPrompt& prompt,
                                              const runtime::ResolvedDecisionOptions& options);
    [[nodiscard]] Plan plan_decision_for_lane(std::uint32_t lane, const DecisionPrompt& prompt,
                                              const BasePlan& base_plan,
                                              std::span<const std::uint32_t> capture_depths);
    [[nodiscard]] runtime::PrefillStepResult start_decision_lane(std::uint32_t lane,
                                                                 DecisionPrompt&& prompt,
                                                                 Plan&& plan_in,
                                                                 runtime::TransientRegion);
    [[nodiscard]] DecisionOutcome take_decision_lane(std::uint32_t lane);
    [[nodiscard]] std::optional<std::string> decision_state_alias(const DecisionPrompt& prompt,
                                                                  std::uint32_t depth) const;
    [[nodiscard]] cache::ContinuationImage
    decision_state_image(std::uint32_t lane, std::uint32_t depth,
                         const artifact::Sha256Digest& preprocessing,
                         PinnedTransferBuffer& transfer, cudaStream_t stream) const;
    [[nodiscard]] cache::ContinuationImage
    export_decision_state_background(std::uint32_t lane) const;
    [[nodiscard]] std::uint32_t
    preflight_decision_state_metadata(const cache::SessionCandidateDescriptor& candidate,
                                      const DecisionPrompt& prompt) const;
    [[nodiscard]] std::uint32_t preflight_decision_state(const cache::ContinuationImage& candidate,
                                                         const DecisionPrompt& prompt,
                                                         std::int32_t adapter,
                                                         std::uint32_t* divergence) const;
    [[nodiscard]] std::shared_ptr<DecodedContinuation>
    decode_decision_state(const cache::ContinuationImage& candidate) const;
    [[nodiscard]] ContinuationRestoreFailure
    import_decision_state_lane(std::uint32_t lane, const cache::ContinuationImage& candidate,
                               const DecodedContinuation& decoded, const DecisionPrompt& prompt,
                               std::int32_t adapter, runtime::KvPageFootprint entitlement);

    [[nodiscard]] bool retained_lane_holds_decision(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) && lanes[lane].decision_state;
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
               retained_state_bytes(state, state.execution_frontier);
    }

    [[nodiscard]] std::size_t retained_lane_reused_bytes(std::uint32_t lane,
                                                         const Plan& plan) const noexcept {
        if (!has_retained_lane(lane) || plan.impl_ == nullptr ||
            plan.impl_->reuse == PrefixReusePath::FullReset) {
            return 0;
        }
        const std::uint32_t depth = plan.impl_->reuse_base;
        return static_cast<std::size_t>(pages_for_tokens(depth)) * pool->page_payload_bytes() +
               retained_state_bytes(lanes[lane], depth);
    }

    void evict_retained_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency && lanes[lane].retained) { clear_lane(lane); }
    }

    // ------------------------------------------------------------------------ LoRA residency

    [[nodiscard]] std::int32_t retained_lane_adapter(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) ? lanes[lane].adapter : -1;
    }

    // Whether a lane that is prefilling or decoding executes against `adapter`, which pins its
    // slot. A lane that merely retains state does not: the residency demotes it instead.
    [[nodiscard]] bool adapter_generating(std::int32_t adapter) const noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (lanes[lane].adapter == adapter && running(lanes[lane])) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool
    ensure_adapter_resident(std::int32_t adapter,
                            const std::function<void(std::uint32_t)>& release_retained,
                            runtime::lora::Replacement* replacement = nullptr) {
        if (adapter < 0) { return true; }
        if (!model.lora) {
            throw std::invalid_argument("selected LoRA adapter is outside the pool");
        }
        return lora_residency.ensure_resident(
            adapter, *model.lora->bank, device,
            [this](std::int32_t occupant) { return adapter_generating(occupant); },
            [&](std::int32_t evicted) {
                // Retained lanes go out through the caller, which publishes their sessions before
                // the slot's bytes change.
                for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                    if (lanes[lane].adapter == evicted && lanes[lane].retained) {
                        release_retained(lane);
                    }
                }
                for (LaneState& state : lanes) {
                    if (state.adapter == evicted) { state.adapter = -1; }
                }
            },
            replacement);
    }

    [[nodiscard]] std::vector<runtime::lora::SlotState> lora_slot_states() const {
        return lora_residency.states(
            [this](std::int32_t occupant) { return adapter_generating(occupant); });
    }

    [[nodiscard]] std::string adapter_scope(std::int32_t adapter) const {
        if (adapter < 0) { return "base"; }
        if (!model.lora) {
            throw std::invalid_argument("selected LoRA adapter is outside the pool");
        }
        return runtime::lora::adapter_scope(model.lora->fingerprints, adapter);
    }

    [[nodiscard]] runtime::KvPageFootprint
    lane_kv_footprint(std::uint32_t lane) const noexcept {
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
        return has_retained_lane(lane) ? image::ledger_digest(lanes[lane].ledger, lanes[lane].media)
                                       : std::string();
    }

    [[nodiscard]] std::vector<SlotCheckpoint> retained_lane_checkpoints(std::uint32_t lane) const {
        if (retained_lane_boundary_tokens(lane) == 0) { return {}; }
        const LaneState& state = lanes[lane];
        return {SlotCheckpoint{
            .frontier       = state.checkpoint.frontier,
            .session_digest = image::ledger_digest(
                std::span<const TokenId>(state.ledger).first(state.checkpoint.frontier),
                state.media)}};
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
        if (frontier < tokens.size() && image::prefix_digest(tokens, prompt.media, frontier) ==
                                            candidate.frontier_prefix_digest) {
            return frontier;
        }
        if (boundary != 0 && boundary < tokens.size() &&
            image::prefix_digest(tokens, prompt.media, boundary) ==
                candidate.boundary_prefix_digest) {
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
        const std::span<const TokenId> tokens(prompt.token_ids);
        if (divergence != nullptr) {
            *divergence = image::common_prefix(tokens, facts.ledger, prompt.media, facts.media);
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
        out->global_kv =
            image::decode_paged(candidate.segments, *pool, frontier, pool->plane_count());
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
        ImageFacts facts;
        try {
            facts = validate_image(candidate);
            if (facts.adapter != adapter_fingerprint(adapter)) { return Failure::MetadataMismatch; }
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
            install_image(lane, std::move(facts), decoded, pages, adapter);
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
        if (lanes[lane].decision_state) {
            throw std::invalid_argument(
                "lane holds a System One decision state, not a chat session");
        }
        if (binding.size() > image::kMaximumBinding) {
            throw std::invalid_argument("session snapshot model binding is too long");
        }
        runtime::RetainedSessionSnapshot snapshot;
        snapshot.bytes = image::encode_snapshot(
            binding, export_lane_image(lane, continuation_transfer, device.stream));
        snapshot.tokens         = static_cast<std::uint32_t>(lanes[lane].ledger.size());
        snapshot.session_digest = image::ledger_digest(lanes[lane].ledger, lanes[lane].media);
        return snapshot;
    }

    [[nodiscard]] std::uint32_t
    restore_retained_lane(std::uint32_t lane, std::span<const std::uint8_t> snapshot,
                          std::string_view binding,
                          const std::function<void(std::uint32_t)>& release_retained) {
        require_lane(lane);
        if (running(lanes[lane])) {
            throw std::logic_error("cannot restore into a lane with an active request");
        }
        if (lanes[lane].retained || lanes[lane].kv) {
            throw std::logic_error("cannot restore into a lane holding a retained session");
        }
        const cache::ContinuationImage restored = image::decode_snapshot(snapshot, binding);
        ImageFacts facts                        = validate_image(restored);
        const std::optional<std::int32_t> adapter = pool_adapter(facts.adapter);
        if (!adapter) {
            throw std::invalid_argument(
                "session snapshot was produced under a LoRA adapter outside this Engine's pool");
        }
        const std::shared_ptr<DecodedContinuation> decoded = decode_continuation(restored);
        const std::uint32_t pages                          = pages_for_tokens(facts.frontier);
        if (!kv_reservation_fits(pages, 0)) {
            throw std::invalid_argument(
                "session snapshot does not fit the free KV capacity; evict other sessions first");
        }
        // The restored lane is a reuse candidate as soon as it lands, so its adapter must hold a
        // slot; staging may demote other retained lanes through the caller.
        if (!ensure_adapter_resident(*adapter, release_retained)) {
            throw std::invalid_argument(
                "every LoRA slot is held by a running request; retry the restore later");
        }
        const auto tokens = static_cast<std::uint32_t>(facts.ledger.size());
        try {
            install_image(lane, std::move(facts), *decoded, pages, *adapter);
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

    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const {
        return lane < max_concurrency ? lanes[lane].speculative : SpeculativeStats{};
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
        out.lora_bank_bytes =
            model.lora ? static_cast<std::size_t>(model.lora->device_bytes) : std::size_t{0};
        return out;
    }

    void reset_memory_peaks() noexcept {
        if (model.weights_arena != nullptr) { model.weights_arena->reset_peak(); }
        persistent.reset_peak();
        workspace.reset_peak();
    }

    // ------------------------------------------------------------------ expert routing

    // One row per visit in schedule order; looped layers carry their pass (1-based).
    [[nodiscard]] static ExpertRouting expert_routing_layout() {
        ExpertRouting layout;
        layout.available = true;
        layout.experts   = static_cast<std::uint32_t>(Text::experts);
        layout.top_k     = static_cast<std::uint32_t>(Text::experts_per_token);
        for (const Visit& visit : kSchedule<Text>) {
            const bool looped = visit.layer >= Text::core_begin && visit.layer < Text::core_end;
            std::string label = "L" + std::to_string(visit.layer);
            if (looped) { label += "\u00b7" + std::to_string(visit.pass + 1); }
            layout.rows.push_back(ExpertRoutingRow{.label = std::move(label),
                                                   .layer = visit.layer,
                                                   .pass  = visit.pass + 1U});
        }
        return layout;
    }

    // Copies the route counters to the host behind the work already on the stream.
    void begin_expert_routing_read() {
        CUDA_CHECK(cudaMemcpyAsync(route_host.data(), route_counts.data, route_host.size(),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaEventRecord(route_read.get(), device.stream));
    }

    [[nodiscard]] bool expert_routing_read_ready() const {
        const cudaError_t status = cudaEventQuery(route_read.get());
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        return true;
    }

    void wait_expert_routing_read() const { CUDA_CHECK(cudaEventSynchronize(route_read.get())); }

    // [phase][visit][expert], prefill first, as of the last completed read.
    [[nodiscard]] std::span<const std::uint32_t> expert_routing_counts() const noexcept {
        return {static_cast<const std::uint32_t*>(route_host.data()), kRouteCounterCells};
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

    runtime::VisionLeaseLayout lease_layout;
    PagedKVTailBacking tail;
    std::optional<typename Model::Vision> leased_weights;
    std::optional<WorkspaceArena> encoder_work;
    DeviceArena persistent;
    WorkspaceArena workspace;
    const std::size_t graph_allowance_bytes;
    // DSpark proposals per round (zero without the drafter); its verify span is one wider.
    const std::uint32_t draft_tokens;
    std::optional<CyclicKVCache> rings;
    std::optional<PagedKVPool> pool;
    std::optional<DSparkState> dspark;
    std::array<Tensor, PersistentLayout<Text>::kConvTensors> conv{};
    Tensor token_counts;
    Tensor blend_sync; // zeroed with the persistent region; every blend leaves it zero
    Tensor route_counts;
    Tensor prefill_io;
    Tensor image_rows;
    Tensor decision_keys;
    // Per lane, the sliding rings and conv slot a long decision branch overwrites.
    DeviceSpan decision_saved;
    DeviceSpan ingress_device;

    PinnedHostBuffer ingress_host;
    PinnedHostBuffer prefill_host;
    PinnedHostBuffer egress_host;
    static constexpr std::size_t kRouteCounterCells =
        2U * static_cast<std::size_t>(kVisits<Text>) * static_cast<std::size_t>(Text::experts);
    PinnedHostBuffer route_host{kRouteCounterCells * sizeof(std::uint32_t)};
    CudaEvent route_read;
    // A decision unit's option probabilities (at most one per span column or per option).
    std::optional<PinnedHostBuffer> decision_host;
    // An embedding unit's head outputs, FP32 [dim, items], when the pool holds an embedding head.
    std::optional<PinnedHostBuffer> embedding_host;
    DecodeIngress* ingress = nullptr;
    std::int32_t* egress   = nullptr;
    // A round's scores: device records at their round columns and their host copy.
    ops::LogprobRecord* logprob_records = nullptr;
    PinnedHostBuffer logprob_host;
    // What the latest eager round left for scoring (a graph family keeps its own).
    RoundReadout readout;

    std::array<LaneState, kMaximumConcurrency> lanes{};

    // Decode and DSpark-round graphs by kind (graph_index) and batch size (index B-1), captured at
    // construction. With a LoRA bank each kind also has an adapted twin, replayed only by rounds
    // in which some row selects an adapter: a base-only round pays nothing for the bank.
    enum class GraphKind : std::uint8_t { Decode, Speculative };
    using GraphFamilies = std::array<DecodeGraphFamily, kMaximumConcurrency>;
    std::array<GraphFamilies, 4> graphs{};
    std::size_t graph_observed_bytes = 0;

    [[nodiscard]] static constexpr std::size_t graph_index(GraphKind kind, bool adapted) noexcept {
        return static_cast<std::size_t>(kind) * 2U + (adapted ? 1U : 0U);
    }

    // Which pool adapter occupies each bank slot; empty without a bank.
    runtime::lora::SlotResidency lora_residency;

    SpanObserver* observer = nullptr;

    // Continuation identity and transfers.
    cache::Bytes continuation_key;
    // The decision-state image kind's key (continuation_image.h).
    cache::Bytes decision_key;
    // Turn-checkpoint lane states, one pinned buffer per lane, declared before the streams that
    // write them so the streams drain first on destruction.
    std::vector<PinnedHostBuffer> checkpoint_host;
    mutable PinnedTransferBuffer continuation_transfer{kContinuationTransferBytes};
    mutable PinnedTransferBuffer export_transfer{kContinuationTransferBytes};
    CudaStream checkpoint_stream;
    CudaStream export_stream;
    CudaEvent checkpoint_fork;
    std::array<LaneEvents, kMaximumConcurrency> events;
    // The decode schedule's weight prefetches (`prefetch`).
    std::array<CudaStream, 2> prefetch_streams{CudaStream(CudaStream::Urgent{}),
                                               CudaStream(CudaStream::Urgent{})};
    CudaEvent prefetch_fork;
    CudaEvent prefetch_join;

private:
    static void require_lane_index(std::uint32_t lane, std::uint32_t lanes_count) {
        if (lane >= lanes_count) { throw std::out_of_range("request lane is out of range"); }
    }

    void require_lane(std::uint32_t lane) const { require_lane_index(lane, max_concurrency); }

    [[nodiscard]] static bool running(const LaneState& state) noexcept {
        return state.lifecycle == Lifecycle::Prefilling || state.lifecycle == Lifecycle::Active ||
               state.lifecycle == Lifecycle::Pending;
    }

    [[nodiscard]] std::int32_t committed_conv_slot(std::uint32_t lane) const noexcept {
        return static_cast<std::int32_t>(lane * Geometry::conv_slots + lanes[lane].conv_slot);
    }

    // The lane-relative slot of a DSpark round's first column snapshot: the verify columns take
    // `verify_columns` consecutive slots that leave the committed one to their own column (the
    // snapshot form reads a row's initial state before any of its writes).
    [[nodiscard]] static std::uint32_t snapshot_index(std::uint32_t committed) noexcept {
        return committed == 0 ? 1U : 0U;
    }

    [[nodiscard]] SpeculativeStats initial_speculative_stats() const {
        return runtime::initial_speculative_stats(
            dspark ? SpeculativeBackend::DSpark : SpeculativeBackend::None, draft_tokens);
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

    // An in-flight checkpoint capture may still read the lane; its bytes are simply never used,
    // and every later host access to the buffer first settles the lane's last capture.
    void clear_lane(std::uint32_t lane) noexcept {
        LaneState& state = lanes[lane];
        state.kv.reset();
        state.vision_lease.reset();
        state.prompt.reset();
        state.ledger.clear();
        state.media.clear();
        state.execution_frontier = 0;
        state.ledger_frontier    = 0;
        state.retained           = false;
        state.checkpoint         = {};
        state.reusable           = false;
        state.adapter            = -1;
        state.capture_frontiers.clear();
        state.captured.clear();
        state.decision.reset();
        state.decision_state = false;
        state.logprobs.reset();
        state.pending        = PendingKind::None;
        state.lifecycle      = Lifecycle::Empty;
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
                state.vision_lease.reset();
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

    // The strided runs of a lane's state (see continuation_image.h for the layout); the conv
    // slots are piece group kConvPieces.
    static constexpr std::uint8_t kConvPieces = 1;

    [[nodiscard]] static std::uint32_t lane_rows(std::uint32_t frontier) noexcept {
        return std::min(frontier, static_cast<std::uint32_t>(Text::sliding_window));
    }

    // A chat lane state carries every ring layer (the sliding visits, then the sliding draft
    // layers); a decision state only the sliding visits', since a decision never drafts.
    static constexpr auto kDecisionRingLayers = static_cast<std::uint32_t>(kSlidingVisits<Text>);

    [[nodiscard]] std::uint32_t chat_ring_layers() const noexcept {
        return ring_layers<Text>(inputs.features);
    }

    // The ring rows of the first `layers` ring layers and the committed conv slot.
    [[nodiscard]] static std::size_t lane_state_bytes(std::uint32_t frontier,
                                                      std::uint32_t layers) noexcept {
        return static_cast<std::size_t>(layers) * 2U * lane_rows(frontier) *
                   Geometry::kv_row_bytes +
               Geometry::conv_slot_bytes;
    }

    [[nodiscard]] std::size_t lane_state_bytes(std::uint32_t frontier) const noexcept {
        return lane_state_bytes(frontier, chat_ring_layers());
    }

    [[nodiscard]] std::size_t retained_state_bytes(const LaneState& state,
                                                   std::uint32_t frontier) const noexcept {
        return lane_state_bytes(frontier,
                                state.decision_state ? kDecisionRingLayers : chat_ring_layers());
    }

    [[nodiscard]] std::vector<StatePiece> lane_pieces(std::uint32_t lane, std::uint32_t frontier,
                                                      std::uint32_t layers) const {
        constexpr std::size_t row   = static_cast<std::size_t>(Text::head_dim) * 2U;
        constexpr auto heads        = static_cast<std::size_t>(Text::kv_heads);
        const std::uint32_t ring    = rings->capacity();
        const std::size_t pitch     = static_cast<std::size_t>(rings->padded_capacity()) * row;
        const std::uint32_t rows    = lane_rows(frontier);
        const std::uint32_t first   = (frontier - rows) % ring;
        const std::uint32_t leading = std::min(rows, ring - first);
        std::vector<StatePiece> out;
        std::size_t offset = 0;
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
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
        for (const Tensor& states : conv) {
            const Tensor slot = states.slice(2, committed_conv_slot(lane), 1);
            out.push_back({static_cast<std::uint8_t*>(slot.data), slot.bytes(), offset,
                           slot.bytes(), slot.bytes(), 1, kConvPieces});
            offset += slot.bytes();
        }
        if (offset != lane_state_bytes(frontier, layers)) {
            throw std::logic_error("lane state layout does not match its byte count");
        }
        return out;
    }

    void lane_to_bytes(std::uint32_t lane, std::uint32_t frontier, std::uint32_t layers,
                       cache::Bytes& out, PinnedTransferBuffer& transfer,
                       cudaStream_t stream) const {
        out.resize(lane_state_bytes(frontier, layers));
        pieces_to_bytes(lane_pieces(lane, frontier, layers), out, transfer, stream);
    }

    void bytes_to_lane(std::uint32_t lane, std::uint32_t frontier, std::uint32_t layers,
                       const cache::Bytes& in, PinnedTransferBuffer& transfer,
                       cudaStream_t stream) {
        if (in.size() != lane_state_bytes(frontier, layers)) {
            throw std::invalid_argument("continuation lane state has an incompatible extent");
        }
        bytes_to_pieces(lane_pieces(lane, frontier, layers), in, transfer, stream);
    }

    // Asynchronous copies between the lane and a lane-state buffer in pinned host or device
    // memory; `conv` selects the conv or the ring pieces.
    void lane_to_buffer(std::uint32_t lane, std::uint32_t frontier, std::uint32_t layers,
                        void* buffer, bool conv, cudaStream_t stream) const {
        pieces_to_buffer(lane_pieces(lane, frontier, layers), buffer, stream,
                         conv ? kConvPieces : std::uint8_t{0});
    }

    void buffer_to_lane(std::uint32_t lane, std::uint32_t frontier, std::uint32_t layers,
                        const void* buffer, cudaStream_t stream) {
        buffer_to_pieces(lane_pieces(lane, frontier, layers), buffer, stream);
    }

    // ------------------------------------------------------------------- turn checkpoints

    // Captures the lane state at `frontier` (the prompt end) into the lane's pinned buffer on the
    // checkpoint stream, overlapping the first decode rounds.
    void capture_checkpoint(std::uint32_t lane, std::uint32_t frontier) {
        cudaStream_t stream = checkpoint_stream.get();
        void* host          = checkpoint_host[lane].data();
        CUDA_CHECK(cudaEventRecord(checkpoint_fork.get(), device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, checkpoint_fork.get(), 0));
        lane_to_buffer(lane, frontier, chat_ring_layers(), host, true, stream);
        CUDA_CHECK(cudaEventRecord(events[lane].checkpoint_conv.get(), stream));
        lane_to_buffer(lane, frontier, chat_ring_layers(), host, false, stream);
        CUDA_CHECK(cudaEventRecord(events[lane].checkpoint_ring.get(), stream));
        lanes[lane].checkpoint = TurnCheckpoint{
            .valid = true, .frontier = frontier, .conv_pending = true, .ring_pending = true};
    }

    // Orders the device stream after a pending capture before the lane's state is rewritten.
    void order_after_checkpoint(std::uint32_t lane) {
        TurnCheckpoint& checkpoint = lanes[lane].checkpoint;
        if (checkpoint.conv_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint_conv.get(), 0));
            checkpoint.conv_pending = false;
        }
        if (checkpoint.ring_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint_ring.get(), 0));
            checkpoint.ring_pending = false;
        }
    }

    // A decode round of `width` columns rewrites the conv state at once and, from
    // `frontier + verify_columns + 1 - width` on, a ring row the checkpoint holds.
    void order_decode_after_checkpoint(LaneState& state, std::uint32_t lane,
                                       std::int32_t width = 1) {
        TurnCheckpoint& checkpoint = state.checkpoint;
        if (checkpoint.conv_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint_conv.get(), 0));
            checkpoint.conv_pending = false;
        }
        const std::uint32_t slack =
            Geometry::ring_rows - Text::sliding_window + 1U - static_cast<std::uint32_t>(width);
        if (checkpoint.ring_pending && state.execution_frontier >= checkpoint.frontier + slack) {
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint_ring.get(), 0));
            checkpoint.ring_pending = false;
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
        out.prefix_identity        = image::encode_prefix(ledger, state.media);
        out.frontier_prefix_digest = image::prefix_digest(ledger, state.media, frontier);
        if (boundary) {
            out.boundary_prefix_digest = image::prefix_digest(ledger, state.media, *boundary);
        }
        out.frontier_metadata = image::encode_frontier(
            image::FrontierMetadata{.execution_frontier = frontier,
                                    .ledger_frontier    = static_cast<std::uint32_t>(ledger.size()),
                                    .adapter            = adapter_fingerprint(state.adapter)});
        out.boundary_metadata = image::encode_boundary(boundary);
        image::emit_paged(out.segments,
                          export_paged_kv_logical(*state.kv, frontier, transfer, stream));
        cache::Bytes current;
        lane_to_bytes(lane, frontier, chat_ring_layers(), current, transfer, stream);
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
        if (!state.retained || !state.kv || state.decision_state || frontier == 0 ||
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
        std::vector<ImageIdentity> media;
        runtime::lora::Fingerprint adapter{};
    };

    // An adapter's identity in every image: its content fingerprint, all zero for the base.
    [[nodiscard]] runtime::lora::Fingerprint adapter_fingerprint(std::int32_t adapter) const {
        if (adapter < 0) { return image::kBaseAdapter; }
        if (!model.lora || static_cast<std::size_t>(adapter) >= model.lora->fingerprints.size()) {
            throw std::logic_error("lane names a LoRA adapter outside the pool");
        }
        return model.lora->fingerprints[static_cast<std::size_t>(adapter)];
    }

    // The pool index an image's adapter fingerprint names; nullopt when the pool lacks it.
    [[nodiscard]] std::optional<std::int32_t>
    pool_adapter(const runtime::lora::Fingerprint& fingerprint) const {
        if (fingerprint == image::kBaseAdapter) { return -1; }
        if (!model.lora) { return std::nullopt; }
        const auto found = std::ranges::find(model.lora->fingerprints, fingerprint);
        if (found == model.lora->fingerprints.end()) { return std::nullopt; }
        return static_cast<std::int32_t>(found - model.lora->fingerprints.begin());
    }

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
        facts.adapter  = metadata.adapter;
        facts.boundary = image::decode_boundary(candidate.boundary_metadata);
        if (facts.frontier > capacity || candidate.frontier_tokens != facts.frontier ||
            candidate.boundary_tokens != facts.boundary.value_or(0) ||
            (facts.boundary && *facts.boundary > facts.frontier)) {
            throw std::invalid_argument("continuation image frontiers are inconsistent");
        }
        facts.ledger = image::decode_prefix(candidate.prefix_identity,
                                            static_cast<std::size_t>(capacity) + 1U, facts.media);
        if (!inputs.features.vision && !facts.media.empty()) {
            throw std::invalid_argument("cannot restore an image prompt without Vision");
        }
        if (facts.ledger.size() != metadata.ledger_frontier ||
            std::any_of(facts.ledger.begin(), facts.ledger.end(),
                        [](TokenId token) { return token < 0 || token >= Text::token_domain; })) {
            throw std::invalid_argument("continuation image ledger is invalid");
        }
        if (image::prefix_digest(facts.ledger, facts.media, facts.frontier) !=
                candidate.frontier_prefix_digest ||
            (facts.boundary ? image::prefix_digest(facts.ledger, facts.media, *facts.boundary) !=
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
        if (image::continues(prompt.token_ids, facts.ledger, facts.frontier, prompt.media,
                             facts.media)) {
            return facts.frontier;
        }
        if (facts.boundary && image::continues(prompt.token_ids, facts.ledger, *facts.boundary,
                                               prompt.media, facts.media)) {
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
    // global KV, the lane state at the frontier and the turn checkpoint.
    void install_image(std::uint32_t lane, ImageFacts&& facts, const DecodedContinuation& decoded,
                       std::uint32_t pages, std::int32_t adapter) {
        LaneState& state         = lanes[lane];
        std::uint8_t* checkpoint = settled_checkpoint_host(lane);
        state.checkpoint         = {};
        state.kv.emplace(pool->reserve(pages));
        import_paged_kv_logical(*state.kv, decoded.global_kv, continuation_transfer, device.stream);
        state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
        state.conv_slot = 0;
        bytes_to_lane(lane, facts.frontier, chat_ring_layers(), decoded.lane, continuation_transfer,
                      device.stream);
        device.synchronize();
        if (facts.boundary) {
            std::memcpy(checkpoint, decoded.checkpoint->data(), decoded.checkpoint->size());
            state.checkpoint = TurnCheckpoint{.valid = true, .frontier = *facts.boundary};
        }
        state.ledger             = std::move(facts.ledger);
        state.media              = std::move(facts.media);
        state.execution_frontier = facts.frontier;
        state.ledger_frontier    = static_cast<std::uint32_t>(state.ledger.size());
        state.vision_lease.reset();
        state.prompt.reset();
        state.adapter   = adapter;
        state.pending   = PendingKind::None;
        state.timings        = {};
        state.reusable       = false;
        state.decision_state = false;
        state.retained       = true;
        state.lifecycle      = Lifecycle::Complete;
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

    // Commits the first `committed` columns of a DSpark round: their tokens execute, the last
    // committed token becomes the next anchor and the lane selects that column's conv snapshot.
    // Ring rows, global KV and draft context past the new frontier are dead until rewritten.
    void resolve_speculative(std::uint32_t lane, std::uint32_t committed, bool terminal) {
        LaneState& state         = lanes[lane];
        state.execution_frontier = state.pending_base + committed;
        state.ledger_frontier    = state.execution_frontier + 1U;
        state.ledger.resize(state.ledger_frontier);
        state.conv_slot = state.pending_snapshot + committed - 1U;
        state.pending   = PendingKind::None;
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
        // Leave the final framing token for logits on exact image-prompt repeats.
        const auto checkpoint = state.prompt_tokens - (!state.media.empty() ? 1U : 0U);
        if (state.reusable && begin < checkpoint) { end = std::min(end, checkpoint); }
        if (state.reusable && begin == checkpoint) {
            // This also handles a restore directly to the checkpoint.
            capture_checkpoint(lane, begin);
            order_decode_after_checkpoint(state, lane);
        }
        // A chunk ends on every capture frontier so the lane's state there can be exported.
        const auto capture =
            std::find_if(state.capture_frontiers.begin(), state.capture_frontiers.end(),
                         [&](std::uint32_t depth) { return depth > begin; });
        if (capture != state.capture_frontiers.end()) { end = std::min(end, *capture); }
        const auto width          = static_cast<std::int32_t>(end - begin);
        const bool last           = end == state.prompt_tokens;

        auto* host = static_cast<std::int32_t*>(prefill_host.data());
        const std::span<const TokenId> ids(state.prompt->token_ids);
        for (std::int32_t column = 0; column < width; ++column) {
            host[column]                 = ids[begin + static_cast<std::uint32_t>(column)];
            host[prefill_chunk + column] = static_cast<std::int32_t>(begin) + column;
        }
        // The selector, then the drafter's counts and feature column (see SpanControl).
        const std::int32_t ring_first = std::max(0, width - Text::sliding_window);
        host[2 * prefill_chunk]       = static_cast<std::int32_t>(lane);
        host[2 * prefill_chunk + 1]   = width;
        host[2 * prefill_chunk + 2]   = width - ring_first;
        host[2 * prefill_chunk + 3]   = width - 1;
        const std::int32_t slot       = lora_residency.slot_of(state.adapter);
        if (slot >= 0) { std::fill_n(host + 2 * prefill_chunk + 4, width, slot); }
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
        if (!state.media.empty() && (!encoder_work || state.vision_lease)) {
            span.image_rows = image_rows.slice(2, encoder_work ? 0 : lane, 1);
            span.image_runs = prompt_image_runs(*state.prompt, begin, width);
        }
        span.width             = width;
        span.batch             = 1;
        span.sequence          = true;
        span.conv_slot         = committed_conv_slot(lane);
        span.tokens            = Tensor(io, DType::I32, {width});
        span.positions         = Tensor(io + base, DType::I32, {width, 1});
        span.selectors         = Tensor(io + 2 * base, DType::I32, {1});
        span.draft_counts      = Tensor(io + 2 * base + 1, DType::I32, {1});
        span.ring_counts       = Tensor(io + 2 * base + 2, DType::I32, {1});
        span.ring_first        = ring_first;
        span.feature_columns   = Tensor(io + 2 * base + 3, DType::I32, {1});
        span.max_visible       = static_cast<std::int32_t>(end);
        span.readout_first     = width - 1;
        span.readout           = 1;
        span.logical_positions = logical_positions_tensor(1);
        span.sampling          = sampling_device();
        span.purpose           = ops::kSamplePurposePrefill;
        if (slot >= 0) { span.adapters = Tensor(io + 2 * base + 4, DType::I32, {width}); }
        std::span<const ops::LogprobRecord> logprobs;
        if (last) {
            run_span_and_sample(span);
            logprobs = score_round(std::span<const std::uint32_t>(&lane, 1), readout);
        } else {
            run_span(span, nullptr);
        }
        device.synchronize();
        state.cursor = end;
        if (state.vision_lease && !media_after(*state.prompt, end)) { state.vision_lease.reset(); }
        if (capture != state.capture_frontiers.end() && *capture == end) {
            state.captured.push_back(CapturedContinuation{
                .depth = end,
                .image = build_image(lane, end, std::span<const TokenId>(ids).first(end),
                                     std::nullopt, continuation_transfer, device.stream)});
        }
        if (last && state.reusable && state.media.empty()) { capture_checkpoint(lane, end); }
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        runtime::PrefillStepResult result;
        result.summary                 = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                                               .reused_prompt_tokens = state.reuse_base,
                                                               .prefix_reuse_path    = state.reuse};
        result.holding_kv_tail         = bool(state.vision_lease);
        result.processed_prompt_tokens = end - begin;
        result.host_input_consumed     = true;
        if (!last) { return result; }

        const TokenId token = egress[0];
        validate_token(token);
        state.ledger.push_back(token);
        state.vision_lease.reset();
        state.prompt.reset();
        state.pending   = PendingKind::Begin;
        state.lifecycle = Lifecycle::Pending;
        result.complete = true;
        result.round    = runtime::GeneratedRound{.tokens   = std::span<const TokenId>(egress, 1),
                                                  .logprobs = logprobs};
        return result;
    }

    // Decision units (decision_impl.h).
    [[nodiscard]] runtime::PrefillStepResult advance_decision(std::uint32_t lane);
    [[nodiscard]] std::uint32_t decision_state_unit(std::uint32_t lane, DecisionRun& run);
    void decision_pass_unit(std::uint32_t lane, DecisionRun& run,
                            const runtime::branch_pack::Pass& pass);
    [[nodiscard]] std::uint32_t decision_long_unit(std::uint32_t lane, DecisionRun& run);
    // Encodes the question images that need rows; returns the seconds it took.
    [[nodiscard]] double encode_branch_images(std::uint32_t lane, DecisionRun& run,
                                              std::uint32_t reused);
    [[nodiscard]] bool decision_reads_images(const DecisionRun& run) const;
    [[nodiscard]] std::vector<ImageRowRun>
    branch_image_runs(const DecisionRun& run,
                      std::span<const runtime::decision::ImageRun> runs) const;
    [[nodiscard]] SpanControl
    stage_decision_span(std::uint32_t lane, std::span<const TokenId> ids, std::uint32_t position,
                        std::span<const runtime::branch_pack::Segment> segments);
    template <class Readout>
    void run_decision_span(const SpanControl& span, Readout&& readout);
    void project_readouts(const Tensor& hidden, std::span<const std::int32_t> columns,
                          const Tensor& index_storage, const Tensor& gathered_storage,
                          const Tensor& weight, const Tensor& bias, Tensor& out);
    void score_options(const Tensor& queries, const Tensor& keys,
                       std::span<const std::int32_t> questions, const Tensor& table_storage,
                       const Tensor& probabilities_storage, float scale);
    [[nodiscard]] runtime::lora::DecisionHeadPlanes decision_head(std::int32_t adapter) const;
    // Projects `columns` of a span's final hidden, one per item, through the leading
    // `embedding_dimensions` rows of the lane adapter's embedding head into `embedding_host`.
    void project_embeddings(std::uint32_t lane, const DecisionRun& run, const Tensor& hidden,
                            std::span<const std::int32_t> columns);
    // After the unit synchronized: hands each of `items` its vector from `embedding_host`.
    void store_embeddings(DecisionRun& run, std::span<const std::uint32_t> items) const;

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

    [[nodiscard]] SpanControl decode_span(std::int32_t rows, std::int32_t max_visible,
                                          bool adapted) const {
        SpanControl span;
        if (adapted) {
            span.adapters = ingress_i32(offsetof(DecodeIngress, adapter_slots), {rows});
        }
        span.width             = 1;
        span.batch             = rows;
        span.sequence          = false;
        span.route_phase       = RoutePhase::Decode;
        span.tokens            = ingress_i32(offsetof(DecodeIngress, tokens), {rows});
        span.positions         = ingress_i32(offsetof(DecodeIngress, positions), {1, rows});
        span.selectors         = ingress_i32(offsetof(DecodeIngress, selectors), {rows});
        span.conv_slots        = ingress_i32(offsetof(DecodeIngress, conv_slots), {rows});
        span.conv_bases        = span.conv_slots;
        span.draft_counts      = ingress_i32(offsetof(DecodeIngress, draft_counts), {rows});
        span.ring_counts       = span.draft_counts;
        span.max_visible       = max_visible;
        span.readout_first     = 0;
        span.readout           = rows;
        span.logical_positions = logical_positions_tensor(rows);
        span.sampling          = sampling_device();
        span.purpose           = ops::kSamplePurposeDecode;
        return span;
    }

    // The verify span of a DSpark round over the ingress: `draft_tokens + 1` columns per row from
    // each row's committed conv slot into its snapshot slots. The tokens, and the counts and
    // feature columns of its draft commit, come from the round itself.
    [[nodiscard]] SpanControl verify_span(std::int32_t rows, std::int32_t max_visible,
                                          bool adapted) const {
        const auto width  = static_cast<std::int32_t>(draft_tokens) + 1;
        SpanControl span  = decode_span(rows, max_visible, false);
        span.width        = width;
        if (adapted) {
            span.adapters = ingress_i32(offsetof(DecodeIngress, adapter_slots), {width * rows});
        }
        span.positions    = ingress_i32(offsetof(DecodeIngress, verify_positions), {width, rows});
        span.conv_bases   = ingress_i32(offsetof(DecodeIngress, snapshot_slots), {rows});
        span.readout      = width * rows;
        span.draft_counts = Tensor();
        span.ring_counts  = Tensor();
        return span;
    }

    // Stages row `row` of a `rows`-row round at `frontier` for the drafter: its conv snapshot
    // slots, a W = 1 round's draft counts, and a DSpark round's positions and proposal parameters.
    void stage_dspark_row(std::size_t row, std::int32_t rows, std::uint32_t lane,
                          std::int32_t frontier, std::int32_t width) {
        if (!dspark) { return; }
        const LaneState& state       = lanes[lane];
        ingress->snapshot_slots[row] = static_cast<std::int32_t>(lane * Geometry::conv_slots +
                                                                 snapshot_index(state.conv_slot));
        ingress->draft_counts[row]   = 1;
        for (std::int32_t column = 0; column < width; ++column) {
            ingress->verify_positions[row * static_cast<std::size_t>(width) + column] =
                frontier + column;
        }
        for (std::int32_t column = 0; column < static_cast<std::int32_t>(kDSparkBlock); ++column) {
            ingress->block_positions[row * kDSparkBlock + column] = frontier + column;
        }
        for (std::uint32_t step = 0; step < draft_tokens; ++step) {
            ingress->step_positions[step * static_cast<std::size_t>(rows) + row] =
                frontier + 1 + static_cast<std::int32_t>(step);
        }
        ingress->draft_sampling[row]              = state.sampling;
        ingress->draft_sampling[row].token_counts = nullptr;
    }

    // Captures every decode profile (and with DSpark every round profile) of every batch size and
    // instantiates one executable per kind and batch size. Profiles of one batch size share their
    // topology and differ only in the attention envelope (the last position a round writes), so
    // switching profiles is an executable update. The workspace is empty here and at every decode
    // round, so the captured scratch addresses are the replayed ones.
    void prepare_decode_graphs() {
        std::size_t free_before = 0;
        std::size_t total       = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
        const std::vector<std::uint32_t> frontiers = decode_graph_frontiers(capacity);
        const auto capture                         = [&](GraphFamilies& families, auto&& run) {
            for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
                DecodeGraphFamily& family = families[batch - 1];
                family.profiles.resize(frontiers.size());
                for (std::size_t index = 0; index < frontiers.size(); ++index) {
                    DecodeGraphProfile& profile = family.profiles[index];
                    profile.max_frontier        = frontiers[index];
                    const auto rows             = static_cast<std::int32_t>(batch);
                    const auto visible          = static_cast<std::int32_t>(frontiers[index] + 1);
                    profile.definition.capture(device.stream, [&] { run(rows, visible); });
                    if (index != 0 && (readout.logits.data != family.readout.logits.data ||
                                       readout.reserved != family.readout.reserved)) {
                        throw std::logic_error("decode graph profiles disagree on their readout");
                    }
                    family.readout = readout;
                }
                family.executable.instantiate(family.profiles.front().definition);
                family.installed = 0;
                family.executable.upload(device.stream);
            }
        };
        for (const bool adapted : {false, true}) {
            if (adapted && !model.lora) { break; }
            capture(graphs[graph_index(GraphKind::Decode, adapted)],
                    [&](std::int32_t rows, std::int32_t visible) {
                        run_span_and_sample(decode_span(rows, visible, adapted));
                    });
            if (dspark) {
                capture(graphs[graph_index(GraphKind::Speculative, adapted)],
                        [&](std::int32_t rows, std::int32_t visible) {
                            run_speculative_round(rows, visible, adapted);
                        });
            }
        }
        device.synchronize();
        std::size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        graph_observed_bytes = free_before > free_after ? free_before - free_after : 0;
    }

    void launch_graph(GraphFamilies& families, std::int32_t rows, std::uint32_t max_frontier) {
        DecodeGraphFamily& family = families[static_cast<std::size_t>(rows - 1)];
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

    // Once a round body is enqueued: token_logprobs over the logits `view` left in the workspace
    // for the rows of `batch_lanes` that score their tokens (column j of row b scores licensed
    // position j), then one copy of the round's records to the pinned host buffer. Enqueues
    // nothing and returns an empty span when no row asked; the caller synchronizes before reading
    // the records.
    [[nodiscard]] std::span<const ops::LogprobRecord>
    score_round(std::span<const std::uint32_t> batch_lanes, const RoundReadout& view) {
        ops::TokenLogprobRows rows{.cols_per_row = view.width};
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::optional<std::uint32_t>& top = lanes[batch_lanes[row]].logprobs;
            if (!top) { continue; }
            rows.enabled |= 1U << row;
            rows.top_n[row] = static_cast<std::int32_t>(*top);
        }
        if (rows.enabled == 0) { return {}; }
        const auto per_row        = static_cast<std::size_t>(view.width);
        const std::size_t columns = batch_lanes.size() * per_row;
        if (columns > static_cast<std::size_t>(round_columns(inputs)) ||
            static_cast<std::size_t>(view.logits.ne[1]) != columns ||
            static_cast<std::size_t>(view.tokens.ne[0]) != columns ||
            (per_row > 1 && static_cast<std::size_t>(view.counts.ne[0]) != batch_lanes.size()) ||
            workspace.used() != 0) {
            throw std::logic_error("round log probability readout does not match the round");
        }
        // The round's logits and tokens lie below `reserved`; the Op's scratch goes above them.
        auto scope = workspace.scope();
        (void)workspace.alloc_bytes(view.reserved);
        const std::size_t rows_per_call = std::max<std::size_t>(
            1, static_cast<std::size_t>(ops::kTokenLogprobsMaxColumns) / per_row);
        for (std::size_t first = 0; first < batch_lanes.size(); first += rows_per_call) {
            const std::size_t count = std::min(rows_per_call, batch_lanes.size() - first);
            ops::TokenLogprobRows part{.cols_per_row = view.width};
            for (std::size_t row = 0; row < count; ++row) {
                part.top_n[row] = rows.top_n[first + row];
                if (((rows.enabled >> (first + row)) & 1U) != 0) { part.enabled |= 1U << row; }
            }
            if (part.enabled == 0) { continue; }
            const auto column = static_cast<std::int32_t>(first * per_row);
            const auto width  = static_cast<std::int32_t>(count * per_row);
            const Tensor part_tokens = view.tokens.slice(0, column, width);
            Tensor part_counts;
            if (per_row > 1) {
                part_counts = view.counts.slice(0, static_cast<std::int32_t>(first),
                                                static_cast<std::int32_t>(count));
            }
            ops::token_logprobs(view.logits.slice(1, column, width), part_tokens,
                                per_row > 1 ? &part_counts : nullptr, Text::token_domain, part,
                                logprob_records + first * per_row, workspace, device.stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logprob_records,
                                   columns * sizeof(ops::LogprobRecord), cudaMemcpyDeviceToHost,
                                   device.stream));
        return {static_cast<const ops::LogprobRecord*>(logprob_host.data()), columns};
    }

    // Runs the span and samples its readout columns into `egress` (host, after the caller's
    // synchronization).
    void run_span_and_sample(const SpanControl& span) {
        auto scope          = workspace.scope();
        SpanBuffers buffers = allocate_span<Variant>(workspace, span.width, span.batch,
                                                     span.readout, dspark.has_value(), true);
        readout             = RoundReadout{.logits   = buffers.logits,
                                           .tokens   = buffers.sampled,
                                           .reserved = workspace.used()};
        run_visits(span, buffers);
        compute_logits(buffers);
        ops::sample(buffers.logits, buffers.sampled, Text::token_domain, span.sampling,
                    span.logical_positions, span.purpose, workspace, device.stream);
        if (dspark) { commit_draft(span, buffers); }
        CUDA_CHECK(cudaMemcpyAsync(egress, buffers.sampled.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(span.readout),
                                   cudaMemcpyDeviceToHost, device.stream));
    }

    void run_span(const SpanControl& span, SpanBuffers*) {
        auto scope          = workspace.scope();
        SpanBuffers buffers = allocate_span<Variant>(workspace, span.width, span.batch,
                                                     span.readout, dspark.has_value(), true);
        run_visits(span, buffers);
        if (dspark) { commit_draft(span, buffers); }
    }

    // One DSpark round of `rows` rows over the staged ingress: propose, verify the anchor and the
    // proposals in one span, accept, and commit the draft context of every licensed column. The
    // licensed tokens and counts land in `egress`. The drafter proposes from the base weights; an
    // adapted row's verify span runs its adapter, so only the target's choice is committed.
    void run_speculative_round(std::int32_t rows, std::int32_t max_visible, bool adapted) {
        const auto k             = static_cast<std::int32_t>(draft_tokens);
        const auto width         = k + 1;
        cudaStream_t stream      = device.stream;
        auto scope               = workspace.scope();
        SpeculativeBuffers round = allocate_speculative<Variant>(workspace, k, rows);
        SpanControl span         = verify_span(rows, max_visible, adapted);
        const Tensor anchors     = ingress_i32(offsetof(DecodeIngress, tokens), {rows});
        const Tensor lengths     = ingress_i32(offsetof(DecodeIngress, positions), {rows});
        Drafter::propose(
            model, *dspark,
            typename Drafter::ProposeInputs{
                .anchors        = anchors,
                .lengths        = lengths,
                .lanes          = span.selectors,
                .positions      = ingress_i32(offsetof(DecodeIngress, block_positions),
                                              {static_cast<std::int32_t>(kDSparkBlock), rows}),
                .step_positions = ingress_i32(offsetof(DecodeIngress, step_positions), {rows, k}),
                .sampling       = draft_sampling_device(),
                .max_context    = max_visible - width},
            k, rows, workspace, round.drafts, round.draft_logits, stream);
        if (observer != nullptr) { observer->draft(round.drafts, round.draft_logits); }
        ops::speculative_prepare_block_verify_ids(anchors, round.drafts, round.verify_ids, stream);
        span.tokens = round.verify_ids.view({width * rows});
        {
            auto inner = workspace.scope();
            SpanBuffers buffers =
                allocate_span<Variant>(workspace, width, rows, width * rows, true, true);
            readout = RoundReadout{.logits   = buffers.logits,
                                   .tokens   = round.licensed_tokens.view({width * rows}),
                                   .counts   = round.licensed_counts,
                                   .width    = width,
                                   .reserved = workspace.used()};
            run_visits(span, buffers);
            compute_logits(buffers);
            ops::speculative_accept_block_drafts(
                buffers.logits.view({Text::vocab_rows, width, rows}), round.draft_logits,
                round.drafts, lengths, round.licensed_tokens, round.licensed_counts, round.accepted,
                Text::token_domain, span.sampling, draft_sampling_device(), workspace, stream);
            span.draft_counts    = round.licensed_counts;
            span.ring_counts     = round.licensed_counts;
            span.feature_columns = round.accepted;
            commit_draft(span, buffers);
        }
        CUDA_CHECK(cudaMemcpyAsync(egress, round.licensed_tokens.data,
                                   round.licensed_tokens.bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(egress + kEgressCounts, round.licensed_counts.data,
                                   round.licensed_counts.bytes(), cudaMemcpyDeviceToHost, stream));
    }

    [[nodiscard]] const ops::SamplingConfig* draft_sampling_device() const {
        return reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<std::uint8_t*>(ingress_device.data) +
            offsetof(DecodeIngress, draft_sampling));
    }

    [[nodiscard]] std::array<Tensor, 4> draft_taps(const SpanBuffers& b) const {
        const std::int32_t t = b.taps.ne[1];
        std::array<Tensor, 4> out;
        for (std::int32_t index = 0; index < 4; ++index) {
            out[static_cast<std::size_t>(index)] =
                b.taps.slice(2, index, 1).view({Text::hidden, t});
        }
        return out;
    }

    // Appends the draft context of the span's committed columns and keeps each row's feature.
    void commit_draft(const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream              = device.stream;
        const std::array<Tensor, 4> taps = draft_taps(b);
        Drafter::append_context(model, taps, span.positions, span.draft_counts, span.ring_counts,
                                span.ring_first, span.selectors, span.width, span.batch, *dspark,
                                b.context, stream);
        Drafter::features(model, taps, b.context, stream);
        Tensor features = dspark->features;
        if (span.width == 1) {
            ops::scatter(b.context.mix, span.selectors, features, stream);
            return;
        }
        ops::speculative_select_accepted_hidden(
            b.context.mix.view({Text::hidden, span.width, span.batch}), span.feature_columns,
            b.context.rows, stream);
        ops::scatter(b.context.rows, span.selectors, features, stream);
    }

    [[nodiscard]] std::size_t target_plane_count() const noexcept {
        return static_cast<std::size_t>(kGlobalVisits<Text>) * (codec.quantized() ? 4U : 2U);
    }

    // Binds the drafter's state, folds its readout and fills its mask block (construction only).
    void bind_dspark(const DeviceSpan& backing) {
        if (!model.dspark) {
            throw std::invalid_argument("DSpark is enabled but the model view holds no drafter");
        }
        const auto first = static_cast<std::uint32_t>(kSlidingVisits<Text>);
        const std::size_t plane = target_plane_count();
        DSparkState state;
        state.rings          = {rings->layer_view(first), rings->layer_view(first + 1U)};
        state.global         = PagedKVBatchLayerView{.k_pages      = pool->plane(plane),
                                                     .v_pages      = pool->plane(plane + 1U),
                                                     .block_tables = pool->block_tables(),
                                                     .head_dim     = Text::head_dim,
                                                     .num_kv_heads = Text::kv_heads,
                                                     .dtype        = DType::BF16};
        state.features       = layout.dspark_features.bind(backing);
        state.folded_weight  = layout.dspark_folded_weight.bind(backing);
        state.folded_bias    = layout.dspark_folded_bias.bind(backing);
        state.block          = layout.dspark_block.bind(backing);
        state.roots          = layout.dspark_roots.bind(backing);
        state.steps          = layout.dspark_steps.bind(backing);
        constexpr auto block = static_cast<std::int32_t>(kDSparkBlock);
        std::vector<std::int32_t> roots(max_concurrency);
        std::vector<std::int32_t> steps;
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            roots[row] = static_cast<std::int32_t>(row) * block;
        }
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(max_concurrency); ++batch) {
            for (std::int32_t step = 0; step + 1 < block; ++step) {
                for (std::int32_t row = 0; row < batch; ++row) {
                    steps.push_back(row * block + 1 + step);
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(state.roots.data, roots.data(), state.roots.bytes(),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(state.steps.data, steps.data(), state.steps.bytes(),
                                   cudaMemcpyHostToDevice, device.stream));
        dspark.emplace(state);
        Drafter::fold(model, *dspark, device.stream);
        device.synchronize();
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

    // The tower and text use the same scratch at disjoint times. Projected rows live in a
    // per-lane slab until the last prefill chunk, even if other lanes run in between.
    static bool media_after(const PreparedPrompt& prompt, std::uint32_t cursor) {
        if (prompt.images.empty()) { return false; }
        const auto& last = prompt.images.back();
        return prompt.media.back().first_pad + last.patch_width * last.patch_height / 4 > cursor;
    }

    void acquire_vision(LaneState& state) {
        state.vision_lease = std::make_unique<runtime::VisionLease>(
            *pool, *model.pinned_vision, lease_layout.weights.bind(tail.alias()), device.stream);
    }

    // Encodes `image` into the lane's image rows from row `offset` on.
    void encode_image_rows(std::uint32_t lane, const PatchImage& image, int offset) {
        const int patches = image.patch_width * image.patch_height;
        const int cells   = patches / 4;
        auto& scratch     = encoder_work ? *encoder_work : workspace;
        auto scope        = scratch.scope();
        auto input        = scratch.alloc(DType::BF16, {1200, patches});
        CUDA_CHECK(cudaMemcpyAsync(input.data, image.pixels.data(), input.bytes(),
                                   cudaMemcpyHostToDevice, device.stream));
        auto output = image_rows.slice(2, encoder_work ? 0 : lane, 1).slice(1, offset, cells);
        encode_image(leased_weights ? *leased_weights : *model.vision, input, image.patch_width,
                     image.patch_height, scratch, output, device.stream);
    }

    void encode_uncached_images(std::uint32_t lane, PreparedPrompt& prompt, std::uint32_t reused) {
        if (prompt.images.empty()) { return; }
        const auto started = Clock::now();
        bool encoded       = false;
        int offset         = 0;
        for (std::size_t i = 0; i < prompt.images.size(); ++i) {
            const auto& image = prompt.images[i];
            const int cells   = image.patch_width * image.patch_height / 4;
            if (prompt.media[i].first_pad + cells > reused) {
                encode_image_rows(lane, image, offset);
                encoded = true;
            }
            offset += cells;
        }
        if (encoded) {
            device.synchronize();
            lanes[lane].timings.vision_seconds =
                std::chrono::duration<double>(Clock::now() - started).count();
        }
        for (auto& image : prompt.images) { std::vector<std::uint16_t>().swap(image.pixels); }
    }

    // The image-row runs of the prompt columns [begin, begin + width): a prompt's images take
    // consecutive rows in prompt order.
    static std::vector<ImageRowRun> prompt_image_runs(const PreparedPrompt& prompt,
                                                      std::uint32_t begin, std::int32_t width) {
        std::vector<ImageRowRun> runs;
        int offset = 0;
        for (std::size_t i = 0; i < prompt.images.size(); ++i) {
            const auto& image = prompt.images[i];
            const auto cells =
                static_cast<std::uint32_t>(image.patch_width * image.patch_height / 4);
            const auto first = prompt.media[i].first_pad;
            const auto from  = std::max(first, begin);
            const auto to    = std::min(first + cells, begin + static_cast<std::uint32_t>(width));
            if (from < to) {
                runs.push_back(ImageRowRun{.column = static_cast<std::int32_t>(from - begin),
                                           .row = static_cast<std::int32_t>(offset + from - first),
                                           .count = static_cast<std::int32_t>(to - from)});
            }
            offset += static_cast<int>(cells);
        }
        return runs;
    }

    void scatter_vision(const SpanControl& span, Tensor& embeddings) {
        for (const ImageRowRun& run : span.image_runs) {
            if (run.count <= 0 || run.column < 0 || run.column > span.width - run.count ||
                run.row < 0 || run.row > span.image_rows.ne[1] - run.count) {
                throw std::logic_error("image row run lies outside its span or image rows");
            }
            auto from = span.image_rows.slice(1, run.row, run.count);
            auto to   = embeddings.slice(1, run.column, run.count);
            CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, to.bytes(), cudaMemcpyDeviceToDevice,
                                       device.stream));
        }
    }

    // The drafter's target taps are the outputs of the visits before its target visits (4, 22
    // and 40) and the final normed hidden of every span column.
    void capture_visit_output(SpanBuffers& b, int visit, const Tensor& partial) {
        if (observer != nullptr) { observer->visit_output(visit, partial); }
        if (b.taps.data == nullptr) { return; }
        constexpr auto& targets = Variant::DSparkConfig::target_visits;
        for (std::size_t tap = 0; tap + 1 < targets.size(); ++tap) {
            if (visit + 1 == targets[tap]) {
                CUDA_CHECK(cudaMemcpyAsync(b.taps.slice(2, static_cast<std::int32_t>(tap), 1).data,
                                           partial.data, partial.bytes(), cudaMemcpyDeviceToDevice,
                                           device.stream));
            }
        }
    }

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
            capture_visit_output(b, index, slab(b, stack.partial));
        }
        if (stack.blocks != 4 || stack.partial != 4) {
            throw std::logic_error("coda ended with an unexpected stack");
        }
        join_prefetches(span);
        // Final read over [E, b0, c^2, P^2, d]: for the readout columns only, or for every column
        // as the drafter's last tap, of which the readout columns are a slice.
        const std::array<Tensor, 1> norm{model.final_norm};
        if (b.taps.data != nullptr) {
            Tensor all = b.taps.slice(2, 3, 1).view({Text::hidden, span.width * span.batch});
            ops::block_attention_residual(slabs(b, 0, stack.blocks), slab(b, stack.partial),
                                          Tensor(), model.queries.output, norm, kEps, kEps, all,
                                          stream);
            b.hidden = all.slice(1, span.readout_first, span.readout);
            return;
        }
        const Tensor blocks = slabs(b, 0, stack.blocks).slice(1, span.readout_first, span.readout);
        const Tensor last   = slab(b, stack.partial).slice(1, span.readout_first, span.readout);
        Tensor hidden       = b.hidden;
        ops::block_attention_residual(blocks, last, Tensor(), model.queries.output, norm, kEps,
                                      kEps, hidden, stream);
    }

    // The softcapped FP32 logits of the readout columns.
    void compute_logits(SpanBuffers& b) {
        cudaStream_t stream = device.stream;
        ops::linear_fp32(b.hidden, model.unembed, b.logits, stream);
        Tensor real = b.logits.slice(0, 0, Text::token_domain);
        ops::tanh_softcap(real, Text::logit_softcap, real, stream);
        if (observer != nullptr) { observer->readout(b.hidden, b.logits); }
    }

    // Decode overlaps each attention projection's weight transfer with the latency-bound kernels
    // before it: the input projection's with the visit's residual reads and blends, the output
    // projection's with the convs and attention. A prefetch forks from the visit's stream at the
    // start of that window. The side streams join back once per span, so a projection never waits
    // for its prefetch. Each kind has its own side stream at the highest priority. If both kinds
    // shared one stream, or ran at default priority, a prefetch could start late, and the
    // following ones would queue behind it. They then ran during the wrong visit, and decode got
    // up to 0.8 ms per token slower than with no prefetch at all. As built, prefetch saves about
    // 0.5 ms. Prefill spans are compute-bound and skip prefetch.
    template <class Issue>
    void prefetch(const SpanControl& span, PrefetchKind kind, Issue&& issue) {
        if (span.sequence) { return; }
        const cudaStream_t side = prefetch_streams[static_cast<std::size_t>(kind)].get();
        CUDA_CHECK(cudaEventRecord(prefetch_fork.get(), device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(side, prefetch_fork.get()));
        issue(side);
    }

    void join_prefetches(const SpanControl& span) {
        if (span.sequence) { return; }
        for (const CudaStream& side : prefetch_streams) {
            CUDA_CHECK(cudaEventRecord(prefetch_join.get(), side.get()));
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, prefetch_join.get()));
        }
    }

    struct LoraTarget {
        const runtime::lora::SiteWeights* site;
        Tensor* destination;
        const Tensor& input;
    };

    // Adds each banked site's correction of `input` to its destination, for the columns whose
    // adapter slot is non-negative. A site outside the bank profile is skipped.
    void lora_apply(std::initializer_list<LoraTarget> targets, const Tensor& adapters) {
        ops::LoraGroup group;
        group.rank          = model.lora->rank;
        group.stored_rank   = model.lora->rank;
        group.adapter_count = static_cast<std::int32_t>(model.lora->slots);
        std::array<Tensor*, ops::kMaximumLoraSites> destinations{};
        std::array<Tensor, ops::kMaximumLoraSites> inputs{};
        std::int32_t count = 0;
        for (const LoraTarget& target : targets) {
            if (!target.site->present()) { continue; }
            group.sites[static_cast<std::size_t>(count)] =
                ops::LoraSite{.a                = target.site->a.data,
                              .b                = target.site->b.data,
                              .n                = target.destination->ne[0],
                              .k                = target.input.ne[0],
                              .a_adapter_stride = target.site->a_adapter_stride,
                              .b_adapter_stride = target.site->b_adapter_stride};
            inputs[count]         = target.input;
            destinations[count++] = target.destination;
        }
        if (count == 0) { return; }
        group.site_count = count;
        ops::lora_delta_add(
            std::span<const Tensor>(inputs.data(), static_cast<std::size_t>(count)), group,
            adapters,
            std::span<Tensor* const>(destinations.data(), static_cast<std::size_t>(count)),
            workspace, device.stream);
    }

    // The committed BF16 [C,3] window of one conv stream, the read-only state of a segmented span.
    [[nodiscard]] static Tensor committed_window(const Tensor& states, const SpanControl& span) {
        return states.slice(2, span.conv_slot, 1).view({states.ne[0], states.ne[1]});
    }

    // One conv stream of one visit, in the span's form.
    void conv_static(const SpanControl& span, int visit, std::size_t stream_index, const Tensor& x,
                     const Tensor& weight, const Tensor& residual, const Tensor& addend,
                     Tensor& out) {
        Tensor& states              = conv[static_cast<std::size_t>(visit) * 4 + stream_index];
        const std::int32_t channels = x.ne[0];
        const Tensor taps           = weight.view({Text::conv_kernel, channels});
        if (span.segments.data != nullptr) {
            const ops::ShortConvSnapshotStream one{.x        = x,
                                                   .weight   = taps,
                                                   .states   = committed_window(states, span),
                                                   .residual = residual,
                                                   .addend   = addend,
                                                   .out      = out};
            ops::short_conv_segmented({&one, 1}, span.segments, device.stream);
            return;
        }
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
        ops::short_conv_snapshot({&one, 1}, Tensor(), span.conv_slots, span.conv_bases,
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
        if (span.segments.data != nullptr) {
            const auto segmented = [&](std::size_t stream_index, const Tensor& x, const Tensor& w,
                                       const Tensor& taps, const Tensor& out) {
                return ops::ShortConvSnapshotStream{
                    .x      = x,
                    .weight = weight(w),
                    .taps   = Dynamic ? taps : Tensor(),
                    .states = committed_window(states(stream_index), span),
                    .out    = out};
            };
            const std::array<ops::ShortConvSnapshotStream, 2> streams{
                segmented(kConvKey, b.k_lin, key_weight, b.key_taps, b.k_conv),
                segmented(kConvValue, b.v_lin, value_weight, b.value_taps, b.v_conv)};
            if constexpr (Dynamic) {
                ops::dynamic_short_conv_segmented(streams, span.segments, device.stream);
            } else {
                ops::short_conv_segmented(streams, span.segments, device.stream);
            }
            return;
        }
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
            ops::dynamic_short_conv_snapshot(streams, Tensor(), span.conv_slots, span.conv_bases,
                                             device.stream);
        } else {
            ops::short_conv_snapshot(streams, Tensor(), span.conv_slots, span.conv_bases,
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
        prefetch(span, PrefetchKind::AttentionInput,
                 [&](cudaStream_t side) { Variant::prefetch_attention_input(w.projection, side); });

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
        const LoraLayerWeights* lora = span.adapters.data != nullptr
                                           ? &model.lora->layers[static_cast<std::size_t>(layer)]
                                           : nullptr;
        if (lora != nullptr) {
            lora_apply({{&lora->query, &projections.q, xq},
                        {&lora->relative, &projections.r, xq},
                        {&lora->gate, &projections.gate, xq},
                        {&lora->sink, &projections.sink, xq},
                        {&lora->key, &projections.k, xk},
                        {&lora->value, &projections.v, xv}},
                       span.adapters);
        }
        prefetch(span, PrefetchKind::AttentionOutput, [&](cudaStream_t side) {
            Variant::prefetch_attention_output(w.projection, side);
        });
        if constexpr (kGlobal) {
            conv_key_value<true>(span, index, w.key_conv_static_taps, w.value_conv_static_taps, b);
        } else {
            conv_key_value<false>(span, index, w.key_conv, w.value_conv, b);
        }
        if (span.segments.data != nullptr) {
            segmented_attention<kGlobal>(w, visit, span, b);
        } else {
            lane_attention<kGlobal>(w, visit, span, b);
        }
        Variant::project_output(w.projection, b.attention, b.projected, stream);
        if (lora != nullptr) {
            lora_apply({{&lora->output, &b.projected, b.attention}}, span.adapters);
        }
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
        ExpertLoraCall expert_lora;
        const bool expert_adapted =
            lora != nullptr && (lora->gate_up.present() || lora->down.present());
        if (expert_adapted) {
            expert_lora = ExpertLoraCall{.gate_up = &lora->gate_up,
                                         .down    = &lora->down,
                                         .slots   = span.adapters,
                                         .rank    = model.lora->rank};
        }
        auto* const counts = static_cast<std::uint32_t*>(route_counts.data) +
                             (static_cast<std::size_t>(span.route_phase) * kVisits<Text> +
                              static_cast<std::size_t>(index)) *
                                 static_cast<std::size_t>(Text::experts);
        Variant::post_mixer(w.post_mixer, b.mlp_in, b.moe, expert_adapted ? &expert_lora : nullptr,
                            counts, workspace, stream);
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

    // A visit's attention over the lane caches: writes the span's K/V into its ring or pages.
    template <bool kGlobal, class Layer>
    void lane_attention(const Layer& w, const Visit& visit, const SpanControl& span,
                        SpanBuffers& b) {
        cudaStream_t stream      = device.stream;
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
    }

    // A branch pass's attention: the packed branches read the lane's ring or pages below the
    // committed frontier and their own private K/V; the lane state is never written.
    template <bool kGlobal, class Layer>
    void segmented_attention(const Layer& w, const Visit& visit, const SpanControl& span,
                             SpanBuffers& b) {
        auto scope                              = workspace.scope();
        const ops::RelativeSegmentedState state = [&]() -> ops::RelativeSegmentedState {
            if constexpr (kGlobal) {
                return global_view(visit.global_slot);
            } else {
                return rings->layer_view(visit.sliding_slot);
            }
        }();
        const ops::RelativeSegmentedPass pass{.segments = span.segments,
                                              .selector = span.selectors,
                                              .frontier = span.segment_frontier};
        const ops::RelativeSegmentedKV own =
            ops::allocate_relative_segmented_kv(workspace, state, span.width);
        ops::relative_attention_segmented_prologue(
            b.q, b.k_conv, b.v_conv, b.r, w.geometry.query_clip_scale,
            w.geometry.relative_clip_scale, pass, state, own, device.stream);
        ops::relative_attention_segmented(b.q, b.r, w.geometry.relative_profile, b.sink, b.gate,
                                          pass, state, own, workspace, b.attention, device.stream);
    }
};

} // namespace ninfer::targets::inkling2::detail
