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
#include "ninfer/ops/block_dynamic_conv.h"
#include "ninfer/ops/candidate_path.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/kv_cache_append_prefix.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/prepare_ragged_prefix.h"
#include "ninfer/ops/qk_rmsnorm_rope.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/softcap.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/swa.h"
#include "ninfer/ops/token_logprobs.h"
#include "runtime/branch_pack/branch_pack.h"
#include "runtime/contract/logprob_rows.h"
#include "runtime/decision/plan.h"
#include "runtime/generation/speculative_stats.h"
#include "runtime/lora/bank.h"
#include "runtime/lora/slot_residency.h"
#include "targets/muse_glimmer/impl/runtime/continuation_image.h"
#include "targets/muse_glimmer/impl/runtime/layout.h"
#include "targets/muse_glimmer/impl/vision/session.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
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
// The same for a DFlash-2 round graph (drafter, context append and verify).
inline constexpr std::size_t kRoundGraphAllowanceBytes = std::size_t{16} << 20;
// What a pool's switched LoRA side adds to each executable of either kind.
inline constexpr std::size_t kLoraGraphAllowanceBytes = std::size_t{8} << 20;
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
    std::size_t request_transient_bytes  = 0;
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
    image::MediaIdentity media;
    std::int32_t adapter = -1; // pool index, -1: the base weights
    // A decision's packing and readout (decision_impl.h); null for generation.
    std::shared_ptr<const runtime::decision::DecisionPlan> decision;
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
    std::vector<VisionBatch> vision;
    std::int32_t adapter = -1;
    std::shared_ptr<const runtime::decision::DecisionPlan> decision;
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
    plan->persistent_bytes =
        plan_persistent<Text, typename Variant::AssistantConfig>(inputs, page_groups).bytes;
    plan->workspace_bytes = workspace_bytes<Variant>(inputs);
    const std::size_t per_graph =
        (inputs.features.assistant ? kRoundGraphAllowanceBytes : kGraphExecutableAllowanceBytes) +
        (inputs.lora.slots != 0 ? kLoraGraphAllowanceBytes : 0U);
    plan->graph_allowance_bytes =
        inputs.use_cuda_graph
            ? per_graph * inputs.max_concurrency * decode_graph_frontiers(inputs.capacity).size()
            : 0;
    if (inputs.features.vision && !inputs.features.dynamic_vision) {
        plan->request_transient_bytes = vision_output_bytes<Variant>;
        plan->workspace_bytes =
            std::max(plan->workspace_bytes, VisionEncoder<Variant>::workspace_bytes());
    }
    plan->device_reservation_bytes = plan->persistent_bytes + plan->workspace_bytes +
                                     plan->graph_allowance_bytes + plan->request_transient_bytes;
    if (inputs.features.dynamic_vision) {
        plan->device_reservation_bytes += PagedKVTailBacking::padding(
            plan->persistent_bytes, PagedKVTailBacking::allocation_granularity());
    }
    return plan;
}

// One captured decode round for B rows whose largest frontier is at most `max_frontier`. The
// attention Ops choose their split-KV schedule (grid and combine pass) from the envelope, so
// profiles differ in topology and each keeps its own executable.
// With an adapter pool the LoRA leaves are captured as the on side of the definition's switch
// and `adapters` is the executable's switch position.
// A Deferred Program captures a profile on its first round; `eager` marks one whose capture
// failed, which runs its rounds eagerly over the same envelope until the next Program.
struct DecodeGraphProfile {
    std::uint32_t max_frontier = 0;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool adapters = false;
    bool eager    = false;
};

// The profiles of one batch size.
struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    // What every profile's round leaves for scoring, recorded at the first capture (layout.h
    // RoundReadout); `captured` says whether one has happened.
    RoundReadout readout;
    bool captured = false;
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

// The lane's columns of its latest DFlash-2 round that no round or flush has committed yet: their
// sliding-layer K/V and target taps sit in pending row `row` at positions [base, base + count).
// `count` (the accepted tokens) is known once the round resolves.
struct DraftPending {
    bool valid             = false;
    std::int32_t row       = 0;
    std::uint32_t base     = 0;
    std::uint32_t count    = 0;
    std::uint32_t drafts   = 0; // drafts the round verified (V - 1)
    std::uint32_t licensed = 0;
};

// A decision in progress on its lane (decision_impl.h): the prompt, its plan, the outcome so far
// and the cursors of its units. `branch_rows` is the Vision output row of each distinct question
// image once they are encoded.
struct DecisionRun {
    DecisionPrompt prompt;
    std::shared_ptr<const runtime::decision::DecisionPlan> plan;
    DecisionOutcome outcome;
    std::uint32_t state_cursor = 0;
    std::size_t next_pass      = 0;
    std::size_t next_long      = 0;
    std::uint32_t long_cursor  = 0;
    std::uint32_t long_keys    = 0;
    std::vector<std::uint32_t> branch_rows;
    bool complete = false;
};

// One lane: its model continuation (KV pages, frontiers, ledger, turn checkpoint) and the request
// it serves. The lane's rings live in the Program's persistent region at the lane index.
struct LaneState {
    Lifecycle lifecycle = Lifecycle::Empty;
    std::optional<PagedKVAllocation> kv;
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    image::MediaIdentity media;
    std::optional<VisionSession> vision;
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

    DraftPending draft;
    SpeculativeStats speculative;
    // Pool index of the adapter the lane executes or retains state under; -1 for the base weights.
    std::int32_t adapter = -1;

    std::optional<DecisionRun> decision;
    // The retained state is a decision state prefix (its ledger, no sampled token, no checkpoint)
    // of the prompt-cache partition `decision_partition`; only a decision continues it.
    bool decision_state = false;
    std::string decision_partition;
};

// The per-lane synchronization of continuation transfers.
struct LaneEvents {
    CudaEvent checkpoint_ring;
    CudaEvent export_fence;
};

// How a span's Text layers treat the adapter bank. Off runs the base leaves; On runs the corrected
// leaves, whose rows with a negative selector stay bit-identical to the base; Switched (capture of
// a decode graph with a pool) records the base leaves as the off side and the corrected leaves as
// the on side of the graph's switch, which the host flips by whether any row selects an adapter.
enum class LoraMode : std::uint8_t { Off, On, Switched };

struct ImageRowRun {
    std::int32_t column = 0;
    std::int32_t row    = 0;
    std::int32_t count  = 0;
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

    // A DFlash-2 verify span: each row's live column count V [B] (empty: all W), and its sliding
    // layers write their K/V to the pending rows instead of committing them to the rings.
    Tensor valid_columns;
    bool deferred_commit = false;
    // Assistant taps: the residual after each tap layer of columns [tap_first, tap_first +
    // tap_columns) is copied into tap_dst (BF16 [taps * hidden, tap_columns]). A prefill span
    // leaves tap_dst empty, takes its own and appends the taps to the lane's assistant context,
    // context_counts (I32 [1]) holding tap_columns.
    Tensor tap_dst;
    std::int32_t tap_first   = 0;
    std::int32_t tap_columns = 0;
    Tensor context_counts;
    const VisionSession* vision = nullptr; // eager prefill only
    // LoRA: the mode, the bank slot of every row (I32 [B]; [1] for a prefill span) and a prefill
    // lane's adapter, which narrows the corrections to the sites and rank it trained.
    LoraMode lora = LoraMode::Off;
    Tensor adapters;
    const runtime::lora::PoolEntry* occupant = nullptr;
    // A decision branch pass: the segment table (I32 [2,S]) of its W columns, each segment
    // continuing the lane's `segment_prefix` committed positions on its own. Its attention reads
    // the rings and pages without writing them.
    Tensor segments;
    std::int32_t segment_prefix = 0;
    // Question-image rows: each run copies `count` rows of `image_source` (BF16 [hidden, rows])
    // from `row` on over the embeddings of columns [column, column + count).
    std::span<const ImageRowRun> image_runs;
    DeviceSpan image_source;
};

// Qualification hook (tests and parity tools): receives every layer's output residual (BF16
// [hidden, W*B]) and each readout's final softcapped logits (FP32 [vocab_rows, R]) as
// stream-ordered device views, during eager spans only. Serving leaves it unset.
class SpanObserver {
public:
    virtual ~SpanObserver()                                      = default;
    virtual void layer_output(int layer, const Tensor& residual) = 0;
    virtual void readout(const Tensor& logits)                   = 0;

    // The final-norm readouts (BF16 [hidden, R]) a decision span feeds its pointer head: column c
    // is position positions[c] of the sequence state + branch windows[c].
    virtual void decision_readout(std::span<const std::int32_t> /*windows*/,
                                  std::span<const std::int32_t> /*positions*/,
                                  const Tensor& /*normed*/) {}

    // With every_position(), every column of a decision or embedding span through the final
    // norm (BF16 [hidden, W]): column c is position positions[c] of the sequence state + branch
    // windows[c], window -1 for a state column.
    [[nodiscard]] virtual bool every_position() const { return false; }

    virtual void decision_hidden(std::span<const std::int32_t> /*windows*/,
                                 std::span<const std::int32_t> /*positions*/,
                                 const Tensor& /*normed*/) {}
};

// The sizes of a Program's pinned host staging, fixed by its plan (ProgramImpl::host_sizes).
struct ProgramHostSizes {
    std::size_t prefill    = 0;
    std::size_t logprob    = 0;
    std::size_t decision   = 0; // zero without a decision head
    std::size_t embedding  = 0; // zero without an embedding head
    std::size_t checkpoint = 0; // one lane's turn checkpoint
    std::uint32_t lanes    = 0;
    bool assistant         = false;

    bool operator==(const ProgramHostSizes&) const = default;
};

// The pinned host staging a Program borrows (runtime.h ProgramHost). A Program reinitializes the
// frames it reads before their first use, and a lane's checkpoint is valid only once that lane
// captured it, so nothing a previous Program left behind is ever read.
template <class Variant>
struct ProgramHostImpl {
    explicit ProgramHostImpl(const ProgramHostSizes& sizes_in)
        : sizes(sizes_in), ingress(sizeof(DecodeIngress)), prefill(sizes.prefill),
          egress(sizeof(std::int32_t) * (kRoundCells + kMaximumConcurrency)),
          logprob(sizes.logprob) {
        if (sizes.decision != 0) { decision.emplace(sizes.decision); }
        if (sizes.embedding != 0) { embedding.emplace(sizes.embedding); }
        if (sizes.assistant) { flush.emplace(sizeof(DecodeIngress)); }
        checkpoint.reserve(sizes.lanes);
        for (std::uint32_t lane = 0; lane < sizes.lanes; ++lane) {
            checkpoint.emplace_back(sizes.checkpoint);
        }
    }

    const ProgramHostSizes sizes;
    PinnedHostBuffer ingress;
    PinnedHostBuffer prefill;
    PinnedHostBuffer egress;
    PinnedHostBuffer logprob;
    std::optional<PinnedHostBuffer> decision;
    std::optional<PinnedHostBuffer> embedding;
    std::optional<PinnedHostBuffer> flush;
    std::vector<PinnedHostBuffer> checkpoint;
    PinnedTransferBuffer continuation{kContinuationTransferBytes};
    PinnedTransferBuffer exports{kContinuationTransferBytes};
    // The device memory each decode graph executable took when the startup Program captured it,
    // by executable (batch-major, then profile). A later Program with deferred graphs sets that
    // much aside for each.
    std::vector<std::size_t> graph_bytes;
};

template <class Variant>
class ProgramImpl {
public:
    using Text      = typename Variant::TextConfig;
    using Assistant = typename Variant::AssistantConfig;
    using Model     = typename Variant::ModelView;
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

    // `host` is the staging of an earlier Program of the same plan, or null: the Program then
    // allocates its own, which take_staging hands to the caller. A Deferred Program captures no
    // decode graph here (GraphCapture).
    ProgramImpl(const Model& model_in, const SequencePlanImpl<Variant>& plan,
                DeviceContext& device_in, std::string_view model_id_in,
                std::string_view weights_id_in, std::span<const std::uint8_t> fingerprint_in,
                ProgramHostImpl<Variant>* host         = nullptr,
                runtime::GraphCapture graph_capture_in = runtime::GraphCapture::Eager)
        : model(model_in), device(device_in), model_id(model_id_in), weights_id(weights_id_in),
          artifact_fingerprint(fingerprint_in.begin(), fingerprint_in.end()), inputs(plan.inputs),
          capacity(plan.inputs.capacity), kv_capacity(plan.kv_capacity),
          max_concurrency(plan.inputs.max_concurrency), prefill_chunk(plan.inputs.prefill_chunk),
          codec(plan.inputs.codec),
          layout(plan_persistent<Text, Assistant>(plan.inputs, plan.page_groups)),
          owned_host(host != nullptr ? nullptr
                                     : std::make_unique<ProgramHostImpl<Variant>>(
                                           host_sizes(plan.inputs, layout))),
          staging(host != nullptr ? *host : *owned_host),
          lease_layout(
              vision_lease_layout<Variant>(model.pinned_vision ? model.pinned_vision->size() : 0)),
          tail(layout.bytes, layout.pool, lease_layout.bytes, pages_for_tokens(capacity)),
          persistent(tail.persistent_arena(layout.bytes)), workspace(plan.workspace_bytes),
          graph_allowance_bytes(plan.graph_allowance_bytes), graph_capture(graph_capture_in),
          ingress_host(staging.ingress), prefill_host(staging.prefill), egress_host(staging.egress),
          logprob_host(staging.logprob), decision_host(staging.decision),
          embedding_host(staging.embedding), checkpoint_host(staging.checkpoint),
          continuation_transfer(staging.continuation), export_transfer(staging.exports),
          flush_host(staging.flush) {
        if (!(staging.sizes == host_sizes(plan.inputs, layout))) {
            throw std::logic_error("Muse Glimmer host staging was sized for another plan");
        }
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        rings.emplace(backing, layout.rings);
        pool.emplace(backing, layout.pool);
        if (inputs.features.dynamic_vision) {
            pool->configure_tail(tail.tail_pages());
            leased_weights = model.bind_vision(lease_layout.weights.bind(tail.alias()));
            encoder_work.emplace(lease_layout.scratch.bind(tail.alias()));
        }
        token_counts   = layout.token_counts.bind(backing);
        prefill_io     = layout.prefill_io.bind(backing);
        ingress_device = layout.decode_ingress.bind(backing);
        logprob_records =
            static_cast<ops::LogprobRecord*>(layout.logprob_records.bind(backing).data);
        if (layout.assistant) {
            if (!model.assistant) {
                throw std::invalid_argument("the DFlash-2 Program needs the assistant weights");
            }
            assistant_rings.emplace(backing, layout.assistant->rings);
            pending_kv       = layout.assistant->pending_kv.bind(backing);
            pending_features = layout.assistant->pending_features.bind(backing);
            flush_device     = layout.assistant->flush_ingress.bind(backing);
            flush            = static_cast<DecodeIngress*>(flush_host->data());
            *flush = DecodeIngress{};
        }
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        ingress  = static_cast<DecodeIngress*>(ingress_host.data());
        *ingress = DecodeIngress{};
        ingress->commit_counts.fill(1);
        ingress->block_columns.fill(Assistant::block_size);
        egress           = static_cast<std::int32_t*>(egress_host.data());
        egress_counts    = egress + kRoundCells;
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
        decision_key = image::decision_state_compatibility_key(continuation_key);
        if (layout.decision_keys) { decision_keys = layout.decision_keys->bind(backing); }
        device.synchronize();
        if (inputs.use_cuda_graph) {
            if (graph_capture == runtime::GraphCapture::Eager) {
                prepare_decode_graphs();
            } else {
                plan_deferred_graphs();
            }
        }
    }

    // The staging sizes `inputs` and its persistent layout fix.
    [[nodiscard]] static ProgramHostSizes host_sizes(const PlanInputs& inputs,
                                                     const PersistentLayout<Text>& layout) {
        ProgramHostSizes sizes;
        sizes.prefill = layout.prefill_io.region.bytes;
        sizes.logprob = layout.logprob_records.bytes;
        if (layout.decision_keys) {
            sizes.decision = sizeof(float) *
                             std::max<std::size_t>(inputs.prefill_chunk, kMaximumDecisionOptions);
        }
        if (inputs.lora.embedding_head_dim != 0) {
            sizes.embedding = sizeof(float) * inputs.lora.embedding_head_dim *
                              static_cast<std::size_t>(embedding_readouts(inputs.prefill_chunk));
        }
        sizes.assistant  = layout.assistant.has_value();
        sizes.lanes      = inputs.max_concurrency;
        sizes.checkpoint = target_state_bytes(Geometry::window_rows) +
                           (sizes.assistant ? assistant_state_bytes(Geometry::window_rows) : 0U);
        return sizes;
    }

    // The staging this Program allocated for want of a caller's; null when it borrows one.
    [[nodiscard]] std::unique_ptr<ProgramHostImpl<Variant>> take_staging() noexcept {
        return std::move(owned_host);
    }

    // Columns of one decode round per row (layout.h round_width).
    [[nodiscard]] std::int32_t round_columns() const noexcept { return round_width(inputs); }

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
        if (prompt.has_media() && !inputs.features.vision) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        for (const TokenId id : prompt.token_ids) {
            if (id < 0 || id >= Text::vocab_rows) {
                throw std::invalid_argument("prompt contains a token outside the model vocabulary");
            }
        }
        require_pool_adapter(options.adapter);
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
        if (base->reusable) { base->media = image::media_identity(prompt); }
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
        plan->adapter                            = base.adapter;
        const LaneState& state                   = lanes[lane];
        const std::span<const TokenId> tokens(prompt.token_ids);
        // Retained state encodes the weights of the adapter that produced it; no other adapter
        // continues it.
        if (base.reusable && state.retained && state.kv && !state.decision_state &&
            state.adapter == base.adapter) {
            const auto& media = base.media;
            if (image::continues(tokens, state.ledger, state.execution_frontier, media,
                                 state.media)) {
                plan->reuse      = PrefixReusePath::AppendAtFrontier;
                plan->reuse_base = state.execution_frontier;
            } else if (state.checkpoint.valid &&
                       image::continues(tokens, state.ledger, state.checkpoint.frontier, media,
                                        state.media)) {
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
        plan->summary.reusable_prompt_tokens  = plan->reuse_base;
        plan->vision                          = plan_vision<Variant>(prompt, plan->reuse_base);
        if (!plan->vision.empty()) {
            if (encoder_work) {
                plan->summary.kv_tail_pages = tail.tail_pages();
            } else {
                plan->summary.transient_bytes     = vision_output_bytes<Variant>;
                plan->summary.transient_alignment = 256;
            }
        }
        plan->summary.admission.main_kv_pages =
            plan->kv_page_entitlement + plan->summary.kv_tail_pages;
        plan->summary.service_work_quanta = service_work(plan->summary, plan->reuse_base) +
                                            plan->capture_frontiers.size() + plan->vision.size();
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

    [[nodiscard]] runtime::PrefillStepResult
    start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, Plan&& plan_in,
                       runtime::TransientRegion transient) {
        require_lane(lane);
        if (plan_in.impl_ == nullptr) { throw std::invalid_argument("request plan is empty"); }
        RequestPlanImpl<Variant>& plan       = *plan_in.impl_;
        LaneState& state                     = lanes[lane];
        if (running(state)) { throw std::logic_error("staged prefill requires a free lane"); }
        const auto prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
        if (prompt_tokens != plan.summary.prompt_tokens) {
            throw std::invalid_argument("request plan does not describe the prepared prompt");
        }
        const auto started = Clock::now();
        state.timings      = {};
        try {
            if (plan.reuse == PrefixReusePath::FullReset) {
                state.kv.reset();
                state.checkpoint = {};
            }
            // Acquire before reserving or growing the prompt allocation. No new KV mapping can
            // then consume or invalidate the encoder tail until its final scatter completes.
            if (plan.summary.kv_tail_pages) {
                auto& vision      = state.vision.emplace();
                const auto upload = Clock::now();
                vision.lease      = std::make_unique<runtime::VisionLease>(
                    *pool, *model.pinned_vision, lease_layout.weights.bind(tail.alias()),
                    device.stream);
                if (vision.lease->uploaded()) {
                    device.synchronize();
                    state.timings.vision_upload_seconds =
                        std::chrono::duration<double>(Clock::now() - upload).count();
                }
                vision.output = lease_layout.output.bind(tail.alias());
            } else if (plan.summary.transient_bytes) {
                if (!transient || transient.size < plan.summary.transient_bytes) {
                    throw std::invalid_argument("Muse Glimmer Vision needs a feature buffer");
                }
                state.vision.emplace().output = {transient.data, transient.size};
            }
            if (plan.reuse == PrefixReusePath::FullReset) {
                state.kv.emplace(pool->reserve(plan.kv_page_entitlement));
                state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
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
                    buffer_to_lane(lane, plan.reuse_base, checkpoint_host[lane].data(),
                                   device.stream);
                }
                state.kv->trim_tokens(plan.reuse_base);
                state.kv->set_page_entitlement(
                    std::max(state.kv->mapped_page_count(), plan.kv_page_entitlement));
                state.checkpoint = {};
            }
            state.retained       = false;
            state.decision_state = false;
            state.decision_partition.clear();
            if (plan.adapter >= 0) { (void)lora_residency.slot_of(plan.adapter); } // resident
            state.adapter = plan.adapter;
            state.kv->materialize_tokens(prompt_tokens, device.stream);
            install_sampling(lane, plan.sampling);
            state.logprobs = plan.logprobs;
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.media = plan.reusable ? image::media_identity(prompt) : image::MediaIdentity{};
            if (state.vision) {
                state.vision->batches = std::move(plan.vision);
            } else {
                prompt.media.clear();
            }
            state.kv_page_ceiling    = plan.kv_page_ceiling;
            state.pending            = PendingKind::None;
            state.prompt_tokens      = prompt_tokens;
            state.reuse_base         = plan.reuse_base;
            state.reuse              = plan.reuse;
            state.reusable           = plan.reusable;
            state.capture_frontiers  = std::move(plan.capture_frontiers);
            state.captured.clear();
            state.draft       = {};
            state.speculative = runtime::initial_speculative_stats(
                inputs.features.assistant ? SpeculativeBackend::DFlash : SpeculativeBackend::None,
                inputs.features.assistant_draft_tokens);
            state.cursor = plan.reuse_base;
            state.prompt.emplace(std::move(prompt));
            state.lifecycle = Lifecycle::Prefilling;
            state.timings.prefill_seconds =
                std::chrono::duration<double>(Clock::now() - started).count() -
                state.timings.vision_upload_seconds;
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
            if (lanes[lane].decision) { return advance_decision(lane); }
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
        if (inputs.features.assistant) { return decode_round(batch_lanes, budgets); }
        const auto start = Clock::now();
        try {
            round_adapters = false;
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                const std::uint32_t lane = batch_lanes[row];
                LaneState& state         = lanes[lane];
                const auto frontier      = static_cast<std::int32_t>(state.execution_frontier);
                ingress->adapters[row]   = adapter_slot(state.adapter);
                round_adapters           = round_adapters || state.adapter >= 0;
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
            const RoundReadout& view = enqueue_decode(rows, max_visible - 1U);
            const std::span<const ops::LogprobRecord> logprobs = score_round(batch_lanes, view);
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
            const std::uint32_t licensed = inputs.features.assistant ? state.draft.licensed : 1U;
            if (accepted[row] == 0 || accepted[row] > licensed) {
                throw std::logic_error("a round commits between one and its licensed tokens");
            }
            resolve_pending(lane, terminal[row] != 0, accepted[row]);
        }
    }

    // A DFlash-2 decode round over a validated decode-ready batch (decode_batch).
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_round(std::span<const std::uint32_t> batch_lanes,
                 std::span<const runtime::RoundBudget> budgets) {
        const auto rows          = static_cast<std::int32_t>(batch_lanes.size());
        const std::int32_t width = round_columns();
        const auto start         = Clock::now();
        try {
            // A pending round of a lane outside this batch commits now: this round overwrites
            // the pending rows.
            std::array<std::uint32_t, kMaximumConcurrency> stale{};
            std::size_t stale_count = 0;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                if (lanes[lane].draft.valid &&
                    std::find(batch_lanes.begin(), batch_lanes.end(), lane) == batch_lanes.end()) {
                    stale[stale_count++] = lane;
                }
            }
            flush_drafts(std::span<const std::uint32_t>(stale.data(), stale_count));

            ingress->commit_lanes.fill(0);
            ingress->pending_counts.fill(0);
            std::uint32_t max_frontier = 0;
            round_adapters             = false;
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                const std::uint32_t lane    = batch_lanes[row];
                LaneState& state            = lanes[lane];
                ingress->adapters[row]      = adapter_slot(state.adapter);
                round_adapters              = round_adapters || state.adapter >= 0;
                const std::uint32_t at      = state.execution_frontier;
                const auto entitled         = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    capacity, static_cast<std::uint64_t>(state.kv->page_entitlement()) *
                                  static_cast<std::uint64_t>(kPagedKVPageSize)));
                const std::uint32_t live    = std::min({static_cast<std::uint32_t>(width),
                                                        budgets[row].generated_tokens_remaining,
                                                        capacity - at, entitled - at});
                const auto frontier         = static_cast<std::int32_t>(at);
                const auto v                = static_cast<std::int32_t>(live);
                ingress->tokens[row]        = state.ledger.back();
                ingress->positions[row]     = frontier;
                ingress->selectors[row]     = static_cast<std::int32_t>(lane);
                ingress->sampling[row]      = state.sampling;
                ingress->valid_columns[row] = v;
                ingress->draft_extents[row] = v - 1;
                for (std::int32_t i = 0; i < width; ++i) {
                    ingress->verify_positions[static_cast<std::size_t>(i + width * row)] =
                        frontier + std::min(i, v - 1);
                }
                const DraftPending& d = state.draft;
                if (d.valid) {
                    if (d.count == 0 || d.base + d.count != at) {
                        throw std::logic_error("a DFlash-2 lane's pending round is unresolved");
                    }
                    const auto pending               = static_cast<std::size_t>(d.row);
                    ingress->feature_rows[row]       = d.row;
                    ingress->context_starts[row]     = static_cast<std::int32_t>(d.base);
                    ingress->context_ends[row]       = frontier;
                    ingress->commit_lanes[pending]   = static_cast<std::int32_t>(lane);
                    ingress->pending_counts[pending] = static_cast<std::int32_t>(d.count);
                    for (std::int32_t i = 0; i < width; ++i) {
                        ingress->commit_positions[static_cast<std::size_t>(i + width * d.row)] =
                            static_cast<std::int32_t>(d.base) + i;
                    }
                } else {
                    ingress->feature_rows[row]   = 0;
                    ingress->context_starts[row] = frontier;
                    ingress->context_ends[row]   = frontier;
                }
                state.kv->materialize_tokens(at + live, device.stream);
                order_decode_after_checkpoint(state, lane);
                max_frontier = std::max(max_frontier, at);
            }
            CUDA_CHECK(cudaMemcpyAsync(ingress_device.data, ingress, sizeof(DecodeIngress),
                                       cudaMemcpyHostToDevice, device.stream));
            const RoundReadout& view                           = enqueue_decode(rows, max_frontier);
            const std::span<const ops::LogprobRecord> logprobs = score_round(batch_lanes, view);
            device.synchronize();
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                LaneState& state         = lanes[batch_lanes[row]];
                const std::int32_t count = egress_counts[row];
                const std::int32_t live  = ingress->valid_columns[row];
                if (count < 1 || count > live) {
                    throw RoundFault("a DFlash-2 round licensed " + std::to_string(count) +
                                     " tokens of " + std::to_string(live) + " columns");
                }
                const std::span<const TokenId> licensed(egress +
                                                            row * static_cast<std::size_t>(width),
                                                        static_cast<std::size_t>(count));
                for (const TokenId token : licensed) { validate_token(token); }
                state.pending_base = state.execution_frontier;
                state.lifecycle    = Lifecycle::Pending;
                state.pending      = PendingKind::Ordinary;
                state.timings.decode_seconds += seconds;
                state.ledger.insert(state.ledger.end(), licensed.begin(), licensed.end());
                state.draft = DraftPending{.valid    = true,
                                           .row      = static_cast<std::int32_t>(row),
                                           .base     = state.execution_frontier,
                                           .count    = 0,
                                           .drafts   = static_cast<std::uint32_t>(live - 1),
                                           .licensed = static_cast<std::uint32_t>(count)};
            }
            return runtime::BatchedGeneratedRound{
                .tokens     = std::span<const TokenId>(egress, batch_lanes.size() *
                                                                   static_cast<std::size_t>(width)),
                .row_counts = std::span<const std::int32_t>(egress_counts, batch_lanes.size()),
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
        // A DFlash-2 round also wants its K drafts' pages; short of them it verifies fewer.
        const auto round_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(state.execution_frontier) +
                                                  static_cast<std::uint64_t>(round_columns())));
        const std::uint32_t wanted =
            std::max(required, std::min(pages_for_tokens(round_tokens), state.kv_page_ceiling));
        if (wanted <= current) { return true; }
        if (required > state.kv_page_ceiling) { return required <= current; }
        const std::uint32_t chunked = std::min(capacity, round_tokens + kDecodeGrowthChunkTokens);
        for (const std::uint32_t tokens : {chunked, round_tokens, required_tokens}) {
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
        return required <= current;
    }

    // ------------------------------------------------------------------- adapter residency

    void require_pool_adapter(std::int32_t adapter) const {
        if (adapter < 0) { return; }
        if (!model.lora || static_cast<std::uint32_t>(adapter) >= model.lora->pool_size) {
            throw std::invalid_argument("selected LoRA adapter is outside the pool");
        }
    }

    // Stages `adapter` over an empty or the least recently used slot no running lane pins.
    // Retained lanes holding the displaced adapter go out through `release_retained`, which
    // publishes them; any other lane still naming it forgets it. False when every slot is pinned.
    [[nodiscard]] bool
    ensure_adapter_resident(std::int32_t adapter,
                            const std::function<void(std::uint32_t)>& release_retained,
                            runtime::lora::Replacement* replacement) {
        if (adapter < 0) { return true; }
        require_pool_adapter(adapter);
        return lora_residency.ensure_resident(
            adapter, *model.lora->bank, device,
            [this](std::int32_t occupant) { return adapter_running(occupant); },
            [&](std::int32_t evicted) {
                for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                    if (lanes[lane].adapter == evicted && lanes[lane].retained) {
                        release_retained(lane);
                    }
                }
                for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                    if (lanes[lane].adapter == evicted) { lanes[lane].adapter = -1; }
                }
            },
            replacement);
    }

    [[nodiscard]] std::vector<runtime::lora::SlotState> lora_slot_states() const {
        return lora_residency.states(
            [this](std::int32_t occupant) { return adapter_running(occupant); });
    }

    [[nodiscard]] std::string adapter_scope(std::int32_t adapter) const {
        if (adapter < 0) { return "base"; }
        require_pool_adapter(adapter);
        return runtime::lora::adapter_scope(model.lora->fingerprints, adapter);
    }

    [[nodiscard]] std::int32_t retained_lane_adapter(std::uint32_t lane) const noexcept {
        return lane < max_concurrency && lanes[lane].retained ? lanes[lane].adapter : -1;
    }

    // Whether a running lane executes against `adapter`, which pins its slot. A lane that only
    // retains state does not; ensure_adapter_resident releases it instead.
    [[nodiscard]] bool adapter_running(std::int32_t adapter) const noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (lanes[lane].adapter == adapter && running(lanes[lane])) { return true; }
        }
        return false;
    }

    // The bank slot `adapter` occupies, -1 for the base weights.
    [[nodiscard]] std::int32_t adapter_slot(std::int32_t adapter) const {
        return adapter < 0 ? -1 : lora_residency.slot_of(adapter);
    }

    // The content fingerprint of `adapter`, all zero for the base weights.
    [[nodiscard]] image::AdapterFingerprint adapter_fingerprint(std::int32_t adapter) const {
        if (adapter < 0) { return {}; }
        require_pool_adapter(adapter);
        return model.lora->fingerprints[static_cast<std::size_t>(adapter)];
    }

    // The pool adapter of `fingerprint` (-1 for all zero); throws when the pool lacks it.
    [[nodiscard]] std::int32_t adapter_of(const image::AdapterFingerprint& fingerprint) const {
        if (fingerprint == image::AdapterFingerprint{}) { return -1; }
        if (!model.lora) {
            throw std::invalid_argument("continuation names a LoRA adapter but no pool is loaded");
        }
        const auto& fingerprints = model.lora->fingerprints;
        const auto found         = std::find(fingerprints.begin(), fingerprints.end(), fingerprint);
        if (found == fingerprints.end()) {
            throw std::invalid_argument("continuation names a LoRA adapter outside the pool");
        }
        return static_cast<std::int32_t>(found - fingerprints.begin());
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
        const auto media    = image::media_identity(prompt);
        const auto frontier = static_cast<std::uint32_t>(candidate.frontier_tokens);
        const auto boundary = static_cast<std::uint32_t>(candidate.boundary_tokens);
        if (frontier < tokens.size() &&
            image::prefix_digest(tokens, frontier, media) == candidate.frontier_prefix_digest) {
            return frontier;
        }
        if (boundary != 0 && boundary < tokens.size() &&
            image::prefix_digest(tokens, boundary, media) == candidate.boundary_prefix_digest) {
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
            *divergence = image::common_prefix(prompt.token_ids, facts.ledger,
                                               image::media_identity(prompt), facts.media);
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
        out->lane =
            lane_segment(candidate, image::kLaneSegment, image::kAssistantLaneSegment, frontier);
        if (boundary) {
            out->checkpoint = lane_segment(candidate, image::kCheckpointSegment,
                                           image::kAssistantCheckpointSegment, *boundary);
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
            // The image's state encodes its producer's weights: it restores only into a request
            // of that same adapter. An adapter lane's slot was made resident at admission.
            if (facts.adapter != adapter_fingerprint(adapter) ||
                (adapter >= 0 && lora_residency.slot_of(adapter) < 0)) {
                return Failure::MetadataMismatch;
            }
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
            throw std::invalid_argument("lane holds a decision state, not a chat session");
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
        // Resolved by content, so an adapter that moved in the pool still matches and another
        // adapter at its old position cannot.
        const std::int32_t adapter                         = adapter_of(facts.adapter);
        const std::shared_ptr<DecodedContinuation> decoded = decode_continuation(restored);
        const std::uint32_t pages                          = pages_for_tokens(facts.frontier);
        if (!kv_reservation_fits(pages, 0)) {
            throw std::invalid_argument(
                "session snapshot does not fit the free KV capacity; evict other sessions first");
        }
        if (!ensure_adapter_resident(adapter, release_retained, nullptr)) {
            throw std::invalid_argument("every LoRA slot is held by a running request, so this "
                                        "snapshot's adapter cannot be made resident; retry later");
        }
        if (lanes[lane].retained || lanes[lane].kv) {
            throw std::logic_error("cannot restore into a lane holding a retained session");
        }
        const auto tokens = static_cast<std::uint32_t>(facts.ledger.size());
        try {
            install_image(lane, std::move(facts), *decoded, pages, adapter);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
        return tokens;
    }

    // -------------------------------------------------------------------------- decisions
    // Defined in decision_impl.h.

    [[nodiscard]] BasePlan plan_decision_base(const DecisionPrompt& prompt,
                                              const runtime::ResolvedDecisionOptions& options);
    [[nodiscard]] Plan plan_decision_for_lane(std::uint32_t lane, const DecisionPrompt& prompt,
                                              const BasePlan& base_plan,
                                              std::span<const std::uint32_t> capture_depths);
    [[nodiscard]] runtime::PrefillStepResult
    start_decision_lane(std::uint32_t lane, DecisionPrompt&& prompt, Plan&& plan_in,
                        runtime::TransientRegion transient);
    [[nodiscard]] DecisionOutcome take_decision_lane(std::uint32_t lane);

    [[nodiscard]] bool retained_lane_holds_decision(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) && lanes[lane].decision_state;
    }

    [[nodiscard]] std::optional<std::string> decision_state_alias(const DecisionPrompt& prompt,
                                                                  std::uint32_t depth) const;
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
        for (std::uint32_t batch = 1; batch <= max_concurrency && inputs.use_cuda_graph; ++batch) {
            for (const DecodeGraphProfile& profile : graphs[batch - 1].profiles) {
                out.cuda_graphs_pending += profile.eager || profile.executable.ready() ? 0U : 1U;
            }
        }
        out.kv_payload_bytes = layout.pool.payload_bytes() + layout.rings.payload_bytes() +
                               (layout.assistant ? layout.assistant->rings.payload_bytes() : 0U);
        out.text_kv_bytes              = layout.pool.payload_bytes();
        out.dflash_kv_bytes = layout.assistant ? layout.assistant->rings.payload_bytes() : 0U;
        // The adapter bank lives in a package-owned arena outside `weights`; zero without a pool.
        out.lora_bank_bytes =
            model.lora ? static_cast<std::size_t>(model.lora->device_bytes) : std::size_t{0};
        return out;
    }

    void reset_memory_peaks() noexcept {
        if (model.weights_arena != nullptr) { model.weights_arena->reset_peak(); }
        persistent.reset_peak();
        workspace.reset_peak();
    }

    // Captures the next profile a Deferred Program has not captured, smallest batch first;
    // false when every profile is captured or eager.
    bool capture_deferred_graph() {
        if (!inputs.use_cuda_graph) { return false; }
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            auto& profiles = graphs[batch - 1].profiles;
            for (std::size_t index = 0; index < profiles.size(); ++index) {
                if (profiles[index].eager || profiles[index].executable.ready()) { continue; }
                capture_deferred(batch, index);
                return true;
            }
        }
        return false;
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
    // The pinned host staging: borrowed from the Engine (runtime.h ProgramHost), or owned here
    // when the caller has none. Every host buffer below is a part of it.
    std::unique_ptr<ProgramHostImpl<Variant>> owned_host;
    ProgramHostImpl<Variant>& staging;

    const runtime::VisionLeaseLayout lease_layout;
    PagedKVTailBacking tail;
    std::optional<typename Model::Vision> leased_weights;
    std::optional<WorkspaceArena> encoder_work;
    DeviceArena persistent;
    WorkspaceArena workspace;
    const std::size_t graph_allowance_bytes;
    const runtime::GraphCapture graph_capture;
    std::optional<CyclicKVCache> rings;
    std::optional<PagedKVPool> pool;
    Tensor token_counts;
    Tensor prefill_io;
    DeviceSpan ingress_device;

    PinnedHostBuffer& ingress_host;
    PinnedHostBuffer& prefill_host;
    PinnedHostBuffer& egress_host;
    DecodeIngress* ingress = nullptr;
    std::int32_t* egress   = nullptr;
    // A round's scores: device records at their round columns and their host copy.
    ops::LogprobRecord* logprob_records = nullptr;
    PinnedHostBuffer& logprob_host;
    // What the latest eager round left for scoring (a graph family keeps its own).
    RoundReadout readout;

    std::array<LaneState, kMaximumConcurrency> lanes{};
    // Which pool adapter occupies each bank slot; no slots without a pool.
    runtime::lora::SlotResidency no_adapters;
    runtime::lora::SlotResidency& lora_residency =
        model.lora ? model.lora->bank->residency() : no_adapters;
    // Whether a staged decode row selects an adapter, which sets the round's LoRA mode and the
    // switch position of its decode graph.
    bool round_adapters = false;
    // The definition a decode graph capture is recording, whose switch the LoRA leaves join.
    DecodeGraphDefinition* capturing = nullptr;

    // Decode graphs by batch size (index B-1), captured at construction (Eager) or on demand
    // (Deferred), when the reservation holds each uncaptured executable's share until its capture.
    std::array<DecodeGraphFamily, kMaximumConcurrency> graphs{};
    GraphMemoryReservation graph_reservation;
    std::size_t graph_instantiated_bytes = 0;
    std::size_t graph_observed_bytes     = 0;

    SpanObserver* observer = nullptr;

    // Continuation identity and transfers.
    cache::Bytes continuation_key;
    // The key of decision-state images (continuation_image.h decision_state_compatibility_key).
    cache::Bytes decision_key;
    // With a decision head: each lane's long-branch option keys (layout.h decision_keys) and the
    // pinned host copy of a unit's option probabilities.
    Tensor decision_keys;
    std::optional<PinnedHostBuffer>& decision_host;
    // With an embedding head: the pinned host copy of a unit's head outputs, FP32 [D, readouts].
    std::optional<PinnedHostBuffer>& embedding_host;
    // Turn-checkpoint lane states, one pinned buffer per lane. The staging outlives the streams
    // that write them.
    std::vector<PinnedHostBuffer>& checkpoint_host;
    PinnedTransferBuffer& continuation_transfer;
    PinnedTransferBuffer& export_transfer;
    CudaStream checkpoint_stream;
    CudaStream export_stream;
    CudaEvent checkpoint_fork;
    std::array<LaneEvents, kMaximumConcurrency> events;

    // DFlash-2 state (layout.h AssistantLayout), bound only with the assistant.
    std::optional<CyclicKVCache> assistant_rings;
    Tensor pending_kv;
    Tensor pending_features;
    DeviceSpan flush_device;
    std::optional<PinnedHostBuffer>& flush_host;
    DecodeIngress* flush = nullptr;
    // Recorded after each flush's ingress copy: the host buffer is free once it completes.
    CudaEvent flush_copied;
    // The licensed counts of a DFlash-2 round, after its kRoundCells licensed tokens in egress.
    std::int32_t* egress_counts = nullptr;

    // Runs `span` eagerly and samples its readout into `egress` (host, after the caller's
    // synchronization). Public for the qualification tools, which drive spans directly.
    void run_span_and_sample(const SpanControl& span) {
        auto scope = workspace.scope();
        SpanBuffers buffers =
            allocate_span<Variant>(workspace, span.width, span.batch, span.readout);
        readout = RoundReadout{
            .logits = buffers.logits, .tokens = buffers.sampled, .reserved = workspace.used()};
        const SpanControl tapped = with_prefill_taps(span);
        run_layers(tapped, buffers);
        compute_logits(tapped, buffers);
        ops::sample(buffers.logits, buffers.sampled, Text::vocab_rows, kCandidates, span.sampling,
                    span.logical_positions, span.purpose, workspace, device.stream);
        CUDA_CHECK(cudaMemcpyAsync(egress, buffers.sampled.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(span.readout),
                                   cudaMemcpyDeviceToHost, device.stream));
        append_prefill_context(tapped);
    }

    // One DFlash-2 round of `rows` rows whose largest frontier is at most `max_frontier`, read
    // from the decode ingress (eager or captured):
    //   1. commit the previous round's accepted columns (sliding K/V, assistant context);
    //   2. draft K tokens per row from a 16-column block at the row's frontier L;
    //   3. verify [anchor, d_1..d_K] at L..L+K (V live columns), its sliding K/V and taps pending;
    //   4. matched acceptance over every column's logits; licensed tokens and counts to egress.
    void run_round(std::int32_t rows, std::uint32_t max_frontier) {
        cudaStream_t stream        = device.stream;
        const std::int32_t width   = round_columns();
        const std::int32_t columns = width * rows;
        auto* io                   = static_cast<std::uint8_t*>(ingress_device.data);
        Tensor anchors             = ingress_field(io, offsetof(DecodeIngress, tokens), {rows});
        Tensor frontiers           = ingress_field(io, offsetof(DecodeIngress, positions), {rows});
        Tensor lanes_t             = ingress_field(io, offsetof(DecodeIngress, selectors), {rows});
        Tensor valid   = ingress_field(io, offsetof(DecodeIngress, valid_columns), {rows});
        Tensor extents = ingress_field(io, offsetof(DecodeIngress, draft_extents), {rows});
        Tensor block   = ingress_field(io, offsetof(DecodeIngress, block_columns), {rows});

        auto scope          = workspace.scope();
        SpanBuffers buffers = allocate_span<Variant>(workspace, width, rows, columns);
        RoundTail tail      = allocate_round_tail(workspace, width, rows);
        readout             = RoundReadout{.logits       = buffers.logits,
                                           .tokens       = buffers.sampled,
                                           .counts       = tail.counts,
                                           .cols_per_row = width,
                                           .reserved     = workspace.used()};

        commit_pending(io);
        append_pending_context(io, rows);
        propose(rows, anchors, frontiers, lanes_t, block, tail.drafts, max_frontier);
        ops::speculative_prepare_verify_ids(anchors, tail.drafts, extents, tail.verify_ids, stream);

        SpanControl span;
        span.width  = width;
        span.batch  = rows;
        span.tokens = tail.verify_ids.view({columns});
        span.positions =
            ingress_field(io, offsetof(DecodeIngress, verify_positions), {width, rows});
        span.selectors       = lanes_t;
        span.valid_columns   = valid;
        span.deferred_commit = true;
        span.max_visible     = std::min(capacity, max_frontier + static_cast<std::uint32_t>(width));
        span.readout_first   = 0;
        span.readout         = columns;
        span.tap_dst = Tensor(pending_features.data, DType::BF16, {Assistant::taps * kD, columns});
        span.tap_first   = 0;
        span.tap_columns = columns;
        span.lora        = round_lora_mode();
        span.adapters    = ingress_field(io, offsetof(DecodeIngress, adapters), {rows});
        run_layers(span, buffers);
        compute_logits(span, buffers);
        Tensor licensed = buffers.sampled.view({width, rows});
        ops::speculative_accept_matched_drafts(buffers.logits.view({Text::vocab_rows, width, rows}),
                                               tail.verify_ids, valid, frontiers, licensed,
                                               tail.counts, tail.accepted, Text::vocab_rows,
                                               sampling_device(), workspace, stream);
        CUDA_CHECK(cudaMemcpyAsync(egress, licensed.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(columns),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(egress_counts, tail.counts.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                                   cudaMemcpyDeviceToHost, stream));
    }

    // Drafts K = W - 1 tokens per row into `drafts` [K,B]: the 16-column block [anchor, mask x 15]
    // at positions L..L+15 through the five assistant layers over the lane's context rings, the
    // final norm of rows 1..K, the raw target head and the candidate selector's greedy walk.
    void propose(std::int32_t rows, const Tensor& anchors, const Tensor& frontiers,
                 const Tensor& lanes_t, const Tensor& block_columns, Tensor& drafts,
                 std::uint32_t max_frontier) {
        cudaStream_t stream                        = device.stream;
        const typename Model::Assistant& assistant = *model.assistant;
        constexpr std::int32_t kBlock              = Assistant::block_size;
        constexpr std::int32_t kHalf               = Assistant::conv_projection / 2;
        constexpr float kAssistantEps              = Assistant::rms_epsilon;
        const std::int32_t columns                 = kBlock * rows;
        const std::int32_t proposals               = (round_columns() - 1) * rows;
        auto scope                                 = workspace.scope();
        BlockBuffers block                         = allocate_block<Variant>(workspace, rows);
        ops::prepare_masked_block(anchors, frontiers, block_columns, Assistant::mask_token,
                                  block.ids, block.positions, stream);
        ops::fractional_embedding(block.ids.view({columns}), model.embedding, false, block.x,
                                  stream);
        // Each sublayer runs between the two halves of one grouped dynamic convolution whose
        // coefficients come from the sublayer's normed input: the pre half convolves that input,
        // the post half convolves the sublayer output into the residual.
        const auto pre = [&](const Weight& projection, const Tensor& base, SublayerBuffers& s) {
            ops::linear(s.hidden, projection, s.coefficients, stream);
            const Tensor coefficients = s.coefficients.slice(0, 0, kHalf);
            const Tensor taps         = base.slice(2, 0, 1).view({kD, Assistant::conv_kernel});
            ops::block_dynamic_conv(s.hidden, coefficients, taps, kBlock, false, s.convolved,
                                    stream);
        };
        const auto post = [&](const Tensor& base, SublayerBuffers& s) {
            const Tensor coefficients = s.coefficients.slice(0, kHalf, kHalf);
            const Tensor taps         = base.slice(2, 1, 1).view({kD, Assistant::conv_kernel});
            ops::block_dynamic_conv(s.output, coefficients, taps, kBlock, true, block.x, stream);
        };
        for (int layer = 0; layer < Assistant::layers; ++layer) {
            const auto& w = assistant.layers[static_cast<std::size_t>(layer)];
            {
                auto sublayer     = workspace.scope();
                SublayerBuffers s = allocate_sublayer<Variant>(workspace, columns, true);
                ops::rmsnorm(block.x, w.input_norm, kAssistantEps, false, s.hidden, stream);
                pre(w.attention_convolution_projection, w.attention_convolution_base, s);
                Variant::assistant_attention(w.projection, s.convolved, s.query_raw, s.key_raw,
                                             s.value, stream);
                constexpr std::int32_t kDim = Assistant::head_dim;
                Tensor query_raw = s.query_raw.view({kDim, Assistant::query_heads, columns});
                Tensor key_raw   = s.key_raw.view({kDim, Assistant::kv_heads, columns});
                Tensor query     = s.query.view({kDim, Assistant::query_heads, columns});
                Tensor key       = s.key.view({kDim, Assistant::kv_heads, columns});
                ops::rmsnorm(query_raw, w.query_norm, kAssistantEps, false, query, stream);
                ops::rmsnorm(key_raw, w.key_norm, kAssistantEps, false, key, stream);
                ops::rope(block.positions.view({columns}), kDim, Assistant::rope_theta, query, key,
                          stream);
                Tensor q4   = s.query.view({kDim, Assistant::query_heads, kBlock, rows});
                Tensor k4   = s.key.view({kDim, Assistant::kv_heads, kBlock, rows});
                Tensor v4   = s.value.view({kDim, Assistant::kv_heads, kBlock, rows});
                Tensor out4 = s.attention.view({kDim, Assistant::query_heads, kBlock, rows});
                ops::swa(q4, k4, v4, block.positions, block_columns, lanes_t, kScale,
                         assistant_rings->layer_view(static_cast<std::uint32_t>(layer)),
                         assistant_envelope(max_frontier), workspace, out4, stream);
                Variant::assistant_output(w.projection, s.attention, s.output, stream);
                post(w.attention_convolution_base, s);
            }
            {
                auto sublayer     = workspace.scope();
                SublayerBuffers s = allocate_sublayer<Variant>(workspace, columns, false);
                ops::rmsnorm(block.x, w.post_attention_norm, kAssistantEps, false, s.hidden,
                             stream);
                pre(w.mlp_convolution_projection, w.mlp_convolution_base, s);
                Variant::assistant_feed_forward(w.projection, s.convolved, s.mlp, s.output, stream);
                post(w.mlp_convolution_base, s);
            }
        }
        // Rows 1..K of each block (row 0 is the anchor) through the final norm and the raw head:
        // the drafter's logits are the target head's output without its multiplier or softcap.
        ProposalBuffers p             = allocate_proposal<Variant>(workspace, proposals);
        const std::size_t bf16        = sizeof(std::uint16_t);
        const std::size_t drafted     = static_cast<std::size_t>(round_columns() - 1);
        const std::size_t row_bytes   = static_cast<std::size_t>(kD) * drafted * bf16;
        const std::size_t block_bytes = static_cast<std::size_t>(kD) * kBlock * bf16;
        CUDA_CHECK(cudaMemcpy2DAsync(p.packed.data, row_bytes,
                                     static_cast<const std::uint8_t*>(block.x.data) + kD * bf16,
                                     block_bytes, row_bytes, static_cast<std::size_t>(rows),
                                     cudaMemcpyDeviceToDevice, stream));
        ops::rmsnorm(p.packed, assistant.final_norm, kAssistantEps, false, p.hidden, stream);
        const std::array<ops::AffineProjection, 1> head{
            ops::AffineProjection{.weight = model.output_head, .out = p.logits}};
        ops::fractional_linear(p.hidden, head, stream);
        ops::top_k_logits(p.logits, Text::vocab_rows, p.values, p.indices, workspace, stream);
        const Weight& selector = assistant.selector_hidden_projection;
        const Tensor projection(const_cast<void*>(selector.qdata), DType::BF16,
                                {kD, Assistant::selector_rank});
        ops::candidate_path_select(p.hidden, projection, p.values, p.indices, anchors,
                                   assistant.selector_predecessor_codebook,
                                   assistant.selector_successor_codebook, drafts, workspace,
                                   stream);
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
        state.media.clear();
        state.vision.reset();
        state.execution_frontier = 0;
        state.ledger_frontier    = 0;
        state.retained           = false;
        state.checkpoint         = {};
        state.reusable           = false;
        state.capture_frontiers.clear();
        state.captured.clear();
        state.logprobs.reset();
        state.draft     = {};
        state.pending   = PendingKind::None;
        state.lifecycle = Lifecycle::Empty;
        state.adapter   = -1;
        state.decision.reset();
        state.decision_state = false;
        state.decision_partition.clear();
    }

    // A finished request. A reusable one leaves the lane retained: its pages through the
    // execution frontier, its ledger (with the sampled, unexecuted last token) and its turn
    // checkpoint. Otherwise the lane releases everything.
    void complete_lane(std::uint32_t lane) noexcept {
        LaneState& state                = lanes[lane];
        const GenerationTimings timings = state.timings;
        if (state.reusable && state.kv && state.execution_frontier != 0) {
            try {
                // The retained state ends at the execution frontier, its last round committed.
                flush_lane(lane);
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

    // The ring rows a query at `frontier` reads, of every target sliding layer.
    [[nodiscard]] static std::size_t target_state_bytes(std::uint32_t frontier) noexcept {
        return static_cast<std::size_t>(Text::sliding_layers) * 2U * Text::kv_heads *
               lane_rows(frontier) * Geometry::kv_row_bytes;
    }

    // The assistant context rows a block at `frontier` reads, of every assistant layer.
    [[nodiscard]] static std::size_t assistant_state_bytes(std::uint32_t frontier) noexcept {
        static_assert(Assistant::head_dim == Text::head_dim);
        return static_cast<std::size_t>(Assistant::layers) * 2U * Assistant::kv_heads *
               lane_rows(frontier) * Geometry::kv_row_bytes;
    }

    // A lane's state: the target rings, then with the assistant its context rings.
    [[nodiscard]] std::size_t lane_state_bytes(std::uint32_t frontier) const noexcept {
        return target_state_bytes(frontier) +
               (assistant_rings ? assistant_state_bytes(frontier) : 0U);
    }

    // The rows of `lane` at `frontier` in every layer of `cache` (`heads` per row), packed from
    // host offset `offset` on, which advances past them.
    static void ring_pieces(const CyclicKVCache& cache, std::uint32_t layers, std::size_t heads,
                            std::uint32_t lane, std::uint32_t frontier, std::size_t& offset,
                            std::vector<StatePiece>& out) {
        constexpr std::size_t row   = Geometry::kv_row_bytes;
        const std::uint32_t ring    = cache.capacity();
        const std::size_t pitch     = static_cast<std::size_t>(cache.padded_capacity()) * row;
        const std::uint32_t rows    = lane_rows(frontier);
        const std::uint32_t first   = (frontier - rows) % ring;
        const std::uint32_t leading = std::min(rows, ring - first);
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            const CyclicKVCacheLayerView view = cache.layer_view(layer);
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
    }

    [[nodiscard]] std::vector<StatePiece> target_pieces(std::uint32_t lane,
                                                        std::uint32_t frontier) const {
        std::vector<StatePiece> out;
        std::size_t offset = 0;
        ring_pieces(*rings, Text::sliding_layers, Text::kv_heads, lane, frontier, offset, out);
        return out;
    }

    [[nodiscard]] std::vector<StatePiece> assistant_pieces(std::uint32_t lane,
                                                           std::uint32_t frontier) const {
        std::vector<StatePiece> out;
        std::size_t offset = 0;
        ring_pieces(*assistant_rings, Assistant::layers, Assistant::kv_heads, lane, frontier,
                    offset, out);
        return out;
    }

    [[nodiscard]] std::vector<StatePiece> lane_pieces(std::uint32_t lane,
                                                      std::uint32_t frontier) const {
        std::vector<StatePiece> out;
        std::size_t offset = 0;
        ring_pieces(*rings, Text::sliding_layers, Text::kv_heads, lane, frontier, offset, out);
        if (assistant_rings) {
            ring_pieces(*assistant_rings, Assistant::layers, Assistant::kv_heads, lane, frontier,
                        offset, out);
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
        out.prefix_identity        = image::encode_prefix(ledger, state.media);
        out.frontier_prefix_digest = image::prefix_digest(ledger, frontier, state.media);
        if (boundary) {
            out.boundary_prefix_digest = image::prefix_digest(ledger, *boundary, state.media);
        }
        out.frontier_metadata = image::encode_frontier(
            image::FrontierMetadata{.execution_frontier = frontier,
                                    .ledger_frontier    = static_cast<std::uint32_t>(ledger.size()),
                                    .adapter            = adapter_fingerprint(state.adapter)});
        out.boundary_metadata = image::encode_boundary(boundary);
        image::emit_paged(out.segments,
                          export_paged_kv_logical(*state.kv, frontier, transfer, stream));
        // The target rings and the assistant context are separate segments, so a Program without
        // the assistant reads the same image's target state.
        cache::Bytes current(target_state_bytes(frontier));
        pieces_to_bytes(target_pieces(lane, frontier), current, transfer, stream);
        out.segments.emplace(image::kLaneSegment, std::move(current));
        if (assistant_rings) {
            cache::Bytes context(assistant_state_bytes(frontier));
            pieces_to_bytes(assistant_pieces(lane, frontier), context, transfer, stream);
            out.segments.emplace(image::kAssistantLaneSegment, std::move(context));
        }
        if (boundary) {
            const std::uint8_t* host = settled_checkpoint_host(lane);
            const std::size_t target = target_state_bytes(*boundary);
            out.segments.emplace(image::kCheckpointSegment, cache::Bytes(host, host + target));
            if (assistant_rings) {
                out.segments.emplace(
                    image::kAssistantCheckpointSegment,
                    cache::Bytes(host + target, host + target + assistant_state_bytes(*boundary)));
            }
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
        image::MediaIdentity media;
        image::AdapterFingerprint adapter{};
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
        facts.adapter  = metadata.adapter;
        facts.boundary = image::decode_boundary(candidate.boundary_metadata);
        if (facts.frontier > capacity || candidate.frontier_tokens != facts.frontier ||
            candidate.boundary_tokens != facts.boundary.value_or(0) ||
            (facts.boundary && *facts.boundary > facts.frontier)) {
            throw std::invalid_argument("continuation image frontiers are inconsistent");
        }
        facts.ledger = image::decode_prefix(candidate.prefix_identity,
                                            static_cast<std::size_t>(capacity) + 1U, facts.media);
        if (facts.ledger.size() != metadata.ledger_frontier ||
            std::any_of(facts.ledger.begin(), facts.ledger.end(),
                        [](TokenId token) { return token < 0 || token >= Text::vocab_rows; })) {
            throw std::invalid_argument("continuation image ledger is invalid");
        }
        if (image::prefix_digest(facts.ledger, facts.frontier, facts.media) !=
                candidate.frontier_prefix_digest ||
            (facts.boundary ? image::prefix_digest(facts.ledger, *facts.boundary, facts.media) !=
                                  candidate.boundary_prefix_digest
                            : !candidate.boundary_prefix_digest.empty())) {
            throw std::invalid_argument("continuation image prefix digests do not match");
        }
        // A Program with the assistant needs its context segments; one without reads the target
        // state of an image with or without them.
        const bool boundary      = facts.boundary.has_value();
        const std::size_t planes = pool->plane_count();
        const bool assistant     = assistant_rings.has_value();
        if (!image::has_inventory(candidate,
                                  image::segment_inventory(planes, boundary, assistant)) &&
            (assistant ||
             !image::has_inventory(candidate, image::segment_inventory(planes, boundary, true)))) {
            throw std::invalid_argument("continuation image segment inventory differs");
        }
        return facts;
    }

    [[nodiscard]] static std::uint32_t reusable_depth(const ImageFacts& facts,
                                                      const PreparedPrompt& prompt) {
        const auto media = image::media_identity(prompt);
        if (image::continues(prompt.token_ids, facts.ledger, facts.frontier, media, facts.media)) {
            return facts.frontier;
        }
        if (facts.boundary &&
            image::continues(prompt.token_ids, facts.ledger, *facts.boundary, media, facts.media)) {
            return *facts.boundary;
        }
        return 0;
    }

    // The lane state of `candidate` at `frontier`: segment `target`, then with the assistant
    // segment `context`, concatenated in lane_pieces order.
    [[nodiscard]] cache::Bytes lane_segment(const cache::ContinuationImage& candidate,
                                            std::string_view target, std::string_view context,
                                            std::uint32_t frontier) const {
        const auto segment = [&](std::string_view name, std::size_t bytes) -> const cache::Bytes& {
            const auto found = candidate.segments.find(std::string(name));
            if (found == candidate.segments.end() || found->second.size() != bytes) {
                throw std::invalid_argument("continuation lane state is missing or missized");
            }
            return found->second;
        };
        cache::Bytes out = segment(target, target_state_bytes(frontier));
        if (assistant_rings) {
            const cache::Bytes& rows = segment(context, assistant_state_bytes(frontier));
            out.insert(out.end(), rows.begin(), rows.end());
        }
        return out;
    }

    // Installs a validated, decoded image into a free lane as its retained continuation: the
    // global KV, the rings at the frontier and the turn checkpoint.
    void install_image(std::uint32_t lane, ImageFacts&& facts, const DecodedContinuation& decoded,
                       std::uint32_t pages, std::int32_t adapter) {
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
        state.media              = std::move(facts.media);
        state.execution_frontier = facts.frontier;
        state.ledger_frontier    = static_cast<std::uint32_t>(state.ledger.size());
        state.prompt.reset();
        state.pending   = PendingKind::None;
        state.timings   = {};
        state.reusable       = false;
        state.retained       = true;
        state.lifecycle      = Lifecycle::Complete;
        state.adapter        = adapter;
        state.decision_state = false;
        state.decision_partition.clear();
    }

    // Resolves the lane's pending round with its first `accepted` licensed tokens: a round at
    // frontier L executed L .. L + accepted - 1, and the last accepted token is the next anchor.
    void resolve_pending(std::uint32_t lane, bool terminal, std::uint32_t accepted = 1) {
        LaneState& state = lanes[lane];
        if (state.lifecycle != Lifecycle::Pending) {
            throw std::logic_error("pending resolution requires a pending round");
        }
        if (state.pending == PendingKind::Begin) {
            state.execution_frontier = state.prompt_tokens;
            state.ledger_frontier    = state.prompt_tokens + 1;
        } else {
            state.execution_frontier = state.pending_base + accepted;
            state.ledger_frontier    = state.pending_base + accepted + 1;
            if (inputs.features.assistant) {
                state.ledger.resize(
                    std::min<std::size_t>(state.ledger.size(), state.ledger_frontier));
                state.draft.count = accepted;
                runtime::record_speculative_round(state.speculative, state.draft.drafts,
                                                  accepted - 1);
            }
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
        const double encoded_before = state.timings.vision_seconds;
        if (state.vision) {
            state.vision->prepare<Variant>(
                *state.prompt, end, leased_weights ? *leased_weights : *model.vision,
                encoder_work ? *encoder_work : workspace, state.timings, device);
        }
        const auto width = static_cast<std::int32_t>(end - begin);
        const bool last  = end == state.prompt_tokens;
        // The chunk commits its last min(W, 2048) columns to each ring.
        const std::int32_t commit = std::min(width, static_cast<std::int32_t>(Geometry::ring_rows));
        // With the assistant, the chunk's columns a later drafter block can read append to its
        // context: those within the window of the next frontier that state is exported or decoded
        // at (the next capture frontier, else the prompt end).
        std::int32_t context        = 0;
        std::uint32_t context_first = end;
        if (inputs.features.assistant) {
            const std::uint32_t next =
                capture != state.capture_frontiers.end() ? *capture : state.prompt_tokens;
            const std::uint32_t window =
                next > Geometry::window_rows ? next - Geometry::window_rows : 0U;
            context_first = std::max(begin, window);
            context = context_first < end ? static_cast<std::int32_t>(end - context_first) : 0;
        }

        auto* host = static_cast<std::int32_t*>(prefill_host.data());
        const std::span<const TokenId> ids(state.prompt->token_ids);
        for (std::int32_t column = 0; column < width; ++column) {
            host[column]                 = ids[begin + static_cast<std::uint32_t>(column)];
            host[prefill_chunk + column] = static_cast<std::int32_t>(begin) + column;
        }
        host[2 * prefill_chunk]     = static_cast<std::int32_t>(lane);
        host[2 * prefill_chunk + 1] = commit;
        host[2 * prefill_chunk + 2] = context;
        host[2 * prefill_chunk + 3] = adapter_slot(state.adapter);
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
        span.vision            = state.vision ? &*state.vision : nullptr;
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
        span.tap_first         = static_cast<std::int32_t>(context_first - begin);
        span.tap_columns       = context;
        span.context_counts    = Tensor(io + 2 * base + 2, DType::I32, {1});
        if (state.adapter >= 0) {
            span.lora     = LoraMode::On;
            span.adapters = Tensor(io + 2 * base + 3, DType::I32, {1});
            span.occupant = &model.lora->bank->pool()[static_cast<std::size_t>(state.adapter)];
        }
        std::span<const ops::LogprobRecord> logprobs;
        if (last) {
            run_span_and_sample(span);
            logprobs = score_round(std::span<const std::uint32_t>(&lane, 1), readout);
        } else {
            run_span(span);
        }
        device.synchronize();
        state.cursor = end;
        runtime::PrefillStepResult result;
        if (state.vision && state.vision->finished(end)) {
            result.release_transient = !state.vision->lease;
            state.vision.reset();
            state.prompt->media.clear();
        }
        if (capture != state.capture_frontiers.end() && *capture == end) {
            state.captured.push_back(
                CapturedContinuation{.depth = end,
                                     .image = build_image(lane, end, ids.first(end), std::nullopt,
                                                          continuation_transfer, device.stream)});
        }
        if (last && state.reusable) { capture_checkpoint(lane, end); }
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count() -
            (state.timings.vision_seconds - encoded_before);

        result.summary                 = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                                               .reused_prompt_tokens = state.reuse_base,
                                                               .prefix_reuse_path    = state.reuse};
        result.processed_prompt_tokens = end - begin;
        result.host_input_consumed =
            !state.vision || state.vision->next == state.vision->batches.size();
        result.holding_kv_tail = state.vision && state.vision->lease;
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

    // Decision units (decision_impl.h).
    [[nodiscard]] runtime::PrefillStepResult advance_decision(std::uint32_t lane);
    [[nodiscard]] std::uint32_t decision_state_unit(std::uint32_t lane, DecisionRun& run);
    void decision_pass_unit(std::uint32_t lane, DecisionRun& run,
                            const runtime::branch_pack::Pass& pass);
    [[nodiscard]] std::uint32_t decision_long_unit(std::uint32_t lane, DecisionRun& run);
    void encode_branch_images(std::uint32_t lane, DecisionRun& run);
    [[nodiscard]] bool decision_reads_images(const DecisionRun& run) const;
    [[nodiscard]] std::vector<ImageRowRun>
    branch_image_runs(const DecisionRun& run,
                      std::span<const runtime::decision::ImageRun> runs) const;
    [[nodiscard]] SpanControl
    stage_decision_span(std::uint32_t lane, std::span<const TokenId> ids, std::uint32_t position,
                        std::span<const runtime::branch_pack::Segment> segments);
    // Runs one decision span and hands its final residual (BF16 [D,W]) with the span buffers to
    // `readout` inside the span's workspace scope.
    template <class Readout>
    void run_decision_span(const SpanControl& span, Readout&& readout);
    // The final norm of the readout `columns` of `x` (decide queries first), staged through the
    // free span buffers: BF16 [D, columns] in `b.projected`.
    [[nodiscard]] Tensor normed_readouts(const Tensor& x, SpanBuffers& b,
                                         std::span<const std::int32_t> columns,
                                         const Tensor& index_storage,
                                         std::span<const std::int32_t> observed_windows,
                                         std::span<const std::int32_t> observed_positions);
    void score_options(const Tensor& queries, const Tensor& keys,
                       std::span<const std::int32_t> questions, const Tensor& table_storage,
                       const Tensor& probabilities_storage, float scale);
    [[nodiscard]] runtime::lora::DecisionHeadPlanes decision_head(std::int32_t adapter) const;
    // Projects the final norm of the pooling `columns` of `b.x`, one per item, through the leading
    // embedding_dimensions rows of the lane adapter's embedding head into `embedding_host`
    // (stream-ordered); store_embeddings then files them under their items once the stream is done.
    void project_embeddings(std::uint32_t lane, const DecisionRun& run, SpanBuffers& b,
                            std::span<const std::int32_t> columns,
                            std::span<const std::int32_t> observed_windows,
                            std::span<const std::int32_t> observed_positions);
    void store_embeddings(DecisionRun& run, std::span<const std::uint32_t> items);
    // Hands an every-position observer the whole span through the final norm, staged in
    // `b.projected`: column c is position positions[c] of window windows[c].
    void observe_span(SpanBuffers& b, std::span<const std::int32_t> windows,
                      std::span<const std::int32_t> positions);
    // The lane's decision state prefix [0, depth) as a decision-state image.
    [[nodiscard]] cache::ContinuationImage decision_state_image(std::uint32_t lane,
                                                                std::uint32_t depth,
                                                                PinnedTransferBuffer& transfer,
                                                                cudaStream_t stream) const;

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
        span.lora              = round_lora_mode();
        span.adapters          = ingress_i32(offsetof(DecodeIngress, adapters), {rows});
        return span;
    }

    // Captures every decode profile of every batch size and instantiates one executable per batch
    // size and global attention envelope (GraphCapture::Eager), and records what each took in the
    // staging for later Programs. A failed capture throws, so the Program is not built, rather
    // than aborting the process.
    void prepare_decode_graphs() {
        const CudaErrorScope throwing;
        const std::size_t free_before = free_device_memory();
        plan_graph_profiles();
        staging.graph_bytes.assign(graph_executables(), 0);
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            for (std::size_t index = 0; index < graphs[batch - 1].profiles.size(); ++index) {
                staging.graph_bytes[graph_executable(batch, index)] = capture_graph(batch, index);
            }
        }
        device.synchronize();
        const std::size_t free_after = free_device_memory();
        graph_observed_bytes = free_before > free_after ? free_before - free_after : 0;
    }

    // Plans every profile without capturing one and sets aside, best effort, what each executable
    // took at the startup capture until its own capture (GraphCapture::Deferred). Observed bytes
    // are then the memory still set aside plus what each capture's instantiation and upload took.
    void plan_deferred_graphs() {
        plan_graph_profiles();
        if (staging.graph_bytes.size() != graph_executables()) {
            throw std::logic_error("deferred Muse Glimmer graphs need the startup capture's sizes");
        }
        graph_reservation    = GraphMemoryReservation(device.device, staging.graph_bytes);
        graph_observed_bytes = graph_reservation.held_bytes();
    }

    [[nodiscard]] std::size_t graph_executables() const noexcept {
        return static_cast<std::size_t>(max_concurrency) * graphs[0].profiles.size();
    }

    [[nodiscard]] std::size_t graph_executable(std::uint32_t batch, std::size_t index) const {
        return static_cast<std::size_t>(batch - 1U) * graphs[0].profiles.size() + index;
    }

    [[nodiscard]] static std::size_t free_device_memory() {
        std::size_t available = 0;
        std::size_t total     = 0;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        return available;
    }

    void plan_graph_profiles() {
        const std::vector<std::uint32_t> frontiers = decode_graph_frontiers(capacity);
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            DecodeGraphFamily& family = graphs[batch - 1];
            family.profiles.resize(frontiers.size());
            for (std::size_t index = 0; index < frontiers.size(); ++index) {
                family.profiles[index].max_frontier = frontiers[index];
            }
        }
    }

    // Captures, instantiates and uploads profile `index` of `batch` rows with its switch on the
    // base, and returns the device memory instantiation and upload took. Every profile of a batch
    // leaves its readout at the same workspace offsets because the workspace is empty at every
    // capture and decode round, so the captured scratch addresses are the replayed ones. Capture
    // only records: the round reads the decode ingress when it is launched.
    std::size_t capture_graph(std::uint32_t batch, std::size_t index) {
        if (workspace.used() != 0) {
            throw std::logic_error("a decode graph capture needs an empty workspace");
        }
        DecodeGraphFamily& family   = graphs[batch - 1];
        DecodeGraphProfile& profile = family.profiles[index];
        const auto rows             = static_cast<std::int32_t>(batch);
        // A qualification tool's observer reads eager spans, never a recording.
        SpanObserver* const watched = std::exchange(observer, nullptr);
        try {
            profile.definition.capture(device.stream, [&] {
                capturing = model.lora ? &profile.definition : nullptr;
                try {
                    run_decode_body(rows, profile.max_frontier);
                } catch (...) {
                    capturing = nullptr;
                    throw;
                }
                capturing = nullptr;
            });
        } catch (...) {
            observer = watched;
            throw;
        }
        observer = watched;
        if (family.captured && (readout.logits.data != family.readout.logits.data ||
                                readout.reserved != family.readout.reserved)) {
            throw std::logic_error("decode graph profiles disagree on their readout");
        }
        // Hand this executable's share back to the driver right before it is instantiated, with
        // nothing in between, and count the share as freed in what the executable took.
        const std::size_t free_before = free_device_memory();
        const std::size_t released    = graph_reservation.release(graph_executable(batch, index));
        profile.executable.instantiate(profile.definition);
        // Both switch sides are enabled after instantiation; a round starts on the base.
        if (!profile.definition.switch_nodes().empty()) {
            profile.executable.set_switch(profile.definition.switch_nodes(), false);
        }
        profile.adapters = false;
        profile.executable.upload(device.stream);
        const std::size_t free_after = free_device_memory();
        family.readout               = readout;
        family.captured              = true;
        return free_before + released > free_after ? free_before + released - free_after : 0;
    }

    // capture_graph for a Deferred Program, between rounds or at a round's launch. A failed CUDA
    // call throws here rather than aborting. When the context still works, the failure captures
    // nothing, returns the profile's share and marks the profile eager until the next Program:
    // its rounds run the same body eagerly over the same envelope. After a sticky fault the error
    // propagates and fails the Engine.
    void capture_deferred(std::uint32_t batch, std::size_t index) {
        DecodeGraphProfile& profile = graphs[batch - 1].profiles[index];
        try {
            const CudaErrorScope throwing;
            graph_instantiated_bytes += capture_graph(batch, index);
        } catch (const std::exception&) {
            profile.executable.reset();
            profile.definition.reset();
            (void)graph_reservation.release(graph_executable(batch, index));
            graph_observed_bytes = graph_reservation.held_bytes() + graph_instantiated_bytes;
            if (!cuda_context_usable(device.stream)) { throw; }
            profile.eager = true;
        }
        graph_observed_bytes = graph_reservation.held_bytes() + graph_instantiated_bytes;
    }

    // The decode or DFlash-2 round body of `rows` rows whose largest frontier is at most
    // `max_frontier`, enqueued eagerly or recorded by a capture.
    void run_decode_body(std::int32_t rows, std::uint32_t max_frontier) {
        if (inputs.features.assistant) {
            run_round(rows, max_frontier);
        } else {
            run_span_and_sample(decode_span(rows, max_frontier + 1U));
        }
    }

    // Enqueues the decode round of `rows` staged rows whose largest frontier is `max_frontier`,
    // and returns what it leaves for scoring. With CUDA Graphs the round replays the profile
    // whose envelope covers the frontier, captured here first when a Deferred Program has not.
    [[nodiscard]] const RoundReadout& enqueue_decode(std::int32_t rows,
                                                     std::uint32_t max_frontier) {
        if (!inputs.use_cuda_graph) {
            run_decode_body(rows, max_frontier);
            return readout;
        }
        const auto batch          = static_cast<std::uint32_t>(rows);
        DecodeGraphFamily& family = graphs[batch - 1];
        const auto it             = std::find_if(family.profiles.begin(), family.profiles.end(),
                                                 [&](const DecodeGraphProfile& profile) {
                                         return max_frontier <= profile.max_frontier;
                                     });
        if (it == family.profiles.end()) {
            throw std::logic_error("decode frontier exceeds CUDA Graph coverage");
        }
        if (!it->eager && !it->executable.ready()) {
            capture_deferred(batch, static_cast<std::size_t>(it - family.profiles.begin()));
        }
        if (it->eager) {
            run_decode_body(rows, it->max_frontier);
            return readout;
        }
        if (it->adapters != round_adapters) {
            it->executable.set_switch(it->definition.switch_nodes(), round_adapters);
            it->adapters = round_adapters;
        }
        it->executable.launch(device.stream);
        return family.readout;
    }

    // Once a round body is enqueued: token_logprobs over the logits `view` left in the workspace
    // for the rows of `batch_lanes` that score their tokens, then one copy of the round's records
    // to the pinned host buffer. Enqueues nothing and returns an empty span when no row asked;
    // the caller synchronizes before reading the records.
    [[nodiscard]] std::span<const ops::LogprobRecord>
    score_round(std::span<const std::uint32_t> batch_lanes, const RoundReadout& view) {
        const std::int32_t width = view.cols_per_row;
        ops::TokenLogprobRows rows{.cols_per_row = width, .candidates = kCandidates};
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const auto& lane = lanes[batch_lanes[row]];
            if (!lane.logprobs) { continue; }
            runtime::enable_logprob_row(rows, static_cast<std::int32_t>(row), *lane.logprobs,
                                        lane.sampling);
        }
        if (rows.enabled == 0) { return {}; }
        const std::size_t batch   = batch_lanes.size();
        const std::size_t columns = batch * static_cast<std::size_t>(width);
        if (batch > max_concurrency || static_cast<std::size_t>(view.logits.ne[1]) != columns ||
            static_cast<std::size_t>(view.tokens.numel()) != columns ||
            (width > 1 && static_cast<std::size_t>(view.counts.numel()) != batch) ||
            workspace.used() != 0) {
            throw std::logic_error("round log probability readout does not match the round");
        }
        // The round's logits and tokens lie below `reserved`; the Op's scratch goes above them.
        // A DFlash-2 round scores each row's licensed columns, in calls of at most 64 columns.
        auto scope = workspace.scope();
        (void)workspace.alloc_bytes(view.reserved);
        const auto per_call = static_cast<std::size_t>(logprob_rows_per_call(width));
        const auto stride   = static_cast<std::size_t>(width);
        for (std::size_t first = 0; first < batch; first += per_call) {
            const std::size_t count          = std::min(per_call, batch - first);
            const ops::TokenLogprobRows part = runtime::logprob_row_slice(rows, first, count);
            if (part.enabled == 0) { continue; }
            const auto first_column = static_cast<std::int32_t>(first * stride);
            const auto call_columns = static_cast<std::int32_t>(count * stride);
            const Tensor logits     = view.logits.slice(1, first_column, call_columns);
            const Tensor tokens(static_cast<std::int32_t*>(view.tokens.data) + first_column,
                                DType::I32, {call_columns});
            const Tensor counts = width > 1
                                      ? Tensor(static_cast<std::int32_t*>(view.counts.data) + first,
                                               DType::I32, {static_cast<std::int32_t>(count)})
                                      : Tensor();
            ops::token_logprobs(logits, tokens, width > 1 ? &counts : nullptr, Text::vocab_rows,
                                part, logprob_records + first * stride, workspace, device.stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logprob_records,
                                   columns * sizeof(ops::LogprobRecord), cudaMemcpyDeviceToHost,
                                   device.stream));
        return {static_cast<const ops::LogprobRecord*>(logprob_host.data()), columns};
    }

    void run_span(const SpanControl& span) {
        auto scope = workspace.scope();
        SpanBuffers buffers =
            allocate_span<Variant>(workspace, span.width, span.batch, span.readout);
        const SpanControl tapped = with_prefill_taps(span);
        run_layers(tapped, buffers);
        append_prefill_context(tapped);
    }

    // ------------------------------------------------------------ DFlash-2 context and commits

    [[nodiscard]] static Tensor ingress_field(std::uint8_t* io, std::size_t offset,
                                              std::initializer_list<std::int32_t> shape) {
        return Tensor(io + offset, DType::I32, shape);
    }

    // The pending K (or V) of sliding layer `slot` in its first `rows` pending rows,
    // [kv_size, W * rows].
    [[nodiscard]] Tensor pending_plane(int slot, bool value, std::int32_t rows) const {
        const auto width = static_cast<std::size_t>(round_columns());
        const std::size_t cell =
            static_cast<std::size_t>(Text::kv_size) * width * kMaximumConcurrency;
        auto* base = static_cast<std::uint16_t*>(pending_kv.data) +
                     static_cast<std::size_t>(2 * slot + (value ? 1 : 0)) * cell;
        return Tensor(base, DType::BF16, {Text::kv_size, round_columns() * rows});
    }

    // Commits pending_counts[r] columns of every pending row r (the previous round's rows) to
    // the sliding rings of lane commit_lanes[r], reading the ingress at `io`.
    void commit_pending(std::uint8_t* io) {
        const std::int32_t width = round_columns();
        constexpr auto kRows     = static_cast<std::int32_t>(kMaximumConcurrency);
        const Tensor positions =
            ingress_field(io, offsetof(DecodeIngress, commit_positions), {width, kRows});
        const Tensor counts  = ingress_field(io, offsetof(DecodeIngress, pending_counts), {kRows});
        const Tensor lanes_t = ingress_field(io, offsetof(DecodeIngress, commit_lanes), {kRows});
        const ops::KVCacheAppendPrefixExecutionEnvelope envelope{
            .min_count = 0, .max_count = static_cast<std::uint32_t>(width)};
        for (int slot = 0; slot < Text::sliding_layers; ++slot) {
            const Tensor k = pending_plane(slot, false, kRows)
                                 .view({Text::head_dim, Text::kv_heads, width, kRows});
            const Tensor v = pending_plane(slot, true, kRows)
                                 .view({Text::head_dim, Text::kv_heads, width, kRows});
            ops::kv_cache_append_prefix(k, v, positions, counts, lanes_t, envelope,
                                        rings->layer_view(static_cast<std::uint32_t>(slot)),
                                        device.stream);
        }
    }

    // Appends the pending taps of each of `rows` rows (feature_rows, [context_starts,
    // context_ends)) to the assistant context of lane selectors[b], reading the ingress at `io`.
    void append_pending_context(std::uint8_t* io, std::int32_t rows) {
        const std::int32_t width = round_columns();
        auto scope               = workspace.scope();
        GatherBuffers gather     = allocate_gather<Variant>(workspace, width, rows);
        ops::prepare_ragged_prefix(
            pending_features, ingress_field(io, offsetof(DecodeIngress, feature_rows), {rows}),
            ingress_field(io, offsetof(DecodeIngress, context_starts), {rows}),
            ingress_field(io, offsetof(DecodeIngress, context_ends), {rows}), gather.features,
            gather.positions, gather.counts, device.stream);
        append_context(gather.features, gather.positions, gather.counts,
                       ingress_field(io, offsetof(DecodeIngress, selectors), {rows}),
                       ops::KVCacheAppendPrefixExecutionEnvelope{
                           .min_count = 0, .max_count = static_cast<std::uint32_t>(width)});
    }

    // Appends counts[b] tap columns of features [taps * hidden, W, B] at positions [W,B] to the
    // assistant context of lane lanes[b]: the feature projection and its norm, then per layer
    // the context key (normed, RoPE) and value into the layer's ring.
    void append_context(const Tensor& features, const Tensor& positions, const Tensor& counts,
                        const Tensor& lanes_t, ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
        cudaStream_t stream                        = device.stream;
        const typename Model::Assistant& assistant = *model.assistant;
        constexpr std::int32_t kDim                = Assistant::head_dim;
        constexpr std::int32_t kHeads              = Assistant::kv_heads;
        const std::int32_t width                   = features.ne[1];
        const std::int32_t rows                    = features.ne[2];
        const std::int32_t columns                 = width * rows;
        auto scope                                 = workspace.scope();
        ContextBuffers b                           = allocate_context<Variant>(workspace, columns);
        const std::array<ops::AffineProjection, 1> projection{
            ops::AffineProjection{.weight = assistant.feature_projection, .out = b.projected}};
        ops::fractional_linear(features.view({Assistant::taps * kD, columns}), projection, stream);
        ops::rmsnorm(b.projected, assistant.context_norm, Assistant::rms_epsilon, false, b.context,
                     stream);
        for (int layer = 0; layer < Assistant::layers; ++layer) {
            const auto& w = assistant.layers[static_cast<std::size_t>(layer)];
            Variant::assistant_context(w.projection, b.context, b.key_raw, b.value, stream);
            Tensor key_raw = b.key_raw.view({kDim, kHeads, columns});
            Tensor key     = b.key.view({kDim, kHeads, columns});
            ops::rmsnorm(key_raw, w.key_norm, Assistant::rms_epsilon, false, key, stream);
            ops::rope(positions.view({columns}), kDim, Assistant::rope_theta, key, stream);
            ops::kv_cache_append_prefix(
                b.key.view({kDim, kHeads, width, rows}), b.value.view({kDim, kHeads, width, rows}),
                positions, counts, lanes_t, envelope,
                assistant_rings->layer_view(static_cast<std::uint32_t>(layer)), stream);
        }
    }

    // A prefill span with assistant taps takes their buffer above its span buffers.
    [[nodiscard]] SpanControl with_prefill_taps(const SpanControl& span) {
        SpanControl out = span;
        if (span.tap_columns > 0 && span.tap_dst.data == nullptr) {
            out.tap_dst = workspace.alloc(DType::BF16, {Assistant::taps * kD, span.tap_columns});
        }
        return out;
    }

    // Appends a prefill span's taps (one row at positions[tap_first..]) to its lane's context.
    void append_prefill_context(const SpanControl& span) {
        if (span.tap_columns == 0 || span.deferred_commit) { return; }
        const Tensor positions(static_cast<std::int32_t*>(span.positions.data) + span.tap_first,
                               DType::I32, {span.tap_columns, 1});
        const auto count = static_cast<std::uint32_t>(span.tap_columns);
        append_context(
            span.tap_dst.view({Assistant::taps * kD, span.tap_columns, 1}), positions,
            span.context_counts, span.selectors,
            ops::KVCacheAppendPrefixExecutionEnvelope{.min_count = count, .max_count = count});
    }

    // Copies the tap columns of `x` (the residual after a tap layer) into tap row `tap`.
    void copy_tap(const SpanControl& span, const Tensor& x, int tap) {
        const std::size_t row = static_cast<std::size_t>(kD) * sizeof(std::uint16_t);
        auto* dst =
            static_cast<std::uint8_t*>(span.tap_dst.data) + static_cast<std::size_t>(tap) * row;
        const auto* src = static_cast<const std::uint8_t*>(x.data) +
                          static_cast<std::size_t>(span.tap_first) * row;
        CUDA_CHECK(cudaMemcpy2DAsync(dst, Assistant::taps * row, src, row, row,
                                     static_cast<std::size_t>(span.tap_columns),
                                     cudaMemcpyDeviceToDevice, device.stream));
    }

    // Commits the pending columns of `flushed` lanes outside a round: their sliding K/V and their
    // assistant context. Each lane's latest round has resolved.
    void flush_drafts(std::span<const std::uint32_t> flushed) {
        if (flushed.empty()) { return; }
        CUDA_CHECK(cudaEventSynchronize(flush_copied.get()));
        const std::int32_t width = round_columns();
        flush->pending_counts.fill(0);
        flush->commit_lanes.fill(0);
        std::int32_t rows = 0;
        for (const std::uint32_t lane : flushed) {
            LaneState& state = lanes[lane];
            DraftPending& d  = state.draft;
            if (!d.valid || d.count == 0) {
                throw std::logic_error("a DFlash-2 flush needs a resolved pending round");
            }
            order_decode_after_checkpoint(state, lane);
            const auto row             = static_cast<std::size_t>(d.row);
            flush->commit_lanes[row]   = static_cast<std::int32_t>(lane);
            flush->pending_counts[row] = static_cast<std::int32_t>(d.count);
            for (std::int32_t i = 0; i < width; ++i) {
                flush->commit_positions[static_cast<std::size_t>(i + width * d.row)] =
                    static_cast<std::int32_t>(d.base) + i;
            }
            const auto compact             = static_cast<std::size_t>(rows++);
            flush->selectors[compact]      = static_cast<std::int32_t>(lane);
            flush->feature_rows[compact]   = d.row;
            flush->context_starts[compact] = static_cast<std::int32_t>(d.base);
            flush->context_ends[compact]   = static_cast<std::int32_t>(d.base + d.count);
            d                              = {};
        }
        CUDA_CHECK(cudaMemcpyAsync(flush_device.data, flush, sizeof(DecodeIngress),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaEventRecord(flush_copied.get(), device.stream));
        auto* io = static_cast<std::uint8_t*>(flush_device.data);
        commit_pending(io);
        append_pending_context(io, rows);
    }

    // Flushes a finishing lane's pending round (a no-op without one).
    void flush_lane(std::uint32_t lane) {
        if (lanes[lane].draft.valid) { flush_drafts(std::span<const std::uint32_t>(&lane, 1)); }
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
        if (span.vision) {
            span.vision->scatter(b.x, span.max_visible - span.width, span.max_visible, stream);
        }
        const std::size_t row = static_cast<std::size_t>(kD) * sizeof(std::uint16_t);
        for (const ImageRowRun& run : span.image_runs) {
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::uint8_t*>(b.x.data) + static_cast<std::size_t>(run.column) * row,
                static_cast<const std::uint8_t*>(span.image_source.data) +
                    static_cast<std::size_t>(run.row) * row,
                static_cast<std::size_t>(run.count) * row, cudaMemcpyDeviceToDevice, stream));
        }
        for (int layer = 0; layer < Text::layers; ++layer) {
            if (Text::is_global(layer)) {
                run_layer<true>(model.global[static_cast<std::size_t>(Text::global_index(layer))],
                                layer, Text::global_index(layer), span, b);
            } else {
                run_layer<false>(
                    model.sliding[static_cast<std::size_t>(Text::sliding_index(layer))], layer,
                    Text::sliding_index(layer), span, b);
            }
            if (observer != nullptr) { observer->layer_output(layer, b.x); }
            if (span.tap_columns > 0) {
                for (int tap = 0; tap < Assistant::taps; ++tap) {
                    if (Assistant::target_layer_ids[static_cast<std::size_t>(tap)] == layer) {
                        copy_tap(span, b.x, tap);
                    }
                }
            }
        }
    }

    template <bool kGlobal>
    void run_layer(const Layer& w, int layer, int slot, const SpanControl& span, SpanBuffers& b) {
        cudaStream_t stream    = device.stream;
        const std::int32_t t   = span.width * span.batch;
        const ops::TokenInt8 x = token_int8<Text>(b, kD, t);

        // Attention: centered input norm into the token codec, the four projections, the
        // weightless q/k norm with the query multiplier (and RoPE on sliding layers).
        // A verify span's sliding K/V lands in the pending rows: the next round commits the
        // accepted columns (layout.h AssistantLayout).
        const bool pending = !kGlobal && span.deferred_commit;
        Tensor key         = pending ? pending_plane(slot, false, span.batch) : b.k;
        Tensor value       = pending ? pending_plane(slot, true, span.batch) : b.v;
        // A corrected leaf reads the BF16 matrix its INT8 codec encodes. Each lands in a span
        // buffer that is free at that point of the layer: `projected` until the output
        // projection writes it and again before the down projection does, `q` once attention
        // has read it.
        const auto* lora = lora_layer(layer);
        lora_leaf(
            span,
            [&] {
                ops::rmsnorm_token_int8(b.x, w.input_norm, kEps, true, x, nullptr, stream);
                Variant::project_attention(w.attention, x, b.q, key, value, b.gate, stream);
            },
            [&] {
                ops::rmsnorm_token_int8(b.x, w.input_norm, kEps, true, x, &b.projected, stream);
                Variant::project_attention_lora(
                    w.attention, x, b.projected,
                    lora_group(span, {&lora->query, &lora->key, &lora->value, &lora->gate},
                               {Text::query_size, Text::kv_size, Text::kv_size, Text::query_size},
                               kD),
                    span.adapters, b.q, key, value, b.gate, workspace, stream);
            });
        Tensor q4 = b.q.view({Text::head_dim, Text::query_heads, span.width, span.batch});
        Tensor k4 = key.view({Text::head_dim, Text::kv_heads, span.width, span.batch});
        Tensor v4 = value.view({Text::head_dim, Text::kv_heads, span.width, span.batch});
        ops::qk_rmsnorm_rope(span.positions, kEps, Text::query_scale,
                             kGlobal ? 0.0F : Text::rope_theta, q4, k4, stream);
        Tensor out4 = b.attention.view({Text::head_dim, Text::query_heads, span.width, span.batch});
        if (span.segments.data != nullptr) {
            // A decision branch pass: every segment continues the committed state on its own,
            // and nothing is written to the rings or pages.
            const Tensor q3 = b.q.view({Text::head_dim, Text::query_heads, t});
            const Tensor k3 = key.view({Text::head_dim, Text::kv_heads, t});
            const Tensor v3 = value.view({Text::head_dim, Text::kv_heads, t});
            Tensor out3     = b.attention.view({Text::head_dim, Text::query_heads, t});
            if constexpr (kGlobal) {
                ops::gqa_attention_segmented(q3, k3, v3, span.segments, span.selectors,
                                             span.segment_prefix, kScale, global_view(slot),
                                             workspace, out3, stream);
            } else {
                ops::causal_swa_segmented(
                    q3, k3, v3, span.segments, span.selectors, span.segment_prefix, kScale,
                    rings->layer_view(static_cast<std::uint32_t>(slot)), workspace, out3, stream);
            }
        } else if constexpr (kGlobal) {
            ops::gqa_attention(q4, k4, v4, span.positions, span.valid_columns, span.selectors,
                               kScale, global_view(slot), global_envelope(span.max_visible),
                               workspace, out4, stream);
        } else {
            const CyclicKVCacheLayerView ring = rings->layer_view(static_cast<std::uint32_t>(slot));
            ops::causal_swa(q4, k4, v4, span.positions, span.valid_columns, span.selectors, kScale,
                            ring, workspace, out4, stream);
            if (!pending) { commit_ring(span, k4, v4, ring); }
        }

        // Gated output projection and the post-attention residual.
        const ops::TokenInt8 gated = token_int8<Text>(b, Text::query_size, t);
        lora_leaf(
            span,
            [&] {
                ops::sigmoid_gate_token_int8(b.attention, b.gate, gated, nullptr, stream);
                Variant::project_output(w.attention, gated, b.projected, stream);
            },
            [&] {
                ops::sigmoid_gate_token_int8(b.attention, b.gate, gated, &b.q, stream);
                Variant::project_output_lora(
                    w.attention, gated, b.q,
                    lora_group(span, {&lora->output}, {kD}, Text::query_size), span.adapters,
                    b.projected, workspace, stream);
            });
        ops::centered_rmsnorm_add(b.projected, w.post_attention_norm, kPostEps, b.x, stream);

        // Dense SwiGLU feed-forward and the post-feed-forward residual.
        const ops::TokenInt8 product = token_int8<Text>(b, Text::intermediate, t);
        lora_leaf(
            span,
            [&] {
                ops::rmsnorm_token_int8(b.x, w.pre_feedforward_norm, kEps, true, x, nullptr,
                                        stream);
                Variant::feed_forward(w.feed_forward, x, b.mlp, product, b.projected, stream);
            },
            [&] {
                ops::rmsnorm_token_int8(b.x, w.pre_feedforward_norm, kEps, true, x, &b.projected,
                                        stream);
                Variant::feed_forward_lora(
                    w.feed_forward, x, b.projected,
                    lora_group(span, {&lora->mlp_gate, &lora->mlp_up},
                               {Text::intermediate, Text::intermediate}, kD),
                    lora_group(span, {&lora->mlp_down}, {kD}, Text::intermediate), span.adapters,
                    b.mlp, product, b.projected, workspace, stream);
            });
        ops::centered_rmsnorm_add(b.projected, w.post_feedforward_norm, kPostEps, b.x, stream);
    }

    // The LoRA mode of a decode or DFlash-2 round: both sides while a decode graph of an Engine
    // with a pool is captured; otherwise the corrected leaves exactly when a staged row selects an
    // adapter, so a round of base rows runs the base leaves and pays no selector cost.
    [[nodiscard]] LoraMode round_lora_mode() const noexcept {
        if (!model.lora) { return LoraMode::Off; }
        if (capturing != nullptr) { return LoraMode::Switched; }
        return round_adapters ? LoraMode::On : LoraMode::Off;
    }

    // The adapter sites of Text layer `layer`; null without a pool.
    [[nodiscard]] const auto* lora_layer(int layer) const noexcept {
        return model.lora ? &model.lora->layers[static_cast<std::size_t>(layer)] : nullptr;
    }

    // One LoRA leaf call: the base leaf under Off, the corrected leaf under On, and both under
    // Switched, as the off and on sides of the capturing definition's switch. A corrected or
    // switched side runs in its own scope of the workspace, so either side starts at the same
    // offset and the leaf's scratch is released before the layer's next Op.
    template <class Base, class Corrected>
    void lora_leaf(const SpanControl& span, Base&& base, Corrected&& corrected) {
        switch (span.lora) {
        case LoraMode::Off:
            base();
            return;
        case LoraMode::On: {
            auto scope = workspace.scope();
            corrected();
            return;
        }
        case LoraMode::Switched:
            capturing->capture_switched(false, [&] {
                auto scope = workspace.scope();
                base();
            });
            capturing->capture_switched(true, [&] {
                auto scope = workspace.scope();
                corrected();
            });
            return;
        }
    }

    // The banked sites of one LoRA leaf call, site i with rows[i] outputs over `columns` inputs. A
    // prefill span's occupant is fixed while its lane executes, so the call evaluates only the
    // sites that adapter trained, at its own rank; an untrained site stays null. A decode or
    // verify round's selectors are device-resident and its graph replays across occupants, so it
    // evaluates every site at the bank rank; an untrained site of a slot holds zeros there.
    [[nodiscard]] ops::LoraGroup
    lora_group(const SpanControl& span,
               std::initializer_list<const runtime::lora::SiteWeights*> sites,
               std::initializer_list<std::int32_t> rows, std::int32_t columns) const {
        const auto& bank = *model.lora;
        ops::LoraGroup group;
        group.rank          = span.occupant != nullptr ? span.occupant->rank : bank.rank;
        group.stored_rank   = bank.rank;
        group.adapter_count = static_cast<std::int32_t>(bank.slots);
        group.site_count    = static_cast<std::int32_t>(sites.size());
        auto row            = rows.begin();
        std::size_t index   = 0;
        for (const runtime::lora::SiteWeights* site : sites) {
            if (site->present() &&
                (span.occupant == nullptr || span.occupant->inventory.groups.at(site->group))) {
                group.sites[index] = ops::LoraSite{.a                = site->a.data,
                                                   .b                = site->b.data,
                                                   .n                = *row,
                                                   .k                = columns,
                                                   .a_adapter_stride = site->a_adapter_stride,
                                                   .b_adapter_stride = site->b_adapter_stride};
            }
            ++row;
            ++index;
        }
        return group;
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
