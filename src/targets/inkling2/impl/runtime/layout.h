#pragma once

// Inkling2 family physical layouts: per-lane fixed state, the shared global-visit KV pool, the
// startup-fixed I/O region and the per-span workspace. One function per region serves both the
// planner (dry run) and the Program (binding), so the planned bytes are the bound bytes.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/loop_message_blend.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/relative_attention.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/types.h"
#include "runtime/contract/kv_codec.h"
#include "runtime/embedding/embedding.h"
#include "runtime/lora/slot_residency.h"
#include "targets/inkling2/impl/runtime/dspark.h"
#include <ninfer/targets/inkling2/decision.h>
#include <ninfer/targets/inkling2/lane_state.h>
#include <ninfer/targets/inkling2/schedule.h>
#include <ninfer/targets/inkling2/startup_features.h>
#include <ninfer/targets/inkling2/vision.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::inkling2::detail {

inline constexpr std::uint32_t kMaximumConcurrency = 8;
// Columns of a DSpark block, bounding every verify span.
inline constexpr std::uint32_t kDSparkBlock = 8;
// Sliding draft layers whose rings extend the target's ring cache.
inline constexpr std::uint32_t kDSparkRingLayers = 2;
// Rank of the DSpark Markov head (its folded readout's rows).
inline constexpr std::int32_t kDSparkMarkovRank = 256;

// Startup KV codec of the global visits (the sliding rings are always BF16).
using runtime::KvCodec;
using runtime::kv_codec;

[[nodiscard]] inline std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    const auto page = static_cast<std::uint32_t>(kPagedKVPageSize);
    return tokens == 0 ? 0U : 1U + (tokens - 1U) / page;
}

// Everything a sequence layout depends on, fixed at startup.
struct PlanInputs {
    std::uint32_t capacity        = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t prefill_chunk   = 0;
    KvCodec codec;
    StartupFeatures features;
    // Zero slots: no adapter bank, and the schedule never emits a LoRA launch.
    runtime::lora::StartupSlots lora;
    bool use_cuda_graph = true;

    [[nodiscard]] bool lora_enabled() const noexcept { return lora.slots != 0; }
};

// Decode-round ingress, one pinned host copy and one device mirror at a fixed address (the
// address a captured decode graph reads). Rows are compact batch rows.
struct DecodeIngress {
    std::array<std::int32_t, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    std::array<std::int32_t, kMaximumConcurrency> selectors{};
    std::array<std::int32_t, kMaximumConcurrency> conv_slots{};
    std::array<std::int32_t, kMaximumConcurrency> logical_positions{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // DSpark rounds: row b, verify column j, proposal i (all compact row order).
    std::array<std::int32_t, kMaximumConcurrency> snapshot_slots{}; // conv snapshot base slots
    std::array<std::int32_t, kMaximumConcurrency> draft_counts{};   // a W = 1 round: all one
    std::array<std::int32_t, kMaximumConcurrency * kDSparkBlock> verify_positions{}; // [W,B]: E+j
    std::array<std::int32_t, kMaximumConcurrency * kDSparkBlock> block_positions{};  // [8,B]: E+j
    std::array<std::int32_t, kMaximumConcurrency * kDSparkBlock> step_positions{};   // [B,K]: E+1+i
    // The rows' sampling parameters without penalty counts: the proposals' distributions.
    std::array<ops::SamplingConfig, kMaximumConcurrency> draft_sampling{};
    // Each span column's adapter slot (-1: base) in column order: row b's W columns at b * W.
    std::array<std::int32_t, kMaximumConcurrency * kDSparkBlock> adapter_slots{};
};

template <class Text>
struct ConvStream {
    static constexpr std::array<std::int32_t, 4> channels{Text::kv_heads * Text::head_dim,
                                                          Text::kv_heads* Text::head_dim,
                                                          Text::hidden, Text::hidden};
};

// Conv stream order of a visit: K, V, attention output, MoE output.
enum ConvStreamIndex : std::size_t {
    kConvKey       = 0,
    kConvValue     = 1,
    kConvAttention = 2,
    kConvMlp       = 3
};

// The ring cache's layers: one per sliding visit, then the drafter's sliding layers.
template <class Text>
[[nodiscard]] constexpr std::uint32_t ring_layers(const StartupFeatures& features) noexcept {
    return static_cast<std::uint32_t>(kSlidingVisits<Text>) +
           (features.dspark ? kDSparkRingLayers : 0U);
}

template <class Text>
struct PersistentLayout {
    static constexpr std::size_t kConvTensors = static_cast<std::size_t>(kVisits<Text>) * 4U;

    CyclicKVCacheLayout rings;
    PagedKVPoolLayout pool;
    std::array<TensorRegion, kConvTensors> conv{};
    TensorRegion token_counts;   // I32 [token_domain, lanes]
    // I32 [2 * prefill_chunk + 4 (+ prefill_chunk)]: tokens, positions, selector and drafter
    // controls, then with a LoRA bank each column's adapter slot.
    TensorRegion prefill_io;
    TensorRegion image_rows;     // projected BF16 rows, kept across interleaved prefill chunks
    LayoutRegion decode_ingress; // DecodeIngress
    TensorRegion blend_sync;     // I32 [kLoopMessageBlendSyncInts]: loop_message_blend counters
    // U32 (stored as I32) [experts, visits, 2]: tokens routed to each expert at each visit, prefill
    // then decode, since startup. They wrap; readers difference successive reads.
    TensorRegion route_counts;
    // With a decision head, FP32 [pointer_dim, kMaximumDecisionOptions, lanes]: the option keys of
    // each lane's long decision branch in flight, which outlive the chunk that projected them.
    TensorRegion decision_keys;
    // With a decision or embedding head, kDecisionSavedBytes per lane: the sliding rings and
    // committed conv slot a long branch overwrites, restored when the branch ends.
    LayoutRegion decision_saved;
    // ops::LogprobRecord [round_columns]: the scores of a round's readout columns.
    LayoutRegion logprob_records;
    // DSpark (see DSparkState); empty without the drafter.
    TensorRegion dspark_features;
    TensorRegion dspark_folded_weight;
    TensorRegion dspark_folded_bias;
    TensorRegion dspark_block;
    TensorRegion dspark_roots;
    TensorRegion dspark_steps;
    std::size_t bytes = 0;
};

// Readout columns of the widest round: one per lane, or a DSpark verify span per lane.
[[nodiscard]] inline std::int32_t round_columns(const PlanInputs& inputs) noexcept {
    const std::uint32_t width =
        inputs.features.dspark ? inputs.features.dspark_draft_tokens + 1U : 1U;
    return static_cast<std::int32_t>(inputs.max_concurrency * width);
}

template <class Text>
[[nodiscard]] PagedKVPoolSpec global_pool_spec(const PlanInputs& inputs,
                                               std::uint32_t page_groups) {
    const KvCodec& codec = inputs.codec;
    PagedKVPoolSpec spec;
    spec.page_group_count       = page_groups;
    spec.logical_page_capacity  = pages_for_tokens(inputs.capacity);
    spec.table_rows             = static_cast<std::int32_t>(inputs.max_concurrency);
    spec.plane_order            = PagedKVPlaneOrder::PageMajor;
    const std::int32_t head_dim = Text::head_dim;
    for (int visit = 0; visit < kGlobalVisits<Text>; ++visit) {
        const std::int32_t k_extent =
            codec.e8_root ? head_dim / 4 : (codec.packed_k ? head_dim / 2 : head_dim);
        const std::int32_t v_extent = codec.packed_v ? head_dim / 2 : head_dim;
        spec.planes.push_back({(codec.packed_k || codec.e8_root) ? DType::U8 : codec.dtype,
                               k_extent, Text::kv_heads, 256});
        spec.planes.push_back(
            {codec.packed_v ? DType::U8 : codec.dtype, v_extent, Text::kv_heads, 256});
        if (codec.quantized()) {
            const std::int32_t scales = head_dim / codec.quant_group;
            spec.planes.push_back({DType::FP16, scales, Text::kv_heads, 256});
            spec.planes.push_back({DType::FP16, scales, Text::kv_heads, 256});
        }
    }
    // The global draft layer's context K and V, BF16 under every codec, after the target planes.
    if (inputs.features.dspark) {
        spec.planes.push_back({DType::BF16, head_dim, Text::kv_heads, 256});
        spec.planes.push_back({DType::BF16, head_dim, Text::kv_heads, 256});
    }
    return spec;
}

// A lane's sliding-visit rings at a full window and its committed conv slot, the lane state of a
// decision (which never drafts).
template <class Text>
inline constexpr std::size_t kDecisionSavedBytes =
    static_cast<std::size_t>(kSlidingVisits<Text>) * 2U * Text::sliding_window *
        LaneStateGeometry<Text>::kv_row_bytes +
    LaneStateGeometry<Text>::conv_slot_bytes;

template <class Text>
[[nodiscard]] PersistentLayout<Text> plan_persistent(const PlanInputs& inputs,
                                                     std::uint32_t page_groups) {
    using Geometry = LaneStateGeometry<Text>;
    LayoutBuilder builder;
    PersistentLayout<Text> layout;
    const auto lanes = static_cast<std::int32_t>(inputs.max_concurrency);
    layout.rings     = plan_cyclic_kv_cache(builder, ring_layers<Text>(inputs.features),
                                            Geometry::ring_rows, Text::kv_heads, Text::head_dim, lanes);
    layout.pool      = plan_paged_kv_pool(builder, global_pool_spec<Text>(inputs, page_groups));
    const std::int32_t slots = lanes * static_cast<std::int32_t>(Geometry::conv_slots);
    for (std::size_t visit = 0; visit < static_cast<std::size_t>(kVisits<Text>); ++visit) {
        for (std::size_t stream = 0; stream < 4; ++stream) {
            layout.conv[visit * 4 + stream] = builder.add_tensor(
                DType::BF16,
                {ConvStream<Text>::channels[stream], Geometry::conv_state_width, slots}, 256,
                "inkling2 conv state");
        }
    }
    layout.token_counts = builder.add_tensor(DType::I32, {Text::token_domain, lanes}, 256,
                                             "inkling2 sampling token counts");
    if (inputs.features.vision && !inputs.features.dynamic_vision) {
        const int cells =
            static_cast<int>(std::min(inputs.capacity, inputs.features.vision_max_tokens));
        layout.image_rows = builder.add_tensor(DType::BF16, {Text::hidden, cells, lanes}, 256,
                                               "inkling2 projected image rows");
    }
    const std::uint32_t prefill_columns = inputs.lora_enabled() ? 3U : 2U;
    layout.prefill_io                   = builder.add_tensor(
        DType::I32, {static_cast<std::int32_t>(prefill_columns * inputs.prefill_chunk + 4)}, 256,
        "inkling2 prefill ingress");
    layout.decode_ingress = builder.add(sizeof(DecodeIngress), 256, "inkling2 decode ingress");
    layout.blend_sync     = builder.add_tensor(DType::I32, {ops::kLoopMessageBlendSyncInts}, 256,
                                               "inkling2 loop blend sync");
    layout.route_counts   = builder.add_tensor(
        DType::I32, {Text::experts, static_cast<std::int32_t>(kVisits<Text>), 2}, 256,
        "inkling2 expert route counts");
    if (inputs.lora.has_decision_head) {
        layout.decision_keys = builder.add_tensor(
            DType::FP32,
            {kDecisionPointerDim, static_cast<std::int32_t>(kMaximumDecisionOptions), lanes}, 256,
            "inkling2 decision long-branch keys");
    }
    if (inputs.lora.has_decision_head || inputs.lora.embedding_head_dim != 0) {
        layout.decision_saved =
            builder.add(static_cast<std::size_t>(lanes) * kDecisionSavedBytes<Text>, 256,
                        "inkling2 decision long-branch lane state");
    }
    layout.logprob_records =
        builder.add(sizeof(ops::LogprobRecord) * static_cast<std::size_t>(round_columns(inputs)),
                    256, "inkling2 round log probability records");
    if (inputs.features.dspark) {
        constexpr auto block = static_cast<std::int32_t>(kDSparkBlock);
        layout.dspark_features =
            builder.add_tensor(DType::BF16, {Text::hidden, lanes}, 256, "inkling2 dspark features");
        layout.dspark_folded_weight =
            builder.add_tensor(DType::BF16, {kDSparkMarkovRank, Text::vocab_rows}, 256,
                               "inkling2 dspark folded readout");
        layout.dspark_folded_bias = builder.add_tensor(DType::BF16, {Text::vocab_rows}, 256,
                                                       "inkling2 dspark folded readout bias");
        layout.dspark_block = builder.add_tensor(DType::BF16, {Text::hidden, block * lanes}, 256,
                                                 "inkling2 dspark mask block");
        layout.dspark_roots =
            builder.add_tensor(DType::I32, {lanes}, 256, "inkling2 dspark anchor columns");
        layout.dspark_steps =
            builder.add_tensor(DType::I32, {(block - 1) * lanes * (lanes + 1) / 2}, 256,
                               "inkling2 dspark proposal columns");
    }
    layout.bytes          = builder.finish(256, "inkling2 persistent state");
    return layout;
}

// Number of attention-residual stack slabs: 0 E, 1 b0 (the prelude partial), 2 c, 3 a core
// pass's last partial (the coda's fourth block), 4 the coda partial, 5 the ping-pong scratch
// partial, 6-7 the message bank [c^(p-1), P^(p-1)].
inline constexpr std::int32_t kStackSlabs  = 8;
inline constexpr std::int32_t kScratchSlab = 5;
inline constexpr std::int32_t kBankSlab    = 6;

// The per-call activations of one span of W columns for B rows (T = W * B), and its readout of
// R = `readout` columns. Allocated in this order from the workspace arena; Op workspaces follow.
struct SpanBuffers {
    Tensor stack;       // BF16 [D,T,8]
    Tensor prelude_mix; // FP32 [D,T]: layer 6's unnormed input of passes 1 and 2
    Tensor attn_mix;    // FP32 [D,T,3]
    Tensor messages;    // FP32 [D,T,4]: k, v, q, mlp
    Tensor inputs;      // BF16 [D,T,3]: q, k, v sublayer inputs
    Tensor mlp_mix;     // FP32 [D,T]
    Tensor mlp_in;      // BF16 [D,T]
    Tensor q, k_lin, v_lin, r, gate, sink, key_taps, value_taps;
    Tensor k_conv, v_conv;
    Tensor attention;                // BF16 [query_size,T]
    Tensor projected;                // BF16 [D,T]
    Tensor attn_out;                 // BF16 [D,T]
    Tensor moe;                      // BF16 [D,T]
    Tensor displaced_k, displaced_v; // BF16 [kv_size,W,B] for a ring span wider than 8 columns
    Tensor hidden;                   // BF16 [D,R]
    Tensor logits;                   // FP32 [vocab_rows,R]
    Tensor sampled;                  // I32 [R]
    // With DSpark: the drafter's taps of every column, BF16 [D,T,4] (visits 4, 22 and 40 and the
    // final normed hidden), and the draft context append's scratch.
    Tensor taps;
    DSparkContextBuffers context;
};

// A `sampled` span also allocates the readout's logits and sampled tokens; a decision span reads
// only its final hidden.
template <class Variant, class Arena>
[[nodiscard]] SpanBuffers allocate_span(Arena& arena, std::int32_t width, std::int32_t batch,
                                        std::int32_t readout, bool dspark, bool sampled) {
    using Text           = typename Variant::TextConfig;
    const std::int32_t t = width * batch;
    const std::int32_t d = Text::hidden;
    SpanBuffers out;
    out.stack       = arena.alloc(DType::BF16, {d, t, kStackSlabs});
    out.prelude_mix = arena.alloc(DType::FP32, {d, t});
    out.attn_mix    = arena.alloc(DType::FP32, {d, t, 3});
    out.messages    = arena.alloc(DType::FP32, {d, t, 4});
    out.inputs      = arena.alloc(DType::BF16, {d, t, 3});
    out.mlp_mix     = arena.alloc(DType::FP32, {d, t});
    out.mlp_in      = arena.alloc(DType::BF16, {d, t});
    out.q           = arena.alloc(DType::BF16, {Text::query_size, t});
    out.k_lin       = arena.alloc(DType::BF16, {Text::kv_size, t});
    out.v_lin       = arena.alloc(DType::BF16, {Text::kv_size, t});
    out.r           = arena.alloc(DType::BF16, {Text::relative_size, t});
    out.gate        = arena.alloc(DType::BF16, {Text::query_size, t});
    out.sink        = arena.alloc(DType::BF16, {Text::query_heads, t});
    out.key_taps    = arena.alloc(DType::BF16, {Text::dynamic_taps, t});
    out.value_taps  = arena.alloc(DType::BF16, {Text::dynamic_taps, t});
    out.k_conv      = arena.alloc(DType::BF16, {Text::kv_size, t});
    out.v_conv      = arena.alloc(DType::BF16, {Text::kv_size, t});
    out.attention   = arena.alloc(DType::BF16, {Text::query_size, t});
    out.projected   = arena.alloc(DType::BF16, {d, t});
    out.attn_out    = arena.alloc(DType::BF16, {d, t});
    out.moe         = arena.alloc(DType::BF16, {d, t});
    if (width > Text::verify_columns) {
        out.displaced_k = arena.alloc(DType::BF16, {Text::kv_size, width, batch});
        out.displaced_v = arena.alloc(DType::BF16, {Text::kv_size, width, batch});
    }
    out.hidden = arena.alloc(DType::BF16, {d, readout});
    if (sampled) {
        out.logits  = arena.alloc(DType::FP32, {Text::vocab_rows, readout});
        out.sampled = arena.alloc(DType::I32, {readout});
    }
    if (dspark) {
        out.taps    = arena.alloc(DType::BF16, {d, t, 4});
        out.context = DSpark<Variant>::allocate_context(arena, width, batch);
    }
    return out;
}

// What a sampled span or DSpark round leaves in the workspace for scoring its tokens: the FP32
// softcapped logits [vocab_rows, R] each readout column was licensed from, the licensed tokens
// I32 [R], and for a DSpark round the rows' licensed counts I32 [B], R = W * B column-major by row.
// They lie in the arena prefix [0, reserved).
//
// Rule: nothing reuses that prefix before the round ends. A round body leaves the workspace empty,
// so the token_logprobs Op that scores the round afterwards first allocates `reserved` bytes and
// takes its scratch above them; the next round starts only after the host synchronizes. A
// captured round's addresses are the replayed ones (the workspace is empty at capture and at
// every round), so the view recorded at capture serves every replay.
struct RoundReadout {
    Tensor logits;
    Tensor tokens;
    Tensor counts; // empty for a W = 1 span
    std::int32_t width   = 1;
    std::size_t reserved = 0;
};

// One DSpark round's buffers that live from the proposal through acceptance (B rows, K proposals,
// W = K + 1 verify columns).
struct SpeculativeBuffers {
    Tensor drafts;          // I32 [B,K], step-major
    Tensor draft_logits;    // BF16 [vocab_rows,B,K], step-major
    Tensor verify_ids;      // I32 [W,B]
    Tensor licensed_tokens; // I32 [W,B]
    Tensor licensed_counts; // I32 [B]
    Tensor accepted;        // I32 [B]
};

template <class Variant, class Arena>
[[nodiscard]] SpeculativeBuffers allocate_speculative(Arena& arena, std::int32_t drafts,
                                                      std::int32_t batch) {
    using Text = typename Variant::TextConfig;
    SpeculativeBuffers out;
    out.drafts          = arena.alloc(DType::I32, {batch, drafts});
    out.draft_logits    = arena.alloc(DType::BF16, {Text::vocab_rows, batch, drafts});
    out.verify_ids      = arena.alloc(DType::I32, {drafts + 1, batch});
    out.licensed_tokens = arena.alloc(DType::I32, {drafts + 1, batch});
    out.licensed_counts = arena.alloc(DType::I32, {batch});
    out.accepted        = arena.alloc(DType::I32, {batch});
    return out;
}

// The largest Op workspace that follows one span shape's buffers.
template <class Variant>
[[nodiscard]] std::size_t span_op_bytes(const PlanInputs& inputs, std::int32_t width,
                                        std::int32_t batch, std::int32_t readout) {
    using Text         = typename Variant::TextConfig;
    const auto visible = static_cast<int>(inputs.capacity);
    const auto rank           = static_cast<std::int32_t>(inputs.lora.sizing_rank);
    const std::int32_t tokens = width * batch;
    const std::size_t lora    = inputs.lora_enabled()
                                    ? ops::lora_delta_add_workspace_capacity_bytes(
                                       rank, ops::kMaximumLoraSites, tokens, tokens)
                                    : 0;
    // Scoring a sampled readout takes whole rows of at most kTokenLogprobsMaxColumns per call.
    const std::size_t logprobs = ops::token_logprobs_workspace_capacity_bytes(
        Text::token_domain, 1, std::min(readout, ops::kTokenLogprobsMaxColumns));
    return std::max({ops::relative_attention_workspace_bytes(true, visible, width, batch),
                     ops::relative_attention_workspace_bytes(false, visible, width, batch),
                     Variant::post_mixer_workspace_bytes(tokens, inputs.lora_enabled() ? rank : 0),
                     ops::sampling_workspace_capacity_bytes(Text::token_domain, readout, readout),
                     logprobs, lora});
}

// Workspace one span shape needs: its buffers plus the largest Op workspace that follows them.
template <class Variant>
[[nodiscard]] std::size_t span_workspace_bytes(const PlanInputs& inputs, std::int32_t width,
                                               std::int32_t batch, std::int32_t readout) {
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Variant>(builder, width, batch, readout, inputs.features.dspark, true);
    return builder.peak_bytes(256) + span_op_bytes<Variant>(inputs, width, batch, readout) + 4096U;
}

// Workspace of one DSpark round of B rows: the round's buffers, then the proposal and, after it,
// the verify span with its acceptance.
template <class Variant>
[[nodiscard]] std::size_t speculative_workspace_bytes(const PlanInputs& inputs,
                                                      std::int32_t batch) {
    using Text               = typename Variant::TextConfig;
    const auto drafts        = static_cast<std::int32_t>(inputs.features.dspark_draft_tokens);
    const std::int32_t width = drafts + 1;
    WorkspaceLayoutBuilder builder;
    (void)allocate_speculative<Variant>(builder, drafts, batch);
    {
        auto scope = builder.scope();
        (void)DSpark<Variant>::allocate_propose(builder, drafts, batch);
        (void)builder.alloc_bytes(std::max<std::size_t>(
            1,
            DSpark<Variant>::propose_op_bytes(static_cast<std::int32_t>(inputs.capacity), batch)));
    }
    {
        auto scope = builder.scope();
        (void)allocate_span<Variant>(builder, width, batch, width * batch, true, true);
        (void)builder.alloc_bytes(
            std::max<std::size_t>({1, span_op_bytes<Variant>(inputs, width, batch, width * batch),
                                   ops::speculative_accept_block_drafts_workspace_capacity_bytes(
                                       Text::token_domain, drafts, batch)}));
    }
    return builder.peak_bytes(256) + 4096U;
}

// One decision unit's pointer-head scratch, allocated after its span's buffers: the readout column
// tables, the gathered BF16 readouts, their FP32 projections and the option probabilities.
struct DecisionHeadScratch {
    Tensor query_columns; // I32 [chunk]
    Tensor key_columns;   // I32 [keys]
    Tensor questions;     // I32 [3, chunk]: decide column, first key, key count
    Tensor query_hidden;  // BF16 [D, chunk]
    Tensor key_hidden;    // BF16 [D, keys]
    Tensor queries;       // FP32 [P, chunk]
    Tensor keys;          // FP32 [P, keys]
    Tensor probabilities; // FP32 [keys]
};

template <class Variant, class Arena>
[[nodiscard]] DecisionHeadScratch allocate_decision_head(Arena& arena, std::int32_t chunk) {
    using Text                     = typename Variant::TextConfig;
    constexpr std::int32_t pointer = Variant::DecisionConfig::pointer_dim;
    const std::int32_t keys = std::max(chunk, static_cast<std::int32_t>(kMaximumDecisionOptions));
    DecisionHeadScratch out;
    out.query_columns = arena.alloc(DType::I32, {chunk});
    out.key_columns   = arena.alloc(DType::I32, {keys});
    out.questions     = arena.alloc(DType::I32, {3, chunk});
    out.query_hidden  = arena.alloc(DType::BF16, {Text::hidden, chunk});
    out.key_hidden    = arena.alloc(DType::BF16, {Text::hidden, keys});
    out.queries       = arena.alloc(DType::FP32, {pointer, chunk});
    out.keys          = arena.alloc(DType::FP32, {pointer, keys});
    out.probabilities = arena.alloc(DType::FP32, {keys});
    return out;
}

// One embedding unit's head scratch, allocated after its span's buffers: the readout columns, the
// gathered BF16 readouts and their FP32 head outputs at the pool's largest D.
struct EmbeddingHeadScratch {
    Tensor columns; // I32 [readouts]
    Tensor hidden;  // BF16 [D, readouts]
    Tensor vectors; // FP32 [dim, readouts]
};

// Items of one embedding pass: the pass width, capped by the head scratch.
[[nodiscard]] inline std::int32_t embedding_readouts(std::uint32_t prefill_chunk) {
    return static_cast<std::int32_t>(
        std::min(prefill_chunk, runtime::embedding::kMaxReadoutsPerPass));
}

template <class Variant, class Arena>
[[nodiscard]] EmbeddingHeadScratch allocate_embedding_head(Arena& arena, std::int32_t readouts,
                                                           std::int32_t dim) {
    using Text = typename Variant::TextConfig;
    EmbeddingHeadScratch out;
    out.columns = arena.alloc(DType::I32, {readouts});
    out.hidden  = arena.alloc(DType::BF16, {Text::hidden, readouts});
    out.vectors = arena.alloc(DType::FP32, {dim, readouts});
    return out;
}

// Workspace of one decision unit of at most `prefill_chunk` columns: a state chunk or long-branch
// chunk (the ordinary prefill visits) or a branch pass (the segmented attention over private
// branch K/V), then the pointer head over the span's final hidden.
template <class Variant>
[[nodiscard]] std::size_t decision_workspace_bytes(const PlanInputs& inputs) {
    using Text           = typename Variant::TextConfig;
    const auto chunk     = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto visible   = static_cast<int>(inputs.capacity);
    const auto rank      = static_cast<std::int32_t>(inputs.lora.sizing_rank);
    const int frontier   = std::min(visible, ops::kRelativeAttentionMaxContext - chunk);
    const KvCodec& codec = inputs.codec;
    const PagedKVBatchLayerView paged{.head_dim     = Text::head_dim,
                                      .num_kv_heads = Text::kv_heads,
                                      .dtype        = codec.dtype,
                                      .quant_group  = codec.quant_group,
                                      .packed_v     = codec.packed_v,
                                      .rotate_k     = codec.rotate_k,
                                      .rotate_v     = codec.rotate_v,
                                      .packed_k     = codec.packed_k,
                                      .e8_root      = codec.e8_root};
    const auto segmented = [&](const ops::RelativeSegmentedState& state, bool sliding) {
        WorkspaceLayoutBuilder own;
        (void)ops::allocate_relative_segmented_kv(own, state, chunk);
        return own.peak_bytes(256) +
               ops::relative_attention_segmented_workspace_bytes(sliding, frontier, chunk);
    };
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Variant>(builder, chunk, 1, chunk, false, false);
    {
        auto scope = builder.scope();
        (void)builder.alloc_bytes(
            std::max({ops::relative_attention_workspace_bytes(true, visible, chunk, 1),
                      ops::relative_attention_workspace_bytes(false, visible, chunk, 1),
                      segmented(CyclicKVCacheLayerView{}, true), segmented(paged, false),
                      Variant::post_mixer_workspace_bytes(chunk, rank),
                      ops::lora_delta_add_workspace_capacity_bytes(rank, ops::kMaximumLoraSites,
                                                                   chunk, chunk)}));
    }
    if (inputs.lora.has_decision_head) {
        auto scope = builder.scope();
        (void)allocate_decision_head<Variant>(builder, chunk);
    }
    if (inputs.lora.embedding_head_dim != 0) {
        auto scope = builder.scope();
        (void)allocate_embedding_head<Variant>(
            builder, embedding_readouts(inputs.prefill_chunk),
            static_cast<std::int32_t>(inputs.lora.embedding_head_dim));
    }
    return builder.peak_bytes(256) + 4096U;
}

inline std::size_t encoder_workspace(const PlanInputs& inputs) {

    if (inputs.features.vision) {
        const int cells =
            static_cast<int>(std::min(inputs.capacity, inputs.features.vision_max_tokens));
        WorkspaceLayoutBuilder upload;
        (void)upload.alloc(DType::BF16, {1200, 4 * cells});
        return upload.peak_bytes(256) + vision_workspace_bytes(2, 2 * cells);
    }
    return 0;
}

template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    const auto chunk        = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto lanes        = static_cast<std::int32_t>(inputs.max_concurrency);
    const auto vision_bytes = inputs.features.dynamic_vision ? 0U : encoder_workspace(inputs);
    std::size_t speculative = 0;
    if (inputs.features.dspark) {
        for (std::int32_t batch = 1; batch <= lanes; ++batch) {
            speculative =
                std::max(speculative, speculative_workspace_bytes<Variant>(inputs, batch));
        }
    }
    // Decisions and embeddings run only with a LoRA bank, whose slots carry their heads.
    const std::size_t decision =
        inputs.lora.has_decision_head || inputs.lora.embedding_head_dim != 0
            ? decision_workspace_bytes<Variant>(inputs)
            : 0;
    return std::max({span_workspace_bytes<Variant>(inputs, chunk, 1, 1),
                     span_workspace_bytes<Variant>(inputs, 1, lanes, lanes), vision_bytes,
                     speculative, decision});
}

} // namespace ninfer::targets::inkling2::detail
