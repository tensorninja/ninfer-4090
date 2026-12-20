#pragma once

// Muse Glimmer family physical layouts: per-lane sliding rings, the shared global-layer KV pool,
// the startup-fixed I/O region and the per-span workspace. One function per region serves both
// the planner (dry run) and the Program (binding), so the planned bytes are the bound bytes.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_layers.h"
#include "ninfer/ops/affine_linear.h"
#include "ninfer/ops/candidate_path.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/swa.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/types.h"
#include "runtime/contract/kv_codec.h"
#include "runtime/embedding/embedding.h"
#include "runtime/lora/slot_residency.h"
#include <ninfer/targets/muse_glimmer/decision.h>
#include <ninfer/targets/muse_glimmer/startup_features.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::targets::muse_glimmer::detail {

inline constexpr std::uint32_t kMaximumConcurrency = 8;
// Every Muse sampler and score readout ranks the 64 best candidates: the checkpoint's default
// top_k is 64.
inline constexpr ops::SamplerCandidates kCandidates = ops::SamplerCandidates::Top64;

using runtime::KvCodec;
using runtime::kv_codec;

[[nodiscard]] inline std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    const auto page = static_cast<std::uint32_t>(kPagedKVPageSize);
    return tokens == 0 ? 0U : 1U + (tokens - 1U) / page;
}

// Byte geometry of the fixed state one lane owns. Sliding layer p lives at ring row p % 2048
// (the causal_swa ring); a round reads the committed rows [L - 2047, L) and commits its own K/V
// after attention, so the ring needs no verify slack. Global layers keep their KV in the shared
// paged pool and are accounted per page.
template <class Text>
struct LaneStateGeometry {
    static constexpr std::uint32_t ring_rows = ops::kCausalSwaWindow;
    // Committed rows a later query can read: the window minus the query itself.
    static constexpr std::uint32_t window_rows = ring_rows - 1U;
    static constexpr std::size_t kv_row_bytes  = static_cast<std::size_t>(Text::head_dim) * 2U;
    static constexpr std::size_t ring_bytes = static_cast<std::size_t>(Text::sliding_layers) * 2U *
                                              Text::kv_heads * ring_rows * kv_row_bytes;
    static_assert(Text::sliding_window == ops::kCausalSwaWindow);
};

// Everything a sequence layout depends on, fixed at startup.
struct PlanInputs {
    std::uint32_t capacity        = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t prefill_chunk   = 0;
    KvCodec codec;
    StartupFeatures features;
    bool use_cuda_graph = true;
    // The adapter bank's slots and sizing rank; zero slots without a pool, and then no LoRA leaf
    // is emitted and no LoRA workspace planned.
    runtime::lora::StartupSlots lora;
};

// A DFlash-2 round verifies the anchor and K <= 15 drafts: W = K + 1 <= 16 columns per row.
inline constexpr std::int32_t kMaximumRoundColumns = 16;
inline constexpr std::size_t kRoundCells =
    static_cast<std::size_t>(kMaximumRoundColumns) * kMaximumConcurrency;

// Decode-round ingress, one pinned host copy and one device mirror at a fixed address (the
// address a captured decode graph reads). Rows are compact batch rows.
struct DecodeIngress {
    // A plain round: the token, its position (the execution frontier) and lane of each row. A
    // DFlash-2 round reads the same three as the anchor, its position L and the lane.
    std::array<std::int32_t, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    std::array<std::int32_t, kMaximumConcurrency> selectors{};
    // Ring commit counts of a W = 1 round: all one.
    std::array<std::int32_t, kMaximumConcurrency> commit_counts{};
    std::array<std::int32_t, kMaximumConcurrency> logical_positions{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // The bank slot of each row's adapter, -1 for the base weights. A DFlash-2 round's entry
    // covers the row's W verify columns.
    std::array<std::int32_t, kMaximumConcurrency> adapters{};

    // DFlash-2 rounds (W is the engine's fixed round width; [W,B] arrays are column-major with
    // stride W per row).
    std::array<std::int32_t, kMaximumConcurrency> valid_columns{}; // V: verified columns
    std::array<std::int32_t, kMaximumConcurrency> draft_extents{}; // V - 1
    std::array<std::int32_t, kMaximumConcurrency> block_columns{}; // the drafter block: 16
    // The previous round's pending row holding this row's lane's target taps, and the context
    // positions [start, end) they cover (start == end: none).
    std::array<std::int32_t, kMaximumConcurrency> feature_rows{};
    std::array<std::int32_t, kMaximumConcurrency> context_starts{};
    std::array<std::int32_t, kMaximumConcurrency> context_ends{};
    std::array<std::int32_t, kRoundCells> verify_positions{}; // [W,B]: L + min(i, V - 1)
    // Indexed by the previous round's rows: each pending row's lane, the columns of it that
    // commit to the sliding rings (zero: none) and their positions [W,8].
    std::array<std::int32_t, kMaximumConcurrency> commit_lanes{};
    std::array<std::int32_t, kMaximumConcurrency> pending_counts{};
    std::array<std::int32_t, kRoundCells> commit_positions{};
};

// Prefill ingress (I32): tokens [chunk], positions [chunk], then the selector, the ring commit
// count of the chunk, the number of its columns that append to the assistant's context and the
// bank slot of the lane's adapter; then a decision pass's segment table [2, S <= chunk].
[[nodiscard]] inline std::int32_t prefill_io_ints(std::uint32_t prefill_chunk) noexcept {
    return static_cast<std::int32_t>(4U * prefill_chunk + 4U);
}

// The DFlash-2 state. The assistant's context rings hold its per-layer K/V of the target taps
// below each lane's frontier (8 heads, the 2048-row window). A round's verified columns stay
// pending until the next round knows how many the executor accepted: their sliding-layer K/V
// (committing them in-round would overwrite ring rows a shorter acceptance still reads) and
// their target taps, both indexed by the round's batch row.
struct AssistantLayout {
    CyclicKVCacheLayout rings;
    TensorRegion pending_kv;       // BF16 [kv_size, W, 8, 2 * sliding_layers]: K, V per layer
    TensorRegion pending_features; // BF16 [taps * hidden, W, 8]
    LayoutRegion flush_ingress;    // DecodeIngress of an eager flush
};

template <class Text>
struct PersistentLayout {
    CyclicKVCacheLayout rings;
    PagedKVPoolLayout pool;
    TensorRegion token_counts;   // I32 [vocab_rows, lanes]
    TensorRegion prefill_io;     // I32 [prefill_io_ints]
    LayoutRegion decode_ingress; // DecodeIngress
    // ops::LogprobRecord [lanes * W]: the scores of a round's readout columns.
    LayoutRegion logprob_records;
    std::optional<AssistantLayout> assistant;
    // With a decision head, FP32 [pointer_dim, kMaximumDecisionOptions, lanes]: the option keys of
    // each lane's long branch, projected chunk by chunk.
    std::optional<TensorRegion> decision_keys;
    std::size_t bytes = 0;
};

// Columns of one decode round per row: 1, or the anchor and the drafts of a DFlash-2 round.
[[nodiscard]] inline std::int32_t round_width(const PlanInputs& inputs) noexcept {
    return inputs.features.assistant
               ? static_cast<std::int32_t>(inputs.features.assistant_draft_tokens) + 1
               : 1;
}

// Planes per global layer: K and V codes, then for fq4g32 their (scale, offset) metadata.
[[nodiscard]] inline std::size_t planes_per_global_layer(const KvCodec& codec) noexcept {
    return codec.fractional_q4 ? 4U : 2U;
}

template <class Text>
[[nodiscard]] PagedKVPoolSpec global_pool_spec(const PlanInputs& inputs,
                                               std::uint32_t page_groups) {
    const KvCodec& codec = inputs.codec;
    PagedKVPoolSpec spec;
    spec.page_group_count      = page_groups;
    spec.logical_page_capacity = pages_for_tokens(inputs.capacity);
    spec.table_rows            = static_cast<std::int32_t>(inputs.max_concurrency);
    spec.plane_order           = PagedKVPlaneOrder::PageMajor;
    for (int layer = 0; layer < Text::global_layers; ++layer) {
        if (codec.fractional_q4) {
            // U8 codes [D/2], FP16 (scale, offset) per 32-element group [2*D/32].
            constexpr std::int32_t meta = 2 * Text::head_dim / kPagedKVFractionalQ4Group;
            spec.planes.push_back({DType::U8, Text::head_dim / 2, Text::kv_heads, 256});
            spec.planes.push_back({DType::U8, Text::head_dim / 2, Text::kv_heads, 256});
            spec.planes.push_back({DType::FP16, meta, Text::kv_heads, 256});
            spec.planes.push_back({DType::FP16, meta, Text::kv_heads, 256});
        } else {
            spec.planes.push_back({DType::BF16, Text::head_dim, Text::kv_heads, 256});
            spec.planes.push_back({DType::BF16, Text::head_dim, Text::kv_heads, 256});
        }
    }
    return spec;
}

template <class Text, class Assistant>
[[nodiscard]] PersistentLayout<Text> plan_persistent(const PlanInputs& inputs,
                                                     std::uint32_t page_groups) {
    using Geometry = LaneStateGeometry<Text>;
    LayoutBuilder builder;
    PersistentLayout<Text> layout;
    const auto lanes    = static_cast<std::int32_t>(inputs.max_concurrency);
    const auto width    = round_width(inputs);
    layout.rings        = plan_cyclic_kv_cache(builder, Text::sliding_layers, Geometry::ring_rows,
                                               Text::kv_heads, Text::head_dim, lanes);
    layout.pool         = plan_paged_kv_pool(builder, global_pool_spec<Text>(inputs, page_groups));
    layout.token_counts = builder.add_tensor(DType::I32, {Text::vocab_rows, lanes}, 256,
                                             "muse glimmer sampling token counts");
    layout.prefill_io = builder.add_tensor(DType::I32, {prefill_io_ints(inputs.prefill_chunk)}, 256,
                                           "muse glimmer prefill ingress");
    layout.decode_ingress = builder.add(sizeof(DecodeIngress), 256, "muse glimmer decode ingress");
    layout.logprob_records =
        builder.add(sizeof(ops::LogprobRecord) * static_cast<std::size_t>(lanes * width), 256,
                    "muse glimmer round log probability records");
    if (inputs.features.assistant) {
        constexpr auto rows = static_cast<std::int32_t>(kMaximumConcurrency);
        static_assert(Assistant::sliding_window == static_cast<int>(Geometry::ring_rows));
        AssistantLayout& assistant = layout.assistant.emplace();
        assistant.rings =
            plan_cyclic_kv_cache(builder, Assistant::layers, Assistant::sliding_window,
                                 Assistant::kv_heads, Assistant::head_dim, lanes);
        assistant.pending_kv =
            builder.add_tensor(DType::BF16, {Text::kv_size, width, rows, 2 * Text::sliding_layers},
                               256, "muse glimmer pending sliding K/V");
        assistant.pending_features =
            builder.add_tensor(DType::BF16, {Assistant::taps * Text::hidden, width, rows}, 256,
                               "muse glimmer pending assistant taps");
        assistant.flush_ingress =
            builder.add(sizeof(DecodeIngress), 256, "muse glimmer assistant flush ingress");
    }
    if (inputs.lora.has_decision_head) {
        layout.decision_keys = builder.add_tensor(
            DType::FP32,
            {kDecisionPointerDim, static_cast<std::int32_t>(kMaximumDecisionOptions), lanes}, 256,
            "muse glimmer decision long-branch keys");
    }
    layout.bytes = builder.finish(256, "muse glimmer persistent state");
    return layout;
}

// The per-call activations of one span of W columns for B rows (T = W * B) and its readout of
// R = `readout` columns. Allocated in this order from the workspace arena; Op workspaces follow.
struct SpanBuffers {
    Tensor x; // BF16 [D,T]: the residual stream
    // Token INT8 codec of the widest projection input (K = intermediate); each producer views
    // its own K.
    Tensor codes;     // I8 [intermediate,T]
    Tensor scales;    // FP16 [T]
    Tensor sums;      // I32 [T * intermediate / 256]
    Tensor q, k, v;   // BF16 [query_size,T], [kv_size,T], [kv_size,T]
    Tensor gate;      // BF16 [query_size,T]
    Tensor attention; // BF16 [query_size,T]
    Tensor projected; // BF16 [D,T]: o_proj or down_proj output
    Tensor mlp;       // BF16 [intermediate,T]: SwiGLU product
    Tensor head;      // BF16 [vocab_rows,R]
    Tensor logits;    // FP32 [vocab_rows,R]
    Tensor sampled;   // I32 [R]
};

template <class Variant, class Arena>
[[nodiscard]] SpanBuffers allocate_span(Arena& arena, std::int32_t width, std::int32_t batch,
                                        std::int32_t readout) {
    using Text           = typename Variant::TextConfig;
    const std::int32_t t = width * batch;
    SpanBuffers out;
    out.x         = arena.alloc(DType::BF16, {Text::hidden, t});
    out.codes     = arena.alloc(DType::I8, {Text::intermediate, t});
    out.scales    = arena.alloc(DType::FP16, {t});
    out.sums      = arena.alloc(DType::I32, {t * (Text::intermediate / Text::weight_group)});
    out.q         = arena.alloc(DType::BF16, {Text::query_size, t});
    out.k         = arena.alloc(DType::BF16, {Text::kv_size, t});
    out.v         = arena.alloc(DType::BF16, {Text::kv_size, t});
    out.gate      = arena.alloc(DType::BF16, {Text::query_size, t});
    out.attention = arena.alloc(DType::BF16, {Text::query_size, t});
    out.projected = arena.alloc(DType::BF16, {Text::hidden, t});
    out.mlp       = arena.alloc(DType::BF16, {Text::intermediate, t});
    out.head      = arena.alloc(DType::BF16, {Text::vocab_rows, readout});
    out.logits    = arena.alloc(DType::FP32, {Text::vocab_rows, readout});
    out.sampled   = arena.alloc(DType::I32, {readout});
    return out;
}

// The token INT8 view of a span's codec buffers for `columns` tokens at width `k`.
template <class Text>
[[nodiscard]] ops::TokenInt8 token_int8(const SpanBuffers& b, std::int32_t k,
                                        std::int32_t columns) {
    return ops::TokenInt8{.codes  = Tensor(b.codes.data, DType::I8, {k, columns}),
                          .scales = Tensor(b.scales.data, DType::FP16, {columns}),
                          .sums =
                              Tensor(b.sums.data, DType::I32, {columns, k / Text::weight_group})};
}

// What a sampled span leaves in the workspace for scoring its tokens: the FP32 softcapped logits
// [vocab_rows, R] each readout column was sampled from and the sampled tokens I32 [R], in the
// arena prefix [0, reserved). Nothing reuses that prefix before the round ends: a round body
// leaves the workspace empty, so the token_logprobs Op that scores it afterwards first allocates
// `reserved` bytes and takes its scratch above them. A captured round's addresses are the replayed
// ones (the workspace is empty at capture and at every round), so the view recorded at capture
// serves every replay.
// A DFlash-2 round's readout is every verified column (W per row, C = W * B), its tokens are the
// licensed tokens [W,B] and `counts` [B] the licensed count of each row.
struct RoundReadout {
    Tensor logits;
    Tensor tokens;
    Tensor counts;
    std::int32_t cols_per_row = 1;
    std::size_t reserved      = 0;
};

// ------------------------------------------------------------------ DFlash-2 buffers

// A round's device results after the span buffers: the licensed counts and accepted drafts [B],
// the target verify ids [W,B] and the drafts [K,B].
struct RoundTail {
    Tensor counts;
    Tensor accepted;
    Tensor verify_ids;
    Tensor drafts;
};

template <class Arena>
[[nodiscard]] RoundTail allocate_round_tail(Arena& arena, std::int32_t width, std::int32_t batch) {
    RoundTail out;
    out.counts     = arena.alloc(DType::I32, {batch});
    out.accepted   = arena.alloc(DType::I32, {batch});
    out.verify_ids = arena.alloc(DType::I32, {width, batch});
    out.drafts     = arena.alloc(DType::I32, {width - 1, batch});
    return out;
}

// One context append of `columns` tap columns: the feature projection, its norm, and one layer's
// raw and normed key and its value at a time.
struct ContextBuffers {
    Tensor projected, context, key_raw, key, value;
};

template <class Variant, class Arena>
[[nodiscard]] ContextBuffers allocate_context(Arena& arena, std::int32_t columns) {
    using A = typename Variant::AssistantConfig;
    ContextBuffers out;
    out.projected = arena.alloc(DType::BF16, {A::hidden, columns});
    out.context   = arena.alloc(DType::BF16, {A::hidden, columns});
    out.key_raw   = arena.alloc(DType::BF16, {A::kv_size, columns});
    out.key       = arena.alloc(DType::BF16, {A::kv_size, columns});
    out.value     = arena.alloc(DType::BF16, {A::kv_size, columns});
    return out;
}

// A round's gather of each row's pending taps into a compact [taps * hidden, W, B] batch.
struct GatherBuffers {
    Tensor features, positions, counts;
};

template <class Variant, class Arena>
[[nodiscard]] GatherBuffers allocate_gather(Arena& arena, std::int32_t width, std::int32_t batch) {
    using A = typename Variant::AssistantConfig;
    GatherBuffers out;
    out.features  = arena.alloc(DType::BF16, {A::taps * A::hidden, width, batch});
    out.positions = arena.alloc(DType::I32, {width, batch});
    out.counts    = arena.alloc(DType::I32, {batch});
    return out;
}

// The drafter block of 16 columns per row: its ids, positions and residual stream.
struct BlockBuffers {
    Tensor ids, positions, x;
};

template <class Variant, class Arena>
[[nodiscard]] BlockBuffers allocate_block(Arena& arena, std::int32_t batch) {
    using A = typename Variant::AssistantConfig;
    BlockBuffers out;
    out.ids       = arena.alloc(DType::I32, {A::block_size, batch});
    out.positions = arena.alloc(DType::I32, {A::block_size, batch});
    out.x         = arena.alloc(DType::BF16, {A::hidden, A::block_size * batch});
    return out;
}

// One assistant sublayer over the block: the normed input, its convolution coefficients and
// convolved input, the mixer's intermediates and its output before the post convolution.
struct SublayerBuffers {
    Tensor hidden, coefficients, convolved, output;
    Tensor query_raw, key_raw, value, query, key, attention; // attention sublayer
    Tensor mlp;                                              // feed-forward sublayer
};

template <class Variant, class Arena>
[[nodiscard]] SublayerBuffers allocate_sublayer(Arena& arena, std::int32_t columns,
                                                bool attention) {
    using A = typename Variant::AssistantConfig;
    SublayerBuffers out;
    out.hidden       = arena.alloc(DType::BF16, {A::hidden, columns});
    out.coefficients = arena.alloc(DType::BF16, {A::conv_projection, columns});
    out.convolved    = arena.alloc(DType::BF16, {A::hidden, columns});
    out.output       = arena.alloc(DType::BF16, {A::hidden, columns});
    if (attention) {
        out.query_raw = arena.alloc(DType::BF16, {A::query_size, columns});
        out.key_raw   = arena.alloc(DType::BF16, {A::kv_size, columns});
        out.value     = arena.alloc(DType::BF16, {A::kv_size, columns});
        out.query     = arena.alloc(DType::BF16, {A::query_size, columns});
        out.key       = arena.alloc(DType::BF16, {A::kv_size, columns});
        out.attention = arena.alloc(DType::BF16, {A::query_size, columns});
    } else {
        out.mlp = arena.alloc(DType::BF16, {A::intermediate, columns});
    }
    return out;
}

// The proposal readout of K columns per row: the packed rows 1..K, their final norm, the raw
// head logits and the top-16 candidates.
struct ProposalBuffers {
    Tensor packed, hidden, logits, values, indices;
};

template <class Variant, class Arena>
[[nodiscard]] ProposalBuffers allocate_proposal(Arena& arena, std::int32_t proposals) {
    using Text = typename Variant::TextConfig;
    using A    = typename Variant::AssistantConfig;
    ProposalBuffers out;
    out.packed  = arena.alloc(DType::BF16, {A::hidden, proposals});
    out.hidden  = arena.alloc(DType::BF16, {A::hidden, proposals});
    out.logits  = arena.alloc(DType::BF16, {Text::vocab_rows, proposals});
    out.values  = arena.alloc(DType::FP32, {A::selector_top_k, proposals});
    out.indices = arena.alloc(DType::I32, {A::selector_top_k, proposals});
    return out;
}

// The assistant context columns a prefill chunk can append: those within the window of the next
// exported frontier, at most the window rows a later query reads.
[[nodiscard]] inline std::int32_t prefill_context_columns(const PlanInputs& inputs) noexcept {
    return static_cast<std::int32_t>(
        std::min<std::uint32_t>(inputs.prefill_chunk, ops::kCausalSwaWindow - 1U));
}

// Rows of one token_logprobs call over a round of W columns per row.
[[nodiscard]] inline std::int32_t logprob_rows_per_call(std::int32_t width) noexcept {
    return std::min<std::int32_t>(ops::kTokenLogprobsMaxRows,
                                  ops::kTokenLogprobsMaxColumns / width);
}

// The global layers' attention envelope of a span whose largest final position plus one is
// `visible`.
[[nodiscard]] inline ops::GqaExecutionEnvelope global_envelope(std::uint32_t visible) noexcept {
    return ops::GqaExecutionEnvelope{.min_visible_keys = 1, .max_visible_keys = visible};
}

// The largest Op workspace that follows the buffers of a span of B rows and any width in
// [min_width, max_width]: attention workspaces are not monotonic in the width.
template <class Variant>
[[nodiscard]] std::size_t span_op_bytes(const PlanInputs& inputs, std::int32_t min_width,
                                        std::int32_t max_width, std::int32_t batch,
                                        std::int32_t readout) {
    using Text = typename Variant::TextConfig;
    const std::size_t logprobs =
        ops::token_logprobs_workspace_capacity_bytes(Text::vocab_rows, 1, readout, kCandidates);
    // A LoRA leaf's scratch is released before the layer's next Op, so it never coexists with
    // another Op workspace.
    const std::size_t lora =
        inputs.lora.slots == 0
            ? 0U
            : Variant::lora_workspace_capacity_bytes(
                  static_cast<std::int32_t>(inputs.lora.sizing_rank), max_width * batch);
    return std::max(
        {ops::causal_swa_workspace_capacity_bytes(batch, min_width, max_width),
         ops::gqa_attention_workspace_capacity_bytes(Text::query_heads, inputs.codec.dtype,
                                                     global_envelope(inputs.capacity), batch,
                                                     min_width, max_width),
         ops::sampling_workspace_capacity_bytes(Text::vocab_rows, readout, readout, kCandidates),
         logprobs, lora});
}

// Workspace of every span of B rows and width in [min_width, max_width]: the widest span's
// buffers plus the largest Op workspace over the interval.
template <class Variant>
[[nodiscard]] std::size_t span_workspace_bytes(const PlanInputs& inputs, std::int32_t min_width,
                                               std::int32_t max_width, std::int32_t batch,
                                               std::int32_t readout) {
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Variant>(builder, max_width, batch, readout);
    return builder.peak_bytes(256) +
           span_op_bytes<Variant>(inputs, min_width, max_width, batch, readout) + 4096U;
}

// The drafter's attention envelope: every block starts at a frontier in [0, capacity). swa splits
// each row's context by that row's own tiles, except that an envelope of at most 96 keys selects
// its one-CTA direct route; the floor keeps every round on the split route, so a row's drafts do
// not depend on its batch or on the captured profile.
[[nodiscard]] inline ops::SwaContextExecutionEnvelope
assistant_envelope(std::uint32_t max_frontier) noexcept {
    constexpr std::uint32_t kSplitRouteContext = 97;
    return ops::SwaContextExecutionEnvelope{
        .min_context = 0, .max_context = std::max(max_frontier, kSplitRouteContext)};
}

// Workspace of one DFlash-2 round of B rows, in the order the round allocates it: the verify
// span and its readout over all W * B columns, the round's results, then in turn the tap gather
// with its context append and the drafter block (one sublayer at a time, then the proposal
// readout), and the largest Op workspace above them.
template <class Variant>
[[nodiscard]] std::size_t round_workspace_bytes(const PlanInputs& inputs, std::int32_t batch) {
    using Text                 = typename Variant::TextConfig;
    using A                    = typename Variant::AssistantConfig;
    const std::int32_t width   = round_width(inputs);
    const std::int32_t columns = width * batch;
    const std::int32_t drafts  = (width - 1) * batch;
    const std::int32_t block   = A::block_size * batch;
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Variant>(builder, width, batch, columns);
    (void)allocate_round_tail(builder, width, batch);
    {
        auto scope = builder.scope();
        (void)allocate_gather<Variant>(builder, width, batch);
        (void)allocate_context<Variant>(builder, columns);
    }
    {
        auto scope = builder.scope();
        (void)allocate_block<Variant>(builder, batch);
        {
            auto sublayer = builder.scope();
            (void)allocate_sublayer<Variant>(builder, block, true);
        }
        {
            auto sublayer = builder.scope();
            (void)allocate_sublayer<Variant>(builder, block, false);
        }
        (void)allocate_proposal<Variant>(builder, drafts);
    }
    const std::int32_t scored = logprob_rows_per_call(width) * width;
    const std::size_t ops =
        std::max({span_op_bytes<Variant>(inputs, width, width, batch, std::min(columns, scored)),
                  ops::swa_workspace_capacity_bytes(assistant_envelope(inputs.capacity),
                                                    A::block_size, A::block_size, batch),
                  ops::top_k_logits_workspace_capacity_bytes(drafts),
                  ops::candidate_path_select_workspace_capacity_bytes(drafts),
                  ops::speculative_accept_matched_drafts_workspace_capacity_bytes(Text::vocab_rows,
                                                                                  width, batch)});
    return builder.peak_bytes(256) + ops + 4096U;
}

// Workspace of a prefill chunk: its span, then with the assistant the taps of the columns it
// appends to the assistant's context and that append.
template <class Variant>
[[nodiscard]] std::size_t prefill_workspace_bytes(const PlanInputs& inputs) {
    using A          = typename Variant::AssistantConfig;
    const auto chunk = static_cast<std::int32_t>(inputs.prefill_chunk);
    if (!inputs.features.assistant) {
        return span_workspace_bytes<Variant>(inputs, 1, chunk, 1, 1);
    }
    const std::int32_t context = prefill_context_columns(inputs);
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Variant>(builder, chunk, 1, 1);
    (void)builder.alloc(DType::BF16, {A::taps * A::hidden, context});
    (void)allocate_context<Variant>(builder, context);
    return builder.peak_bytes(256) + span_op_bytes<Variant>(inputs, 1, chunk, 1, 1) + 4096U;
}

// ------------------------------------------------------------------ decision buffers

// The pointer-head scratch of one decision unit of at most `chunk` columns, above its span
// buffers once the layers are done: the readout columns (decide queries, then option keys),
// their query and key projections, the score table and the option probabilities.
struct DecisionHeadScratch {
    Tensor columns;       // I32 [chunk]
    Tensor queries;       // FP32 [pointer_dim, chunk]
    Tensor keys;          // FP32 [pointer_dim, chunk]
    Tensor questions;     // I32 [3, chunk]
    Tensor probabilities; // FP32 [max(chunk, kMaximumDecisionOptions)]
};

template <class Arena>
[[nodiscard]] DecisionHeadScratch allocate_decision_head(Arena& arena, std::int32_t chunk) {
    const std::int32_t options =
        std::max(chunk, static_cast<std::int32_t>(kMaximumDecisionOptions));
    DecisionHeadScratch out;
    out.columns       = arena.alloc(DType::I32, {chunk});
    out.queries       = arena.alloc(DType::FP32, {kDecisionPointerDim, chunk});
    out.keys          = arena.alloc(DType::FP32, {kDecisionPointerDim, chunk});
    out.questions     = arena.alloc(DType::I32, {3, chunk});
    out.probabilities = arena.alloc(DType::FP32, {options});
    return out;
}

// Item readouts of one embedding unit: a branch pass reads at most this many items (one per
// branch, runtime::embedding::kMaxReadoutsPerPass), a long branch's final chunk one.
[[nodiscard]] inline std::int32_t embedding_readouts(std::uint32_t prefill_chunk) noexcept {
    return static_cast<std::int32_t>(
        std::min(prefill_chunk, runtime::embedding::kMaxReadoutsPerPass));
}

// The embedding-head scratch of one embedding unit, above its span buffers once the layers are
// done: the pooling columns and the head outputs FP32 [dim, readouts], dim the pool's largest D.
struct EmbeddingHeadScratch {
    Tensor columns; // I32 [readouts]
    Tensor vectors; // FP32 [dim, readouts]
};

template <class Arena>
[[nodiscard]] EmbeddingHeadScratch allocate_embedding_head(Arena& arena, std::int32_t readouts,
                                                           std::int32_t dim) {
    EmbeddingHeadScratch out;
    out.columns = arena.alloc(DType::I32, {readouts});
    out.vectors = arena.alloc(DType::FP32, {dim, readouts});
    return out;
}

// Decision units and embedding units run the decision route, whose segmented attention forms and
// head scratch exist when the pool holds a decision head or an embedding head.
[[nodiscard]] inline bool serves_branch_route(const PlanInputs& inputs) noexcept {
    return inputs.lora.has_decision_head || inputs.lora.embedding_head_dim != 0;
}

// Workspace of a decision or embedding unit: its span of at most a chunk, then the larger of the
// layers' Op workspaces (a branch pass's segmented attention included) and the head scratch.
template <class Variant>
[[nodiscard]] std::size_t decision_workspace_bytes(const PlanInputs& inputs) {
    using Text       = typename Variant::TextConfig;
    const auto chunk = static_cast<std::int32_t>(inputs.prefill_chunk);
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Variant>(builder, chunk, 1, 1);
    const std::size_t span = builder.peak_bytes(256);
    std::size_t head       = 0;
    if (inputs.lora.has_decision_head) {
        WorkspaceLayoutBuilder scratch;
        (void)allocate_decision_head(scratch, chunk);
        head = scratch.peak_bytes(256);
    }
    if (inputs.lora.embedding_head_dim != 0) {
        WorkspaceLayoutBuilder scratch;
        (void)allocate_embedding_head(scratch, embedding_readouts(inputs.prefill_chunk),
                                      static_cast<std::int32_t>(inputs.lora.embedding_head_dim));
        head = std::max(head, scratch.peak_bytes(256));
    }
    const std::size_t ops =
        std::max({span_op_bytes<Variant>(inputs, 1, chunk, 1, 1),
                  ops::gqa_attention_segmented_workspace_capacity_bytes(Text::query_heads,
                                                                        inputs.codec.dtype, chunk),
                  ops::causal_swa_segmented_workspace_capacity_bytes(chunk), head});
    return span + ops + 4096U;
}

template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    const auto lanes   = static_cast<std::int32_t>(inputs.max_concurrency);
    std::size_t decode = 0;
    for (std::int32_t batch = 1; batch <= lanes; ++batch) {
        decode = std::max(decode, inputs.features.assistant
                                      ? round_workspace_bytes<Variant>(inputs, batch)
                                      : span_workspace_bytes<Variant>(inputs, 1, 1, batch, batch));
    }
    const std::size_t decision =
        serves_branch_route(inputs) ? decision_workspace_bytes<Variant>(inputs) : 0U;
    return std::max({prefill_workspace_bytes<Variant>(inputs), decode, decision});
}

} // namespace ninfer::targets::muse_glimmer::detail
