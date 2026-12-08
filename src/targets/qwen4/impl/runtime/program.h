#pragma once

// The Qwen4 family Program over a package Variant. A prefill span is one lane's W consecutive
// columns; a decode round is one compact batch of B rows, one column per row, ordered by ascending
// lane, captured once per exact B and context profile as a CUDA Graph. Every Op below is the
// mathematical contract of docs/maintainer/qwen4-35b-a3b-model.md:
//
//   e = embed(ids); r = [e,e,e,e]; for each layer: (r += PLE at layer 1)
//   x,a = HC read(r); y = GDN|QSA(x); r += a (x) y; x,a = HC read(r); y = MoE(x); r += a (x) y
//   x = final mixer read(r); logits = head(x)
//
// Fixed per-lane state lives in lane-indexed slots of startup-planned persistent memory: GDN
// convolution and recurrent state, QSA index tails, the PLE n-gram and mix histories, and the KV
// block-table row. A decode round reads and writes them through device selectors only.
//
// A reusable request leaves its lane retained: the KV pages through the execution frontier, the
// fixed state there, and a turn checkpoint of the fixed state at the prompt end, held in the
// lane's pinned host buffer. The next request on the lane continues at the frontier when it
// repeats the whole ledger, or at the checkpoint when it repeats the previous prompt (the client
// re-rendered the generated turn); the KV pages past the reused depth are trimmed. The same state
// serializes into a continuation image (continuation_image.h) for the L2/L3 tiers and slot
// snapshots.

#include <ninfer/targets/qwen4/model_view.h>
#include <ninfer/targets/qwen4/runtime.h>

#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_layers.h"
#include "core/pinned_transfer.h"
#include "core/state_pieces.h"
#include "targets/qwen4/impl/runtime/continuation_image.h"
#include "targets/qwen_vl/prefix_identity.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sparse_gqa_attention.h"
#include "ninfer/types.h"
#include "runtime/contract/kv_codec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen4 {

// The host payload of a validated continuation image, ready to install into a lane.
struct DecodedContinuation {
    PagedKVLogicalImage text_kv;
    cache::Bytes lane;
    std::optional<cache::Bytes> checkpoint;
};

namespace detail {

inline constexpr std::uint32_t kMaximumConcurrency = 8;
// Output tokens reserved at admission; the rest of max_tokens is acquired per round.
inline constexpr std::uint32_t kDecodeReservationWindow = 4096;
inline constexpr std::uint32_t kDecodeGrowthChunkTokens = 512;
// Columns of one readout block of the qualification hook (every-position logits).
inline constexpr std::int32_t kReadoutBlock = 32;
// Device memory reserved per exact decode batch size for its CUDA Graph executables.
inline constexpr std::size_t kGraphAllowancePerBatch = std::size_t{24} << 20;
// Pinned staging of one continuation transfer direction.
inline constexpr std::size_t kContinuationTransferBytes = std::size_t{16} << 20;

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
    bool use_cuda_graph = true;
};

// Decode context profiles. The only frontier-dependent launch is the indexer's score grid, which
// covers groups below the profile's context bound; below 2,048 visible positions every group is
// selected and no score kernel runs, so that profile is its own topology class. Later bounds
// double. A profile serves execution frontiers [min, max] with context bound max + 1.
[[nodiscard]] inline std::vector<GraphExecutionProfile>
decode_graph_profiles(std::uint32_t capacity) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t end : {2047U, 4095U, 8191U, 16383U, 32767U, 65535U, 131071U}) {
        if (end >= capacity - 1U) { break; }
        out.push_back({begin, end, end < 2048U ? 0U : 1U});
        begin = end + 1U;
    }
    out.push_back({begin, capacity - 1U, capacity <= 2048U ? 0U : 1U});
    return out;
}

// The pinned host frame of one decode round, published to the device by one copy at the head of
// the round. Rows [0,B) are the round's compact rows in ascending lane order; `segments` covers
// every lane (an inactive lane is an empty segment), so lane-indexed PLE histories need no gather.
struct DecodeIngress {
    std::int32_t tokens[kMaximumConcurrency];         // current anchor of each row
    std::int32_t positions[kMaximumConcurrency];      // execution frontier: cache and index start
    std::int32_t rope[3 * kMaximumConcurrency];       // T/H/W planes at stride B
    std::int32_t lanes[kMaximumConcurrency];          // KV table row and fixed-state slot
    std::int32_t tail_slots[2 * kMaximumConcurrency]; // QSA tail slot (in, out) per row
    std::int32_t segments[2 * kMaximumConcurrency];   // (first column, length) per lane
    std::int32_t logical[kMaximumConcurrency];        // sampling position (frontier + 1)
    ops::SamplingConfig sampling[kMaximumConcurrency];
};

// The startup-fixed device I/O of a span: I32 tokens [C], positions [C], rotary positions
// [3,C] (plane-major at the span width), then the lane controls.
struct IoLayout {
    std::int32_t chunk = 0;

    [[nodiscard]] std::int32_t tokens() const noexcept { return 0; }
    [[nodiscard]] std::int32_t positions() const noexcept { return chunk; }
    [[nodiscard]] std::int32_t rope() const noexcept { return 2 * chunk; }
    // start, table row, tail slots (in, out), segment (first, length), logical position
    [[nodiscard]] std::int32_t controls() const noexcept { return 5 * chunk; }
    [[nodiscard]] std::int32_t ints() const noexcept { return 5 * chunk + 8; }
};

template <class Variant>
struct PersistentLayout {
    using Text = typename Variant::TextConfig;

    LayeredPagedKVCacheLayout kv;
    TensorRegion conv;         // BF16 [conv_dim * 3, lanes, gdn_layers]
    TensorRegion recurrent;    // FP32 [128 * 128, v_heads, lanes, gdn_layers]
    TensorRegion tails;        // BF16 [kQsaTailWords, lanes, qsa_layers]
    TensorRegion ngram;        // I32 [2, lanes]
    TensorRegion ple_history;  // BF16 [residual, 9, lanes]
    TensorRegion token_counts; // I32 [token_domain, lanes]
    TensorRegion route_counts; // I32 (U32) [experts, layers, 2]: prefill, then decode
    TensorRegion hc_sync;      // I32 [kGatedResidualSyncInts]
    TensorRegion io;           // I32 [IoLayout::ints]
    TensorRegion egress;       // I32 [lanes]
    LayoutRegion sampling;     // ops::SamplingConfig [lanes]
    LayoutRegion ingress;      // DecodeIngress
    TensorRegion sampled;      // I32 [kMaximumConcurrency]: a decode round's tokens
    std::size_t bytes = 0;
};

template <class Variant>
[[nodiscard]] PersistentLayout<Variant> plan_persistent(const PlanInputs& inputs,
                                                        std::uint32_t page_groups) {
    using Text = typename Variant::TextConfig;
    const auto lanes = static_cast<std::int32_t>(inputs.max_concurrency);
    LayoutBuilder builder;
    PersistentLayout<Variant> out;
    out.kv = plan_layered_paged_kv_cache(
        builder, LayeredPagedKVCacheSpec{
                     .layers               = static_cast<std::uint32_t>(Text::qsa_layers),
                     .capacity             = inputs.capacity,
                     .kv_heads             = Text::kv_heads,
                     .head_dim             = Text::head_dim,
                     .dtype                = inputs.codec.dtype,
                     .quant_group          = inputs.codec.quant_group,
                     .table_rows           = lanes,
                     .physical_page_groups = page_groups,
                     .packed_v             = inputs.codec.packed_v,
                     .rotate_k             = inputs.codec.rotate_k,
                     .rotate_v             = inputs.codec.rotate_v,
                     .packed_k             = inputs.codec.packed_k,
                     .e8_root              = inputs.codec.e8_root,
                     .aux_planes           = {ops::kQsaIndexPlane},
                 });
    // Lane-major inside a layer, so one layer's slots form the contiguous state pool the decode
    // round's snapshot leaves select from.
    out.conv      = builder.add_tensor(DType::BF16,
                                       {Text::conv_dim * Text::conv_state, lanes, Text::gdn_layers},
                                       256, "qwen4.gdn_conv");
    out.recurrent = builder.add_tensor(
        DType::FP32,
        {Text::gdn_head_dim * Text::gdn_head_dim, Text::gdn_v_heads, lanes, Text::gdn_layers}, 256,
        "qwen4.gdn_recurrent");
    out.tails = builder.add_tensor(DType::BF16, {ops::kQsaTailWords, lanes, Text::qsa_layers}, 256,
                                   "qwen4.qsa_tails");
    out.ngram = builder.add_tensor(DType::I32, {2, lanes}, 256, "qwen4.ngram_history");
    out.ple_history = builder.add_tensor(DType::BF16, {Text::residual, Text::ple_history, lanes},
                                         256, "qwen4.ple_history");
    out.token_counts =
        builder.add_tensor(DType::I32, {Text::token_domain, lanes}, 256, "qwen4.token_counts");
    out.route_counts = builder.add_tensor(DType::I32, {Text::experts, Text::layers, 2}, 256,
                                          "qwen4.route_counts");
    out.hc_sync =
        builder.add_tensor(DType::I32, {ops::kGatedResidualSyncInts}, 256, "qwen4.hc_sync");
    const IoLayout io{.chunk = static_cast<std::int32_t>(inputs.prefill_chunk)};
    out.io       = builder.add_tensor(DType::I32, {io.ints()}, 256, "qwen4.io");
    out.egress   = builder.add_tensor(DType::I32, {lanes}, 256, "qwen4.egress");
    out.sampling = builder.add(sizeof(ops::SamplingConfig) * inputs.max_concurrency, 256,
                               "qwen4.sampling");
    out.ingress  = builder.add(sizeof(DecodeIngress), 256, "qwen4.decode_ingress");
    out.sampled  = builder.add_tensor(DType::I32, {static_cast<std::int32_t>(kMaximumConcurrency)},
                                      256, "qwen4.decode_sampled");
    out.bytes    = builder.finish(256, "qwen4.persistent");
    return out;
}

// The span-lifetime buffers, then one scoped region per stage. One function per region serves the
// workspace plan (WorkspaceLayoutBuilder) and the Program (WorkspaceArena).
template <class Text>
struct SpanBuffers {
    Tensor residual; // BF16 [residual, W]
    Tensor x;        // BF16 [hidden, W]
    Tensor y;        // BF16 [hidden, W] (also the embedding)
    Tensor w0, w1;   // FP32 [streams, W]

    template <class Arena>
    static SpanBuffers alloc(Arena& arena, std::int32_t width) {
        SpanBuffers out;
        out.residual = arena.alloc(DType::BF16, {Text::residual, width});
        out.x        = arena.alloc(DType::BF16, {Text::hidden, width});
        out.y        = arena.alloc(DType::BF16, {Text::hidden, width});
        out.w0       = arena.alloc(DType::FP32, {Text::hc_streams, width});
        out.w1       = arena.alloc(DType::FP32, {Text::hc_streams, width});
        return out;
    }
};

template <class Text>
struct QsaBuffers {
    Tensor query, gate, key, value, index, query_normed, key_normed, index_query, ids, counts,
        attention;

    template <class Arena>
    static QsaBuffers alloc(Arena& arena, std::int32_t width) {
        QsaBuffers out;
        out.query        = arena.alloc(DType::BF16, {Text::query_size, width});
        out.gate         = arena.alloc(DType::BF16, {Text::query_size, width});
        out.key          = arena.alloc(DType::BF16, {Text::kv_size, width});
        out.value        = arena.alloc(DType::BF16, {Text::kv_size, width});
        out.index        = arena.alloc(DType::BF16, {Text::index_rows, width});
        out.query_normed = arena.alloc(DType::BF16, {Text::query_size, width});
        out.key_normed   = arena.alloc(DType::BF16, {Text::kv_size, width});
        out.index_query =
            arena.alloc(DType::BF16, {Text::index_q_heads * Text::index_dim, width}, 256);
        out.ids       = arena.alloc(DType::I32, {ops::kSparseGqaMaximumGroups, width});
        out.counts    = arena.alloc(DType::I32, {width});
        out.attention = arena.alloc(DType::BF16, {Text::query_size, width});
        return out;
    }
};

template <class Text>
struct GdnBuffers {
    Tensor qkv, z, g, beta, convolved, query, key, value, core, normed;

    template <class Arena>
    static GdnBuffers alloc(Arena& arena, std::int32_t width) {
        GdnBuffers out;
        out.qkv       = arena.alloc(DType::BF16, {Text::conv_dim, width});
        out.z         = arena.alloc(DType::BF16, {Text::value_dim, width});
        out.g         = arena.alloc(DType::FP32, {Text::gdn_v_heads, width});
        out.beta      = arena.alloc(DType::FP32, {Text::gdn_v_heads, width});
        out.convolved = arena.alloc(DType::BF16, {Text::conv_dim, width});
        out.query     = arena.alloc(DType::BF16, {Text::key_dim, width});
        out.key       = arena.alloc(DType::BF16, {Text::key_dim, width});
        out.value     = arena.alloc(DType::BF16, {Text::value_dim, width});
        out.core      = arena.alloc(DType::BF16, {Text::value_dim, width});
        out.normed    = arena.alloc(DType::BF16, {Text::value_dim, width});
        return out;
    }
};

template <class Text>
struct PleBuffers {
    Tensor rows, embedding, key, value;

    template <class Arena>
    static PleBuffers alloc(Arena& arena, std::int32_t width) {
        PleBuffers out;
        out.rows      = arena.alloc(DType::I32, {Text::ple_heads, width});
        out.embedding = arena.alloc(DType::BF16, {Text::ple_heads * Text::ple_dim, width});
        out.key       = arena.alloc(DType::BF16, {Text::residual, width});
        out.value     = arena.alloc(DType::BF16, {Text::hidden, width});
        return out;
    }
};

template <class Text>
struct HeadBuffers {
    Tensor hidden, logits;

    template <class Arena>
    static HeadBuffers alloc(Arena& arena, std::int32_t rows) {
        HeadBuffers out;
        out.hidden = arena.alloc(DType::BF16, {Text::hidden, rows});
        out.logits = arena.alloc(DType::BF16, {Text::vocab_rows, rows});
        return out;
    }
};

// Op transient capacities over every prefill width in [1, chunk] (one lane) and every decode
// batch of B in [1, max_concurrency] rows of one column, fixed at startup.
struct StageWorkspace {
    std::size_t hc   = 0;
    std::size_t qsa  = 0;
    std::size_t gdn  = 0;
    std::size_t ple  = 0;
    std::size_t moe  = 0;
    std::size_t head = 0;
};

template <class Variant>
[[nodiscard]] StageWorkspace stage_workspace(const PlanInputs& inputs) {
    using Text         = typename Variant::TextConfig;
    const auto chunk   = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto batch   = static_cast<std::int32_t>(inputs.max_concurrency);
    const auto columns = std::max(chunk, batch); // the widest span of either kind
    const auto widest  = std::max(columns, kReadoutBlock);
    const auto context = static_cast<int>(inputs.capacity);
    const auto prefill = TextPhase::Prefill;
    const auto verify  = TextPhase::Verify;
    const auto policy  = ops::LinearPolicy::A16Only;
    StageWorkspace out;
    out.hc  = ops::gated_residual_workspace_capacity_bytes(1, widest);
    out.qsa = std::max({Variant::qsa_projection_workspace_capacity_bytes(prefill, 1, columns),
                        Variant::qsa_projection_workspace_capacity_bytes(verify, 1, batch),
                        ops::qsa_index_select_workspace_capacity_bytes(1, context, 1, chunk),
                        ops::sparse_gqa_attention_workspace_capacity_bytes(1, 1, chunk),
                        Variant::attention_output_projection_workspace_capacity_bytes(prefill, 1,
                                                                                      columns),
                        Variant::attention_output_projection_workspace_capacity_bytes(verify, 1,
                                                                                      batch)});
    for (std::int32_t rows = 1; rows <= batch; ++rows) {
        out.qsa = std::max({out.qsa,
                            ops::qsa_index_select_workspace_capacity_bytes(rows, context, 1, 1),
                            ops::sparse_gqa_attention_workspace_capacity_bytes(rows, 1, 1)});
    }
    out.gdn = std::max({Variant::gdn_input_projection_workspace_capacity_bytes(prefill, 1, columns),
                        Variant::gdn_input_projection_workspace_capacity_bytes(verify, 1, batch),
                        ops::gated_delta_net_workspace_capacity_bytes(
                            Text::gdn_qk_heads, Text::gdn_v_heads, true, 1, chunk),
                        Variant::gdn_output_projection_workspace_capacity_bytes(prefill, 1,
                                                                                columns),
                        Variant::gdn_output_projection_workspace_capacity_bytes(verify, 1, batch)});
    out.ple = std::max({ops::ple_mix_workspace_bytes(ops::PleMixForm::UpdateHistory, 1, columns),
                        ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::residual,
                                                             Text::hidden, policy, 1, columns),
                        ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::hidden,
                                                             Text::hidden, policy, 1, columns)});
    out.moe  = std::max(Variant::post_mixer_workspace_capacity_bytes(prefill, 1, columns),
                        Variant::post_mixer_workspace_capacity_bytes(verify, 1, batch));
    out.head = std::max(ops::linear_workspace_capacity_bytes(QType::Q6G64_F16S, Text::vocab_rows,
                                                             Text::hidden, policy, 1,
                                                             std::max(kReadoutBlock, batch)),
                        ops::sampling_workspace_capacity_bytes(Text::token_domain, 1, batch));
    return out;
}

template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    using Text = typename Variant::TextConfig;
    const auto chunk =
        std::max(static_cast<std::int32_t>(inputs.prefill_chunk),
                 static_cast<std::int32_t>(inputs.max_concurrency));
    const StageWorkspace stages = stage_workspace<Variant>(inputs);
    WorkspaceLayoutBuilder builder;
    (void)SpanBuffers<Text>::alloc(builder, chunk);
    (void)builder.alloc_bytes(std::max<std::size_t>(stages.hc, 1));
    {
        auto scope = builder.scope();
        (void)QsaBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.qsa, 1));
    }
    {
        auto scope = builder.scope();
        (void)GdnBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.gdn, 1));
    }
    {
        auto scope = builder.scope();
        (void)PleBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.ple, 1));
    }
    {
        auto scope = builder.scope();
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.moe, 1));
    }
    {
        auto scope = builder.scope();
        (void)HeadBuffers<Text>::alloc(builder, kReadoutBlock);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.head, 1));
    }
    return builder.peak_bytes(256);
}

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
    bool reusable                     = false;
    // The prompt's publish boundaries strictly inside it, ascending.
    std::vector<std::uint32_t> publish_depths;
};

template <class Variant>
struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    bool reusable                     = false;
    PrefixReusePath reuse             = PrefixReusePath::FullReset;
    std::uint32_t reuse_base          = 0;
    // Prompt depths past reuse_base whose state the prefill exports as stable-prefix images.
    std::vector<std::uint32_t> capture_frontiers;
};

template <class Variant>
[[nodiscard]] std::unique_ptr<SequencePlanImpl<Variant>>
build_sequence_plan(const PlanInputs& inputs, std::uint32_t page_groups) {
    auto plan                      = std::make_unique<SequencePlanImpl<Variant>>();
    plan->inputs                   = inputs;
    plan->page_groups              = page_groups;
    plan->kv_capacity              = page_groups * static_cast<std::uint32_t>(kPagedKVPageSize);
    plan->persistent_bytes         = plan_persistent<Variant>(inputs, page_groups).bytes;
    plan->workspace_bytes          = workspace_bytes<Variant>(inputs);
    plan->graph_allowance_bytes =
        inputs.use_cuda_graph ? kGraphAllowancePerBatch * inputs.max_concurrency : 0;
    plan->device_reservation_bytes =
        plan->persistent_bytes + plan->workspace_bytes + plan->graph_allowance_bytes;
    return plan;
}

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

// The lane's fixed state at a prompt end, held in its pinned host buffer.
struct TurnCheckpoint {
    bool valid             = false;
    std::uint32_t frontier = 0;
};

struct LaneState {
    Lifecycle lifecycle = Lifecycle::Empty;
    std::optional<PagedKVAllocation> kv;
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    PendingKind pending        = PendingKind::None;
    std::uint32_t pending_base = 0;
    ops::SamplingConfig sampling;
    GenerationTimings timings;
    std::uint32_t kv_page_ceiling = 0;
    std::optional<PreparedPrompt> prompt;
    std::uint32_t cursor        = 0;
    std::uint32_t prompt_tokens = 0;

    // Prefix reuse. The identity covers the ledger token for token; a retained lane holds its KV
    // through the execution frontier, the fixed state there, and the turn checkpoint.
    qwen_vl::ResidentPrefixIdentity identity;
    std::int32_t rope_delta  = 0;
    bool reusable            = false;
    bool retained            = false;
    TurnCheckpoint checkpoint;
    bool capture_pending     = false; // the device stream has not yet ordered after the capture
    PrefixReusePath reuse    = PrefixReusePath::FullReset;
    std::uint32_t reuse_base = 0;
    std::vector<std::uint32_t> capture_frontiers;
    std::vector<CapturedContinuation> captured;
};

// The per-lane synchronization of continuation transfers.
struct LaneEvents {
    CudaEvent checkpoint;   // the last turn-checkpoint capture has landed in host memory
    CudaEvent export_fence; // the lane's state is final for a background export
};

// Which half of the expert route counters a span adds to.
enum class RoutePhase : std::uint8_t { Prefill = 0, Decode = 1 };

// Qualification hook (tests and parity tools): every layer's post-block residual (BF16
// [residual, W], the oracle's pre-mixer tap) and readout hidden/logits (BF16 [hidden, R] and
// [vocab_rows, R]) as stream-ordered device views, during spans only. With `every_position`,
// a prefill span reads out every column in blocks of kReadoutBlock. Serving leaves it unset.
class SpanObserver {
public:
    virtual ~SpanObserver() = default;
    virtual void layer_output(int /*layer*/, const Tensor& /*residual*/) {}
    virtual void readout(std::uint32_t /*first_position*/, const Tensor& /*hidden*/,
                         const Tensor& /*logits*/) {}
    [[nodiscard]] virtual bool every_position() const { return false; }
};

class RoundFault final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

template <class Variant>
class ProgramImpl {
public:
    using Text     = typename Variant::TextConfig;
    using Model    = typename Variant::ModelView;
    using Clock    = std::chrono::steady_clock;
    using BasePlan = RequestBasePlan<Variant>;
    using Plan     = RequestPlan<Variant>;

    static constexpr float kEps = Text::rms_epsilon;

    ProgramImpl(const Model& model_in, const SequencePlanImpl<Variant>& plan,
                DeviceContext& device_in, std::string_view model_id_in,
                std::string_view weights_id_in, std::span<const std::uint8_t> fingerprint_in)
        : model(model_in), device(device_in), model_id(model_id_in), weights_id(weights_id_in),
          artifact_fingerprint(fingerprint_in.begin(), fingerprint_in.end()), inputs(plan.inputs),
          capacity(plan.inputs.capacity), kv_capacity(plan.kv_capacity),
          max_concurrency(plan.inputs.max_concurrency), prefill_chunk(plan.inputs.prefill_chunk),
          io_layout{.chunk = static_cast<std::int32_t>(plan.inputs.prefill_chunk)},
          layout(plan_persistent<Variant>(plan.inputs, plan.page_groups)),
          stages(stage_workspace<Variant>(plan.inputs)), persistent(layout.bytes),
          workspace(plan.workspace_bytes),
          io_host(sizeof(std::int32_t) * static_cast<std::size_t>(io_layout.ints())),
          egress_host(sizeof(std::int32_t) * kMaximumConcurrency),
          ingress_host(sizeof(DecodeIngress)),
          sampled_host(sizeof(std::int32_t) * kMaximumConcurrency),
          ngram_params(ops::make_ngram_parameters(Text::vocab_rows, Text::eos_token,
                                                  Text::ple_base, 0, Text::ple_seed)),
          decode_profiles(decode_graph_profiles(plan.inputs.capacity)),
          graph_allowance_bytes(plan.graph_allowance_bytes) {
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        kv.emplace(backing, layout.kv);
        conv         = layout.conv.bind(backing);
        recurrent    = layout.recurrent.bind(backing);
        tails        = layout.tails.bind(backing);
        ngram        = layout.ngram.bind(backing);
        ple_history  = layout.ple_history.bind(backing);
        token_counts = layout.token_counts.bind(backing);
        route_counts = layout.route_counts.bind(backing);
        hc_sync      = layout.hc_sync.bind(backing);
        io           = layout.io.bind(backing);
        egress       = layout.egress.bind(backing);
        sampling_device =
            static_cast<ops::SamplingConfig*>(layout.sampling.bind(backing).data);
        ingress_device = layout.ingress.bind(backing).data;
        sampled        = layout.sampled.bind(backing);
        ingress        = static_cast<DecodeIngress*>(ingress_host.data());
        *ingress       = DecodeIngress{};
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        index_keys.reserve(Text::qsa_layers);
        const auto pages = static_cast<std::int32_t>(kv->pool().page_group_count());
        for (std::uint32_t layer = 0; layer < static_cast<std::uint32_t>(Text::qsa_layers);
             ++layer) {
            index_keys.emplace_back(kv->aux_plane(layer, 0).data, DType::BF16,
                                    std::initializer_list<std::int32_t>{
                                        Text::index_dim, kPagedKVPageSize / Text::index_ratio,
                                        pages});
        }
        continuation_key = image::compatibility_key(image::KeyInputs{
            .model_id             = model_id,
            .weights_id           = weights_id,
            .artifact_fingerprint = artifact_fingerprint,
            .kv_storage           = static_cast<std::uint8_t>(inputs.codec.storage),
            .pool                 = &kv->pool(),
            .qsa_layers           = static_cast<std::uint32_t>(Text::qsa_layers),
            .gdn_layers           = static_cast<std::uint32_t>(Text::gdn_layers),
            .lane_bytes           = kLaneStateBytes,
            .token_domain         = static_cast<std::uint32_t>(Text::token_domain)});
        checkpoint_host.reserve(max_concurrency);
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            checkpoint_host.emplace_back(kLaneStateBytes);
        }
        validate_graph_profiles(decode_profiles, capacity - 1U, "Qwen4 decode");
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
            throw std::invalid_argument("Qwen4 has no LoRA adapter pool");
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
        base->reusable = options.allow_prefix_reuse && prompt.identity.reusable;
        for (const qwen_vl::PromptBoundary& boundary : prompt.identity.boundaries) {
            if (boundary.publish && boundary.depth != 0 && boundary.depth < size) {
                base->publish_depths.push_back(boundary.depth);
            }
        }
        const std::uint32_t full_output      = base->summary.effective_output_tokens == 0
                                                   ? 0U
                                                   : base->summary.effective_output_tokens - 1U;
        const auto reach                     = [&](std::uint32_t output) {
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
    // when the prompt repeats the ledger through it, else at the turn checkpoint (the previous
    // prompt's end) when the client re-rendered the generated turn. Recurrent state cannot
    // rewind, so there is no other resident depth, and at least one prompt token always runs so
    // the request samples from fresh logits.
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
        plan->kv_page_entitlement                = base.kv_page_entitlement;
        plan->kv_page_ceiling                    = base.kv_page_ceiling;
        plan->reusable                           = base.reusable;
        const LaneState& state                   = lanes[lane];
        if (base.reusable && state.retained && state.kv) {
            const std::uint32_t depth = reusable_depth(prompt, state.ledger, state.identity,
                                                       state.execution_frontier,
                                                       state.checkpoint.valid
                                                           ? std::optional(state.checkpoint.frontier)
                                                           : std::nullopt);
            if (depth != 0) {
                plan->reuse      = depth == state.execution_frontier
                                       ? PrefixReusePath::AppendAtFrontier
                                       : PrefixReusePath::RestoreTurnCheckpoint;
                plan->reuse_base = depth;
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
        plan->summary.reusable_prompt_tokens = plan->reuse_base;
        plan->summary.service_work_quanta =
            service_work(plan->summary, plan->reuse_base) + plan->capture_frontiers.size();
        return Plan(std::move(plan));
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const Plan& plan) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        const std::uint32_t old = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        return kv->pool().can_replace_entitlement(old, plan.impl_->kv_page_entitlement);
    }

    // Whether the plan fits once every other retained lane has released its pages.
    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                              const Plan& plan) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        const PagedKVPool& pool   = kv->pool();
        std::uint32_t reclaimable = 0;
        for (std::uint32_t other = 0; other < max_concurrency; ++other) {
            if (other != lane && lanes[other].retained && lanes[other].kv) {
                reclaimable += lanes[other].kv->page_entitlement();
            }
        }
        const std::uint32_t old    = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        const std::uint32_t needed = plan.impl_->kv_page_entitlement;
        if (needed > pool.logical_page_capacity() || old + reclaimable > pool.entitled_pages()) {
            return false;
        }
        const std::uint32_t committed = pool.entitled_pages() - old - reclaimable;
        return needed <= pool.page_group_count() - committed;
    }

    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept {
        return runtime::AdmissionResources{.active_lanes     = max_concurrency,
                                           .main_kv_pages    = kv->pool().page_group_count(),
                                           .backend_kv_pages = 0};
    }

    [[nodiscard]] bool kv_reservation_fits(std::uint32_t pages,
                                           std::uint32_t backend) const noexcept {
        return pages != 0 && backend == 0 && kv->pool().can_reserve(pages);
    }

    [[nodiscard]] runtime::KvPageFootprint lane_kv_footprint(std::uint32_t lane) const noexcept {
        if (lane >= max_concurrency || !lanes[lane].kv) { return {}; }
        return runtime::KvPageFootprint{.text_pages    = lanes[lane].kv->page_entitlement(),
                                        .backend_pages = 0};
    }

    // ------------------------------------------------------------------------------ prefill

    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                PreparedPrompt&& prompt,
                                                                Plan&& plan_in) {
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
            // A turn-checkpoint capture may still be reading the lane's slots.
            CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint.get(), 0));
            if (plan.reuse == PrefixReusePath::FullReset) {
                state.kv.reset();
                state.checkpoint = {};
                state.kv.emplace(kv->pool().reserve(plan.kv_page_entitlement));
                state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
                reset_lane_state(lane);
            } else {
                const bool append = plan.reuse == PrefixReusePath::AppendAtFrontier;
                if (!state.retained || !state.kv ||
                    (append ? state.execution_frontier != plan.reuse_base
                            : !state.checkpoint.valid ||
                                  state.checkpoint.frontier != plan.reuse_base)) {
                    throw std::logic_error("request plan no longer matches the retained lane");
                }
                if (!append) {
                    buffer_to_pieces(lane_pieces(lane), checkpoint_host[lane].data(),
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
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.identity.assign(prompt);
            state.rope_delta         = prompt.rope_delta;
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.timings            = {};
            state.kv_page_ceiling    = plan.kv_page_ceiling;
            state.pending            = PendingKind::None;
            state.prompt_tokens      = prompt_tokens;
            state.reuse              = plan.reuse;
            state.reuse_base         = plan.reuse_base;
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
        if (batch_lanes.empty() || batch_lanes.size() > max_concurrency ||
            budgets.size() != batch_lanes.size()) {
            throw std::invalid_argument("decode batch membership is invalid");
        }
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
        }
        const auto start = Clock::now();
        try {
            // Columns run in ascending lane order: the PLE segment table then tiles the batch
            // in lane order and every lane-indexed history is selected without a gather.
            const auto rows = static_cast<std::int32_t>(batch_lanes.size());
            std::array<std::uint32_t, kMaximumConcurrency> order{};
            for (std::int32_t row = 0; row < rows; ++row) {
                order[static_cast<std::size_t>(row)] = static_cast<std::uint32_t>(row);
            }
            std::sort(order.begin(), order.begin() + rows, [&](std::uint32_t a, std::uint32_t b) {
                return batch_lanes[a] < batch_lanes[b];
            });
            std::uint32_t max_frontier = 0;
            for (std::int32_t column = 0; column < rows; ++column) {
                const std::uint32_t lane = batch_lanes[order[static_cast<std::size_t>(column)]];
                LaneState& state         = lanes[lane];
                max_frontier             = std::max(max_frontier, state.execution_frontier);
                order_after_checkpoint(lane);
                stage_decode_row(column, rows, lane, state.ledger.back(),
                                 state.execution_frontier, state.sampling);
                state.kv->materialize_tokens(state.execution_frontier + 1U, device.stream);
            }
            stage_decode_segments(rows);
            if (inputs.use_cuda_graph) {
                DecodeGraphProfile& profile = select_graph_profile(
                    graphs, static_cast<std::uint32_t>(rows), max_frontier, "Qwen4 decode");
                install_graph_profile(graphs, profile, "Qwen4 decode").launch(device.stream);
            } else {
                decode_round(rows, decode_context(max_frontier));
            }
            device.synchronize();
            const auto* tokens = static_cast<const std::int32_t*>(sampled_host.data());
            for (std::int32_t column = 0; column < rows; ++column) {
                egress_rows[order[static_cast<std::size_t>(column)]] = tokens[column];
            }
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                LaneState& state   = lanes[batch_lanes[row]];
                const TokenId token = egress_rows[row];
                validate_token(token);
                state.pending_base = state.execution_frontier;
                state.lifecycle    = Lifecycle::Pending;
                state.pending      = PendingKind::Ordinary;
                state.timings.decode_seconds += seconds;
                state.ledger.push_back(token);
                state.identity.append_generated(1, state.rope_delta);
            }
            return runtime::BatchedGeneratedRound{
                .tokens = std::span<const TokenId>(egress_rows.data(), batch_lanes.size())};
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
        const std::uint32_t chunked = std::min(capacity, required_tokens + kDecodeGrowthChunkTokens);
        for (const std::uint32_t tokens : {chunked, required_tokens}) {
            const std::uint32_t pages = std::max(
                current, std::clamp(pages_for_tokens(tokens), required, state.kv_page_ceiling));
            if (!kv->pool().can_replace_entitlement(current, pages)) { continue; }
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
        return static_cast<std::size_t>(lanes[lane].kv->mapped_page_count()) *
                   kv->pool().page_payload_bytes() +
               kLaneStateBytes;
    }

    [[nodiscard]] std::size_t retained_lane_reused_bytes(std::uint32_t lane,
                                                         const Plan& plan) const noexcept {
        if (!has_retained_lane(lane) || plan.impl_ == nullptr ||
            plan.impl_->reuse == PrefixReusePath::FullReset) {
            return 0;
        }
        return static_cast<std::size_t>(pages_for_tokens(plan.impl_->reuse_base)) *
                   kv->pool().page_payload_bytes() +
               kLaneStateBytes;
    }

    void evict_retained_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency && lanes[lane].retained) { clear_lane(lane); }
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
        return {SlotCheckpoint{.frontier       = state.checkpoint.frontier,
                               .session_digest = image::ledger_digest(
                                   std::span<const TokenId>(state.ledger)
                                       .first(state.checkpoint.frontier))}};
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
        std::vector<PromptBoundaryAlias> out;
        try {
            for (qwen_vl::PromptBoundaryAlias& alias :
                 qwen_vl::boundary_aliases(image::kCodec, continuation_key, prompt)) {
                out.push_back(PromptBoundaryAlias{.depth            = alias.depth,
                                                  .publish          = alias.publish,
                                                  .rewrite_frontier = alias.rewrite_frontier,
                                                  .alias            = std::move(alias.alias)});
            }
        } catch (...) { return {}; }
        return out;
    }

    [[nodiscard]] std::vector<CapturedContinuation>
    take_captured_continuations_lane(std::uint32_t lane) {
        if (lane >= max_concurrency) { return {}; }
        return std::exchange(lanes[lane].captured, {});
    }

    // A negative filter over the descriptor's prefix digests; never authorizes an import.
    [[nodiscard]] std::uint32_t
    preflight_continuation_metadata(const cache::SessionCandidateDescriptor& candidate,
                                    const PreparedPrompt& prompt) const noexcept {
        constexpr std::size_t kDigest = 32;
        try {
            const std::size_t size = prompt.token_ids.size();
            if (!prompt.identity.reusable || candidate.status != cache::CacheLookupStatus::Hit ||
                candidate.image_format_version != image::kImageVersion ||
                candidate.compatibility_key != continuation_key ||
                candidate.frontier_tokens == 0 || candidate.frontier_tokens > capacity ||
                candidate.frontier_prefix_digest.size() != kDigest ||
                candidate.boundary_tokens > candidate.frontier_tokens ||
                (candidate.boundary_tokens == 0) != candidate.boundary_prefix_digest.empty() ||
                (candidate.boundary_tokens != 0 &&
                 candidate.boundary_prefix_digest.size() != kDigest)) {
                return 0;
            }
            const auto frontier = static_cast<std::uint32_t>(candidate.frontier_tokens);
            const auto boundary = static_cast<std::uint32_t>(candidate.boundary_tokens);
            if (frontier < size && qwen_vl::prefix_filter_digest(image::kCodec, prompt, frontier) ==
                                       candidate.frontier_prefix_digest) {
                return frontier;
            }
            if (boundary != 0 && boundary < size &&
                qwen_vl::prefix_filter_digest(image::kCodec, prompt, boundary) ==
                    candidate.boundary_prefix_digest) {
                return boundary;
            }
        } catch (...) {}
        return 0;
    }

    // The depth an import of `candidate` would let the prompt continue from (zero: none). Checks
    // identity, metadata, digests and segment inventory; decode_continuation decodes the payload.
    [[nodiscard]] std::uint32_t preflight_continuation(const cache::ContinuationImage& candidate,
                                                       const PreparedPrompt& prompt,
                                                       std::uint32_t* divergence) const noexcept {
        if (divergence != nullptr) { *divergence = 0; }
        if (!prompt.identity.reusable) { return 0; }
        try {
            const ImageFacts facts = validate_image(candidate);
            if (divergence != nullptr) {
                *divergence = qwen_vl::prefix_divergence_tokens(prompt, facts.ledger);
            }
            return reusable_depth(prompt, facts.ledger, facts.identity, facts.frontier,
                                  facts.boundary);
        } catch (...) { return 0; }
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
        auto out     = std::make_shared<DecodedContinuation>();
        out->text_kv = image::kCodec.decode_paged(candidate.segments, image::kTextKvSegment,
                                                  kv->pool(), frontier);
        out->lane    = lane_segment(candidate, image::kLaneSegment);
        if (boundary) { out->checkpoint = lane_segment(candidate, image::kCheckpointSegment); }
        return out;
    }

    [[nodiscard]] ContinuationRestoreFailure
    import_continuation_lane(std::uint32_t lane, const cache::ContinuationImage& candidate,
                             const DecodedContinuation& decoded, const PreparedPrompt& prompt,
                             std::int32_t adapter, runtime::KvPageFootprint entitlement) noexcept {
        using Failure = ContinuationRestoreFailure;
        if (lane >= max_concurrency || running(lanes[lane]) || lanes[lane].retained ||
            lanes[lane].kv) {
            return Failure::LaneUnavailable;
        }
        if (adapter != -1) { return Failure::MetadataMismatch; }
        ImageFacts facts;
        try {
            facts = validate_image(candidate);
            if (reusable_depth(prompt, facts.ledger, facts.identity, facts.frontier,
                               facts.boundary) == 0) {
                return Failure::VerifyDepthMismatch;
            }
        } catch (...) { return Failure::MetadataMismatch; }
        if (decoded.text_kv.valid_tokens != facts.frontier ||
            decoded.lane.size() != kLaneStateBytes ||
            decoded.checkpoint.has_value() != facts.boundary.has_value() ||
            (decoded.checkpoint && decoded.checkpoint->size() != kLaneStateBytes)) {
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
                                                      std::string_view binding) {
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

    [[nodiscard]] MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.device      = device.device;
        out.max_context = capacity;
        out.kv_capacity = kv_capacity;
        out.kv_cache    = inputs.codec.storage;
        if (model.weights_arena != nullptr) {
            const DeviceArena& weights = *model.weights_arena;
            out.weights =
                ArenaMemorySummary{weights.capacity(), weights.used(), weights.peak_used()};
        }
        out.sequence =
            ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
        out.workspace =
            ArenaMemorySummary{workspace.capacity(), workspace.used(), workspace.peak_used()};
        out.kv_payload_bytes           = layout.kv.payload_bytes();
        out.text_kv_bytes              = layout.kv.payload_bytes();
        out.cuda_graph_allowance_bytes = graph_allowance_bytes;
        out.cuda_graph_observed_bytes  = graph_observed_bytes;
        return out;
    }

    void reset_memory_peaks() noexcept {
        if (model.weights_arena != nullptr) { model.weights_arena->reset_peak(); }
        persistent.reset_peak();
        workspace.reset_peak();
    }

    // ------------------------------------------------------------------ expert routing

    [[nodiscard]] static ExpertRouting expert_routing_layout() {
        ExpertRouting out;
        out.available = true;
        out.experts   = static_cast<std::uint32_t>(Text::experts);
        out.top_k     = static_cast<std::uint32_t>(Text::experts_per_token);
        for (int layer = 0; layer < Text::layers; ++layer) {
            out.rows.push_back(ExpertRoutingRow{.label = "L" + std::to_string(layer),
                                                .layer = static_cast<std::uint32_t>(layer),
                                                .pass  = 1});
        }
        return out;
    }

    void begin_expert_routing_read() {
        CUDA_CHECK(cudaMemcpyAsync(route_host.data(), route_counts.data, route_host.size(),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaEventRecord(route_read, device.stream));
    }

    [[nodiscard]] bool expert_routing_read_ready() const {
        const cudaError_t status = cudaEventQuery(route_read);
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        return true;
    }

    void wait_expert_routing_read() const { CUDA_CHECK(cudaEventSynchronize(route_read)); }

    [[nodiscard]] std::span<const std::uint32_t> expert_routing_counts() const noexcept {
        return {static_cast<const std::uint32_t*>(route_host.data()), kRouteCounterCells};
    }

    // ------------------------------------------------------------------------------ state

    const Model& model;
    DeviceContext& device;
    const std::string model_id;
    const std::string weights_id;
    const std::vector<std::uint8_t> artifact_fingerprint;
    const PlanInputs inputs;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const std::uint32_t prefill_chunk;
    const IoLayout io_layout;
    const PersistentLayout<Variant> layout;
    const StageWorkspace stages;

    DeviceArena persistent;
    WorkspaceArena workspace;
    std::optional<LayeredPagedKVCache> kv;
    std::vector<Tensor> index_keys; // per QSA layer, the index plane as [128, 16, pages]
    Tensor conv, recurrent, tails, ngram, ple_history, token_counts, route_counts, hc_sync, io,
        egress;
    ops::SamplingConfig* sampling_device = nullptr;

    PinnedHostBuffer io_host;
    PinnedHostBuffer egress_host;
    PinnedHostBuffer ingress_host;
    PinnedHostBuffer sampled_host;
    std::array<TokenId, kMaximumConcurrency> egress_rows{};
    const ops::NgramHashParameters ngram_params;

    // Decode rounds: the pinned frame, its device copy, the sampled tokens, and the exact-B
    // graph family over the context profiles.
    DecodeIngress* ingress = nullptr;
    void* ingress_device   = nullptr;
    Tensor sampled;
    const std::vector<GraphExecutionProfile> decode_profiles;
    DecodeGraphFamily graphs;
    const std::size_t graph_allowance_bytes;
    std::size_t graph_observed_bytes = 0;
    // Qualification hook: the logits BF16 [vocab_rows, B] of the last decode round of B rows, in
    // its column (ascending lane) order. A stable workspace view, valid until the next span.
    std::array<Tensor, kMaximumConcurrency> decode_logits{};

    static constexpr std::size_t kRouteCounterCells =
        2U * static_cast<std::size_t>(Text::layers) * static_cast<std::size_t>(Text::experts);
    PinnedHostBuffer route_host{kRouteCounterCells * sizeof(std::uint32_t)};
    cudaEvent_t route_read = make_event();

    std::array<LaneState, kMaximumConcurrency> lanes{};

    SpanObserver* observer = nullptr;

    // Continuation identity and transfers. The turn-checkpoint buffers are declared before the
    // streams that write them so the streams drain first on destruction.
    cache::Bytes continuation_key;
    std::vector<PinnedHostBuffer> checkpoint_host;
    mutable PinnedTransferBuffer continuation_transfer{kContinuationTransferBytes};
    mutable PinnedTransferBuffer export_transfer{kContinuationTransferBytes};
    CudaStream checkpoint_stream;
    CudaStream export_stream;
    CudaEvent checkpoint_fork;
    std::array<LaneEvents, kMaximumConcurrency> events;

    // ---------------------------------------------------------------------- lane state image
    //
    // The fixed state of one lane, in image order (continuation_image.h): per GDN layer the
    // convolution window, per GDN layer the recurrent state, per QSA layer the index tail, the
    // n-gram history and the PLE mix history. Every slot tensor is lane-major inside a layer, so
    // each is one strided run.

    static constexpr std::size_t kConvRun =
        sizeof(std::uint16_t) * static_cast<std::size_t>(Text::conv_dim) * Text::conv_state;
    static constexpr std::size_t kRecurrentRun = sizeof(float) *
                                                 static_cast<std::size_t>(Text::gdn_head_dim) *
                                                 Text::gdn_head_dim * Text::gdn_v_heads;
    static constexpr std::size_t kTailRun = sizeof(std::uint16_t) * ops::kQsaTailWords;
    static constexpr std::size_t kNgramRun = sizeof(std::int32_t) * 2U;
    static constexpr std::size_t kPleRun =
        sizeof(std::uint16_t) * static_cast<std::size_t>(Text::residual) * Text::ple_history;
    static constexpr std::size_t kLaneStateBytes =
        Text::gdn_layers * (kConvRun + kRecurrentRun) + Text::qsa_layers * kTailRun + kNgramRun +
        kPleRun;

    [[nodiscard]] std::vector<StatePiece> lane_pieces(std::uint32_t lane) const {
        std::vector<StatePiece> out;
        out.reserve(5);
        std::size_t offset = 0;
        const auto add = [&](const Tensor& slots, std::size_t run, int layers) {
            out.push_back(StatePiece{.device       = static_cast<std::uint8_t*>(slots.data) +
                                                     static_cast<std::size_t>(lane) * run,
                                     .device_pitch = run * max_concurrency,
                                     .offset       = offset,
                                     .host_pitch   = run,
                                     .width        = run,
                                     .height       = static_cast<std::size_t>(layers)});
            offset += run * static_cast<std::size_t>(layers);
        };
        add(conv, kConvRun, Text::gdn_layers);
        add(recurrent, kRecurrentRun, Text::gdn_layers);
        add(tails, kTailRun, Text::qsa_layers);
        add(ngram, kNgramRun, 1);
        add(ple_history, kPleRun, 1);
        if (offset != kLaneStateBytes) {
            throw std::logic_error("Qwen4 lane state layout does not match its byte count");
        }
        return out;
    }

private:
    [[nodiscard]] static cudaEvent_t make_event() {
        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    void require_lane(std::uint32_t lane) const {
        if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    }

    [[nodiscard]] static bool running(const LaneState& state) noexcept {
        return state.lifecycle == Lifecycle::Prefilling || state.lifecycle == Lifecycle::Active ||
               state.lifecycle == Lifecycle::Pending;
    }

    [[nodiscard]] std::uint64_t service_work(const runtime::RequestPlanSummary& summary,
                                             std::uint32_t reuse_base) const {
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

    static void validate_token(TokenId token) {
        if (token < 0 || token >= Text::token_domain) {
            throw RoundFault("sampled token " + std::to_string(token) +
                             " is outside the vocabulary");
        }
    }

    // A fresh sequence: zero recurrent and convolution state, zero PLE history, EOS n-gram
    // history. QSA tails need no reset: a sequence starts on a group boundary.
    void reset_lane_state(std::uint32_t lane) {
        const auto l = static_cast<std::int32_t>(lane);
        // GDN slots are lane-major inside each layer: one strided clear per state.
        for (const auto& [state, lane_dim] : {std::pair{&conv, 1}, std::pair{&recurrent, 2}}) {
            const Tensor one   = state->slice(lane_dim + 1, 0, 1).slice(lane_dim, l, 1);
            const std::size_t width = one.bytes();
            const std::size_t pitch = width * max_concurrency;
            CUDA_CHECK(cudaMemset2DAsync(one.data, pitch, 0, width,
                                         static_cast<std::size_t>(Text::gdn_layers),
                                         device.stream));
        }
        const Tensor history = ple_history.slice(2, l, 1);
        CUDA_CHECK(cudaMemsetAsync(history.data, 0, history.bytes(), device.stream));
        const std::array<std::int32_t, 2> eos{Text::eos_token, Text::eos_token};
        auto* host = static_cast<std::int32_t*>(io_host.data());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::copy(eos.begin(), eos.end(), host);
        const Tensor seed = ngram.slice(1, l, 1);
        CUDA_CHECK(cudaMemcpyAsync(seed.data, host, seed.bytes(), cudaMemcpyHostToDevice,
                                   device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }

    // An in-flight checkpoint capture may still read the lane; its bytes are simply never used,
    // and every later access to the lane or its buffer first orders after that capture.
    void clear_lane(std::uint32_t lane) noexcept {
        LaneState& state = lanes[lane];
        state.kv.reset();
        state.prompt.reset();
        state.ledger.clear();
        state.identity.clear();
        state.rope_delta         = 0;
        state.execution_frontier = 0;
        state.ledger_frontier    = 0;
        state.retained           = false;
        state.reusable           = false;
        state.checkpoint         = {};
        state.reuse              = PrefixReusePath::FullReset;
        state.reuse_base         = 0;
        state.capture_frontiers.clear();
        state.captured.clear();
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

    // The deepest resident depth the prompt continues from: the frontier, else the boundary,
    // each only strictly inside the prompt and when the prompt repeats the ledger through it.
    [[nodiscard]] static std::uint32_t
    reusable_depth(const PreparedPrompt& prompt, const std::vector<TokenId>& ledger,
                   const qwen_vl::ResidentPrefixIdentity& identity, std::uint32_t frontier,
                   std::optional<std::uint32_t> boundary) {
        const auto matches = [&](std::uint32_t depth) {
            return depth != 0 && depth < prompt.token_ids.size() &&
                   qwen_vl::prefix_matches(prompt, ledger, identity, depth);
        };
        if (matches(frontier)) { return frontier; }
        if (boundary && matches(*boundary)) { return *boundary; }
        return 0;
    }

    // ------------------------------------------------------------------- turn checkpoints

    // Captures the lane state at `frontier` (the prompt end) into the lane's pinned buffer on the
    // checkpoint stream, overlapping the host's first-token work; the first decode round waits.
    void capture_checkpoint(std::uint32_t lane, std::uint32_t frontier) {
        cudaStream_t stream = checkpoint_stream.get();
        CUDA_CHECK(cudaEventRecord(checkpoint_fork.get(), device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, checkpoint_fork.get(), 0));
        pieces_to_buffer(lane_pieces(lane), checkpoint_host[lane].data(), stream);
        CUDA_CHECK(cudaEventRecord(events[lane].checkpoint.get(), stream));
        lanes[lane].checkpoint      = TurnCheckpoint{.valid = true, .frontier = frontier};
        lanes[lane].capture_pending = true;
    }

    // Orders the device stream after a pending capture before the lane's state is rewritten.
    void order_after_checkpoint(std::uint32_t lane) {
        if (!lanes[lane].capture_pending) { return; }
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint.get(), 0));
        lanes[lane].capture_pending = false;
    }

    // The lane's checkpoint bytes once its capture has landed, for a host reader or writer.
    [[nodiscard]] std::uint8_t* settled_checkpoint_host(std::uint32_t lane) const {
        CUDA_CHECK(cudaEventSynchronize(events[lane].checkpoint.get()));
        return static_cast<std::uint8_t*>(checkpoint_host[lane].data());
    }

    // ------------------------------------------------------------------- continuation images

    // The state of the lane at `frontier` as an image whose ledger is `ledger` (the executed
    // tokens, plus the sampled token of a completed turn) with its prefix identity, and the turn
    // checkpoint at `boundary`.
    [[nodiscard]] cache::ContinuationImage
    build_image(std::uint32_t lane, std::uint32_t frontier, const std::vector<TokenId>& ledger,
                const qwen_vl::ResidentPrefixIdentitySnapshot& identity, std::int32_t rope_delta,
                std::optional<std::uint32_t> boundary, PinnedTransferBuffer& transfer,
                cudaStream_t stream) const {
        const LaneState& state = lanes[lane];
        cache::ContinuationImage out;
        out.format_version         = image::kImageVersion;
        out.compatibility_key      = continuation_key;
        out.frontier_tokens        = frontier;
        out.boundary_tokens        = boundary.value_or(0);
        out.prefix_identity        = qwen_vl::encode_prefix(image::kCodec, ledger, identity);
        out.frontier_prefix_digest =
            qwen_vl::prefix_filter_digest(image::kCodec, ledger, identity, frontier);
        if (boundary) {
            out.boundary_prefix_digest =
                qwen_vl::prefix_filter_digest(image::kCodec, ledger, identity, *boundary);
        }
        out.frontier_metadata = image::encode_frontier(image::FrontierMetadata{
            .execution_frontier = frontier,
            .ledger_frontier    = static_cast<std::uint32_t>(ledger.size()),
            .rope_delta         = rope_delta});
        out.boundary_metadata = image::encode_boundary(boundary);
        image::kCodec.emit_paged(out.segments, image::kTextKvSegment,
                                 export_paged_kv_logical(*state.kv, frontier, transfer, stream));
        cache::Bytes current(kLaneStateBytes);
        pieces_to_bytes(lane_pieces(lane), current, transfer, stream);
        out.segments.emplace(image::kLaneSegment, std::move(current));
        if (boundary) {
            const std::uint8_t* host = settled_checkpoint_host(lane);
            out.segments.emplace(image::kCheckpointSegment,
                                 cache::Bytes(host, host + kLaneStateBytes));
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
            state.identity.size() != state.ledger.size() ||
            (state.checkpoint.valid && state.checkpoint.frontier > frontier)) {
            throw std::logic_error("lane is not a complete exportable continuation");
        }
        return build_image(lane, frontier, state.ledger,
                           state.identity.export_prefix(state.ledger.size()), state.rope_delta,
                           state.checkpoint.valid ? std::optional(state.checkpoint.frontier)
                                                  : std::nullopt,
                           transfer, stream);
    }

    struct ImageFacts {
        std::uint32_t frontier = 0;
        std::optional<std::uint32_t> boundary;
        std::int32_t rope_delta = 0;
        std::vector<TokenId> ledger;
        qwen_vl::ResidentPrefixIdentity identity;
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
        facts.frontier   = metadata.execution_frontier;
        facts.rope_delta = metadata.rope_delta;
        facts.boundary   = image::decode_boundary(candidate.boundary_metadata);
        if (facts.frontier == 0 || facts.frontier > capacity ||
            candidate.frontier_tokens != facts.frontier ||
            candidate.boundary_tokens != facts.boundary.value_or(0) ||
            (facts.boundary && (*facts.boundary == 0 || *facts.boundary > facts.frontier))) {
            throw std::invalid_argument("continuation image frontiers are inconsistent");
        }
        qwen_vl::PrefixData prefix = qwen_vl::decode_prefix(
            image::kCodec, candidate.prefix_identity, static_cast<std::size_t>(capacity) + 1U);
        if (prefix.ledger.size() != metadata.ledger_frontier ||
            !prefix.identity.vision_items.empty() ||
            std::any_of(prefix.ledger.begin(), prefix.ledger.end(),
                        [](TokenId token) { return token < 0 || token >= Text::token_domain; })) {
            throw std::invalid_argument("continuation image ledger is invalid");
        }
        if (qwen_vl::prefix_filter_digest(image::kCodec, prefix.ledger, prefix.identity,
                                          facts.frontier) != candidate.frontier_prefix_digest ||
            (facts.boundary
                 ? qwen_vl::prefix_filter_digest(image::kCodec, prefix.ledger, prefix.identity,
                                                 *facts.boundary) !=
                       candidate.boundary_prefix_digest
                 : !candidate.boundary_prefix_digest.empty())) {
            throw std::invalid_argument("continuation image prefix digests do not match");
        }
        if (!image::has_inventory(candidate, image::segment_inventory(kv->pool().plane_count(),
                                                                      facts.boundary.has_value()))) {
            throw std::invalid_argument("continuation image segment inventory differs");
        }
        facts.ledger = std::move(prefix.ledger);
        facts.identity.restore(std::move(prefix.identity));
        return facts;
    }

    [[nodiscard]] static cache::Bytes lane_segment(const cache::ContinuationImage& candidate,
                                                   std::string_view name) {
        const auto found = candidate.segments.find(std::string(name));
        if (found == candidate.segments.end() || found->second.size() != kLaneStateBytes) {
            throw std::invalid_argument("continuation lane state is missing or missized");
        }
        return found->second;
    }

    // Installs a validated, decoded image into a free lane as its retained continuation: the KV,
    // the lane state at the frontier and the turn checkpoint.
    void install_image(std::uint32_t lane, ImageFacts&& facts, const DecodedContinuation& decoded,
                       std::uint32_t pages) {
        LaneState& state         = lanes[lane];
        std::uint8_t* checkpoint = settled_checkpoint_host(lane);
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint.get(), 0));
        state.checkpoint = {};
        state.kv.emplace(kv->pool().reserve(pages));
        import_paged_kv_logical(*state.kv, decoded.text_kv, continuation_transfer, device.stream);
        state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
        bytes_to_pieces(lane_pieces(lane), decoded.lane, continuation_transfer, device.stream);
        device.synchronize();
        if (facts.boundary) {
            std::memcpy(checkpoint, decoded.checkpoint->data(), decoded.checkpoint->size());
            state.checkpoint = TurnCheckpoint{.valid = true, .frontier = *facts.boundary};
        }
        state.ledger             = std::move(facts.ledger);
        state.identity           = std::move(facts.identity);
        state.rope_delta         = facts.rope_delta;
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
        const bool last = end == state.prompt_tokens;
        const std::span<const TokenId> ids(state.prompt->token_ids);
        run_span(lane, ids.subspan(begin, end - begin), begin, last);
        TokenId token = 0;
        if (last) { token = read_sampled(); }
        device.synchronize();
        state.cursor = end;
        if (capture != state.capture_frontiers.end() && *capture == end) {
            const std::vector<TokenId> prefix(ids.begin(), ids.begin() + end);
            state.captured.push_back(CapturedContinuation{
                .depth = end,
                .image = build_image(lane, end, prefix, state.identity.export_prefix(end),
                                     state.rope_delta, std::nullopt, continuation_transfer,
                                     device.stream)});
        }
        if (last && state.reusable) { capture_checkpoint(lane, end); }
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        runtime::PrefillStepResult result;
        result.summary = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                               .reused_prompt_tokens = state.reuse_base,
                                               .prefix_reuse_path    = state.reuse};
        result.processed_prompt_tokens = end - begin;
        result.host_input_consumed     = true;
        if (!last) { return result; }

        validate_token(token);
        state.ledger.push_back(token);
        state.identity.append_generated(1, state.rope_delta);
        egress_rows[0] = token;
        state.prompt.reset();
        state.pending   = PendingKind::Begin;
        state.lifecycle = Lifecycle::Pending;
        result.complete = true;
        result.round = runtime::GeneratedRound{.tokens = std::span<const TokenId>(egress_rows.data(), 1)};
        return result;
    }

    [[nodiscard]] TokenId read_sampled() {
        CUDA_CHECK(cudaMemcpyAsync(egress_host.data(), egress.data, sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        return *static_cast<const std::int32_t*>(egress_host.data());
    }

    // ---------------------------------------------------------------------------- span

    // The device controls of one span: B rows of T consecutive columns each, packed row-major. A
    // prefill span is one lane's T columns; a decode round is B rows of one column.
    struct SpanControl {
        std::int32_t tokens = 0; // T
        std::int32_t rows   = 0; // B
        Tensor ids;              // I32 [T*B]
        Tensor positions;        // I32 [T,B] sequence positions
        Tensor rope;             // I32 [T*B,3] rotary coordinates, plane-major
        Tensor starts;           // I32 [B] first position of each row
        Tensor lanes;            // I32 [B] KV table row and fixed-state slot of each row
        Tensor tail_slots;       // I32 [2,B] QSA index tail slot (in, out)
        Tensor segments;         // I32 [2,S] PLE segment of each history column
        Tensor ngram;            // I32 [2,S] n-gram histories
        Tensor ple_history;      // BF16 [residual,9,S] PLE mix histories
        std::int32_t prefill_lane = -1; // the lane of a prefill span; -1 for a decode round
        std::int32_t max_context  = 0;  // host bound on every row's start + T
        TextPhase phase           = TextPhase::Prefill;
        RoutePhase route          = RoutePhase::Prefill;
        bool observe              = false; // report layer outputs to the observer
    };

    [[nodiscard]] Tensor io_i32(std::int32_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::int32_t*>(io.data) + offset, DType::I32, shape);
    }

    [[nodiscard]] Tensor ingress_i32(std::size_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::byte*>(ingress_device) + offset, DType::I32, shape);
    }

    // One lane's `tokens` at positions [begin, begin + W): every layer, then (with `sample`) the
    // last column's readout and one sampled token in egress[0].
    void run_span(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t begin,
                  bool sample) {
        const auto width = static_cast<std::int32_t>(tokens.size());
        if (width <= 0 || width > static_cast<std::int32_t>(prefill_chunk)) {
            throw std::logic_error("Qwen4 span width is outside the planned chunk");
        }
        cudaStream_t s = device.stream;
        stage_io(lane, tokens, begin);
        const auto l               = static_cast<std::int32_t>(lane);
        const std::int32_t control = io_layout.controls();
        SpanControl c;
        c.tokens       = width;
        c.rows         = 1;
        c.ids          = io_i32(io_layout.tokens(), {width});
        c.positions    = io_i32(io_layout.positions(), {width, 1});
        c.rope         = io_i32(io_layout.rope(), {width, 3});
        c.starts       = io_i32(control, {1});
        c.lanes        = io_i32(control + 1, {1});
        c.tail_slots   = io_i32(control + 2, {2, 1});
        c.segments     = io_i32(control + 4, {2, 1});
        c.ngram        = ngram.slice(1, l, 1);
        c.ple_history  = ple_history.slice(2, l, 1);
        c.prefill_lane = l;
        c.max_context  = static_cast<std::int32_t>(begin) + width;
        c.phase        = TextPhase::Prefill;
        c.route        = RoutePhase::Prefill;
        c.observe      = observer != nullptr;
        const Tensor logical = io_i32(control + 6, {1});

        workspace.reset();
        SpanBuffers<Text> span = SpanBuffers<Text>::alloc(workspace, width);
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        run_layers(c, span, hc_work);

        const bool every = observer != nullptr && observer->every_position();
        if (every) {
            for (std::int32_t first = 0; first < width; first += kReadoutBlock) {
                const std::int32_t count = std::min(kReadoutBlock, width - first);
                auto scope               = workspace.scope();
                HeadBuffers<Text> head   = readout(span, hc_work, first, count);
                observer->readout(begin + static_cast<std::uint32_t>(first), head.hidden,
                                  head.logits);
            }
        }
        if (!sample) { return; }
        auto scope             = workspace.scope();
        HeadBuffers<Text> head = readout(span, hc_work, width - 1, 1);
        if (observer != nullptr && !every) {
            observer->readout(begin + static_cast<std::uint32_t>(width - 1), head.hidden,
                              head.logits);
        }
        WorkspaceArena sample_work(workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1)));
        Tensor out(egress.data, DType::I32, {1});
        ops::sample(head.logits, out, Text::token_domain, sampling_device + lane, logical,
                    ops::kSamplePurposePrefill, sample_work, s);
    }

    // One decode round of `rows` staged rows (ingress rows [0,rows)): the ingress upload, every
    // layer, the readout of every row, sampling, and the sampled tokens' download. This is the
    // body every decode graph captures; it reads no host value at execution time except the
    // pinned ingress frame it uploads, and starts the gated residual's counters at zero.
    void decode_round(std::int32_t rows, std::int32_t max_context) {
        cudaStream_t s = device.stream;
        CUDA_CHECK(cudaMemsetAsync(hc_sync.data, 0, hc_sync.bytes(), s));
        CUDA_CHECK(cudaMemcpyAsync(ingress_device, ingress, sizeof(DecodeIngress),
                                   cudaMemcpyHostToDevice, s));
        SpanControl c;
        c.tokens      = 1;
        c.rows        = rows;
        c.ids         = ingress_i32(offsetof(DecodeIngress, tokens), {rows});
        c.positions   = ingress_i32(offsetof(DecodeIngress, positions), {1, rows});
        c.rope        = ingress_i32(offsetof(DecodeIngress, rope), {rows, 3});
        c.starts      = ingress_i32(offsetof(DecodeIngress, positions), {rows});
        c.lanes       = ingress_i32(offsetof(DecodeIngress, lanes), {rows});
        c.tail_slots  = ingress_i32(offsetof(DecodeIngress, tail_slots), {2, rows});
        c.segments    = ingress_i32(offsetof(DecodeIngress, segments),
                                    {2, static_cast<std::int32_t>(max_concurrency)});
        c.ngram       = ngram;
        c.ple_history = ple_history;
        c.max_context = max_context;
        c.phase       = TextPhase::Verify;
        c.route       = RoutePhase::Decode;
        const Tensor logical = ingress_i32(offsetof(DecodeIngress, logical), {rows});
        const auto* configs  = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(ingress_device) + offsetof(DecodeIngress, sampling));

        workspace.reset();
        SpanBuffers<Text> span = SpanBuffers<Text>::alloc(workspace, rows);
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        run_layers(c, span, hc_work);
        auto scope             = workspace.scope();
        HeadBuffers<Text> head = readout(span, hc_work, 0, rows);
        decode_logits[static_cast<std::size_t>(rows - 1)] = head.logits;
        WorkspaceArena sample_work(workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1)));
        Tensor out = sampled.slice(0, 0, rows);
        ops::sample(head.logits, out, Text::token_domain, configs, logical,
                    ops::kSamplePurposeDecode, sample_work, s);
        CUDA_CHECK(cudaMemcpyAsync(sampled_host.data(), sampled.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                                   cudaMemcpyDeviceToHost, s));
    }

    // Every layer of a span over the embedding of `c.ids`; span.residual holds the final
    // four-stream residual.
    void run_layers(const SpanControl& c, SpanBuffers<Text>& span, WorkspaceArena& hc_work) {
        cudaStream_t s    = device.stream;
        auto* counts_base = static_cast<std::uint32_t*>(route_counts.data) +
                            static_cast<std::size_t>(c.route) * Text::layers * Text::experts;
        const bool observe = c.observe && observer != nullptr;

        Tensor* w_now  = &span.w0;
        Tensor* w_next = &span.w1;
        ops::embedding(c.ids, model.token_embedding, span.y, s);
        ops::gated_residual_expand_read(span.y, attention_hc(0), kEps, span.residual, span.x,
                                        *w_now, hc_work, hc_sync, s);
        for (int layer = 0; layer < Text::layers; ++layer) {
            if (is_qsa(layer)) {
                qsa_mixer(layer / 4, c, span);
            } else {
                gdn_mixer(gdn_index(layer), c, span);
            }
            ops::gated_residual_combine_read(span.residual, span.y, *w_now, moe_hc(layer), kEps,
                                             span.residual, span.x, *w_next, hc_work, hc_sync, s);
            std::swap(w_now, w_next);
            {
                auto scope = workspace.scope();
                WorkspaceArena moe_work(workspace.alloc_bytes(std::max<std::size_t>(stages.moe, 1)));
                Variant::post_mixer(span.x, post_mixer(layer), span.y, c.phase, moe_work, s,
                                    counts_base + static_cast<std::size_t>(layer) * Text::experts);
            }
            if (layer == Text::ple_layer - 1) {
                ops::gated_residual_combine(span.residual, span.y, *w_now, span.residual, s);
                if (observe) { observer->layer_output(layer, span.residual); }
                ple(c, span);
                ops::gated_residual_read(span.residual, attention_hc(layer + 1), kEps, span.x,
                                         *w_next, hc_work, hc_sync, s);
                std::swap(w_now, w_next);
            } else if (layer + 1 < Text::layers) {
                ops::gated_residual_combine_read(span.residual, span.y, *w_now,
                                                 attention_hc(layer + 1), kEps, span.residual,
                                                 span.x, *w_next, hc_work, hc_sync, s);
                std::swap(w_now, w_next);
                if (observe) { observer->layer_output(layer, span.residual); }
            } else {
                ops::gated_residual_combine(span.residual, span.y, *w_now, span.residual, s);
                if (observe) { observer->layer_output(layer, span.residual); }
            }
        }
    }

    // The final mixer read and the head over columns [first, first + count).
    [[nodiscard]] HeadBuffers<Text> readout(const SpanBuffers<Text>& span,
                                            WorkspaceArena& hc_work, std::int32_t first,
                                            std::int32_t count) {
        cudaStream_t s         = device.stream;
        HeadBuffers<Text> head = HeadBuffers<Text>::alloc(workspace, count);
        Tensor hidden          = head.hidden.slice(1, 0, count);
        Tensor no_inject;
        ops::gated_residual_read(span.residual.slice(1, first, count), model.final_mixer, kEps,
                                 hidden, no_inject, hc_work, hc_sync, s);
        auto scope = workspace.scope();
        WorkspaceArena head_work(workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1)));
        ops::linear(hidden, model.output_head, head.logits, ops::LinearPolicy::A16Only, head_work,
                    s);
        return head;
    }

    void stage_io(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t begin) {
        const auto width = static_cast<std::int32_t>(tokens.size());
        auto* host       = static_cast<std::int32_t*>(io_host.data());
        // The previous span's copy has completed: every span ends on a host synchronization.
        for (std::int32_t t = 0; t < width; ++t) {
            const auto position = static_cast<std::int32_t>(begin) + t;
            host[io_layout.tokens() + t]    = tokens[static_cast<std::size_t>(t)];
            host[io_layout.positions() + t] = position;
            for (int axis = 0; axis < 3; ++axis) {
                host[io_layout.rope() + axis * width + t] = position; // Text: T = H = W
            }
        }
        std::int32_t* controls = host + io_layout.controls();
        controls[0]            = static_cast<std::int32_t>(begin);
        controls[1]            = static_cast<std::int32_t>(lane);
        controls[2]            = static_cast<std::int32_t>(lane);
        controls[3]            = static_cast<std::int32_t>(lane);
        controls[4]            = 0;
        controls[5]            = width;
        controls[6]            = static_cast<std::int32_t>(begin) + width;
        controls[7]            = 0;
        CUDA_CHECK(cudaMemcpyAsync(io.data, host, io.bytes(), cudaMemcpyHostToDevice,
                                   device.stream));
        CUDA_CHECK(cudaMemcpyAsync(sampling_device + lane, &lanes[lane].sampling,
                                   sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice,
                                   device.stream));
    }

    // ------------------------------------------------------------------------ decode frame

    // Column `column` of a round of `rows` rows: lane `lane` decodes `token` at `frontier`.
    void stage_decode_row(std::int32_t column, std::int32_t rows, std::uint32_t lane,
                          TokenId token, std::uint32_t frontier,
                          const ops::SamplingConfig& sampling_config) {
        const auto c        = static_cast<std::size_t>(column);
        const auto position = static_cast<std::int32_t>(frontier);
        const auto l        = static_cast<std::int32_t>(lane);
        ingress->tokens[c]    = token;
        ingress->positions[c] = position;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            ingress->rope[axis * static_cast<std::size_t>(rows) + c] = position; // T = H = W
        }
        ingress->lanes[c]              = l;
        ingress->tail_slots[2 * c]     = l;
        ingress->tail_slots[2 * c + 1] = l;
        ingress->logical[c]            = position + 1;
        ingress->sampling[c]           = sampling_config;
    }

    // The PLE segment of every lane over the staged rows (ascending lanes): one column for an
    // active lane, an empty segment at the next column for an inactive one.
    void stage_decode_segments(std::int32_t rows) {
        std::int32_t column = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const bool active =
                column < rows &&
                ingress->lanes[static_cast<std::size_t>(column)] == static_cast<std::int32_t>(lane);
            ingress->segments[2 * lane]     = column;
            ingress->segments[2 * lane + 1] = active ? 1 : 0;
            column += active ? 1 : 0;
        }
        if (column != rows) { throw std::logic_error("decode rows are not in ascending lane order"); }
    }

    // The context bound of the profile serving `frontier`, used by eager and captured rounds alike.
    [[nodiscard]] std::int32_t decode_context(std::uint32_t frontier) const {
        for (const GraphExecutionProfile& profile : decode_profiles) {
            if (frontier <= profile.max) { return static_cast<std::int32_t>(profile.max) + 1; }
        }
        throw std::logic_error("decode frontier exceeds the planned context");
    }

    // Captures one definition per exact batch size and context profile and instantiates one
    // executable per batch size and topology class. Capture rows own one private KV page each,
    // repeated across their block-table row so every representative address is valid; they are
    // released afterwards and a request rebinds its row on admission.
    void prepare_decode_graphs() {
        PagedKVPool& pool = kv->pool();
        if (pool.page_group_count() < max_concurrency) {
            throw std::invalid_argument("Qwen4 KV cannot provide one page per concurrent request");
        }
        cudaStream_t s = device.stream;
        std::vector<PagedKVAllocation> rows_kv;
        rows_kv.reserve(max_concurrency);
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            rows_kv.push_back(pool.reserve(1));
            PagedKVAllocation& allocation = rows_kv.back();
            allocation.bind_row(static_cast<std::int32_t>(row), s);
            allocation.materialize_pages(1, s);
            const std::vector<std::int32_t> repeated(pool.logical_page_capacity(),
                                                     allocation.page_ids().front());
            Tensor table = pool.block_table_row(static_cast<std::int32_t>(row));
            CUDA_CHECK(cudaMemcpyAsync(table.data, repeated.data(), table.bytes(),
                                       cudaMemcpyHostToDevice, s));
            device.synchronize();
        }

        std::size_t free_before = 0;
        std::size_t total       = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));

        const auto prepare = [&](std::uint32_t frontier, std::uint32_t batch) {
            workspace.reset();
            std::vector<std::int32_t> pages;
            for (std::uint32_t row = 0; row < batch; ++row) {
                pages.push_back(rows_kv[row].page_ids().front());
                reset_lane_state(row);
            }
            pool.zero_pages(pages, s);
            CUDA_CHECK(cudaMemsetAsync(tails.data, 0, tails.bytes(), s));
            *ingress = DecodeIngress{};
            for (std::uint32_t row = 0; row < batch; ++row) {
                stage_decode_row(static_cast<std::int32_t>(row), static_cast<std::int32_t>(batch),
                                 row, 0, frontier, ops::SamplingConfig{});
            }
            stage_decode_segments(static_cast<std::int32_t>(batch));
        };

        // One eager round materializes code and library state before capture.
        prepare(decode_profiles.front().min, 1);
        decode_round(1, static_cast<std::int32_t>(decode_profiles.front().max) + 1);
        device.synchronize();

        graphs.profiles.reserve(decode_profiles.size() * max_concurrency);
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            for (const GraphExecutionProfile planned : decode_profiles) {
                graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = graphs.profiles.back();
                profile.batch_size             = batch;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class = planned.topology_class * max_concurrency + (batch - 1U);
                const auto rows        = static_cast<std::int32_t>(batch);
                const auto context     = static_cast<std::int32_t>(planned.max) + 1;
                profile.definition.capture(s, [&] { decode_round(rows, context); });
            }
        }
        instantiate_graph_family(graphs, "Qwen4 decode", device, prepare);
        device.synchronize();
        std::size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        graph_observed_bytes = free_before > free_after ? free_before - free_after : 0;

        // Representative rounds leave no telemetry or lane state behind.
        CUDA_CHECK(cudaMemsetAsync(route_counts.data, 0, route_counts.bytes(), s));
        *ingress = DecodeIngress{};
        device.synchronize();
    }

    // ------------------------------------------------------------------------- mixers

    [[nodiscard]] static constexpr bool is_qsa(int layer) noexcept { return layer % 4 == 3; }

    [[nodiscard]] static constexpr int gdn_index(int layer) noexcept {
        return layer - (layer + 1) / 4;
    }

    [[nodiscard]] const ops::GatedResidualWeights& attention_hc(int layer) const {
        return is_qsa(layer) ? model.qsa_layers[static_cast<std::size_t>(layer / 4)].attention_hc
                             : model.gdn_layers[static_cast<std::size_t>(gdn_index(layer))]
                                   .attention_hc;
    }

    [[nodiscard]] const ops::GatedResidualWeights& moe_hc(int layer) const {
        return is_qsa(layer) ? model.qsa_layers[static_cast<std::size_t>(layer / 4)].moe_hc
                             : model.gdn_layers[static_cast<std::size_t>(gdn_index(layer))].moe_hc;
    }

    [[nodiscard]] const typename Variant::PostMixerWeights& post_mixer(int layer) const {
        return is_qsa(layer) ? model.qsa_layers[static_cast<std::size_t>(layer / 4)].post_mixer
                             : model.gdn_layers[static_cast<std::size_t>(gdn_index(layer))]
                                   .post_mixer;
    }

    void qsa_mixer(int index, const SpanControl& c, SpanBuffers<Text>& span) {
        cudaStream_t s       = device.stream;
        const auto& w        = model.qsa_layers[static_cast<std::size_t>(index)];
        const std::int32_t t = c.tokens;
        const std::int32_t r = c.rows;
        const std::int32_t n = t * r;
        auto scope           = workspace.scope();
        QsaBuffers<Text> b   = QsaBuffers<Text>::alloc(workspace, n);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.qsa, 1)));

        Variant::qsa_projection(span.x, w.projection, b.query, b.gate, b.key, b.value, b.index,
                                c.phase, work, s);
        Tensor q  = b.query.view({Text::head_dim, Text::q_heads, n});
        Tensor k  = b.key.view({Text::head_dim, Text::kv_heads, n});
        Tensor qn = b.query_normed.view({Text::head_dim, Text::q_heads, n});
        Tensor kn = b.key_normed.view({Text::head_dim, Text::kv_heads, n});
        ops::rmsnorm(q, w.query_norm, kEps, true, qn, s);
        ops::rmsnorm(k, w.key_norm, kEps, true, kn, s);
        ops::rope(c.rope, Text::rotary_dim, Text::rope_theta, ops::RopeFrequency::ReciprocalPower,
                  qn, kn, s);

        const ops::QsaIndexBatch batch{.keys   = index_keys[static_cast<std::size_t>(index)],
                                       .tables = kv->pool().block_tables(),
                                       .rows   = c.lanes,
                                       .starts = c.starts};
        Tensor layer_tails = tails.slice(2, index, 1).view(
            {ops::kQsaTailWords, static_cast<std::int32_t>(max_concurrency)});
        Tensor index_query = b.index_query.view({Text::index_q_heads * Text::index_dim, t, r});
        ops::qsa_index_prepare(b.index.view({Text::index_rows, t, r}), c.rope, w.index_query_norm,
                               w.index_key_norm, batch, c.tail_slots, layer_tails, index_query, s);
        Tensor ids    = b.ids.view({ops::kSparseGqaMaximumGroups, t, r});
        Tensor counts = b.counts.view({t, r});
        ops::qsa_index_select(index_query, batch, c.max_context, ids, counts, work, s);
        Tensor attention = b.attention.view({Text::head_dim, Text::q_heads, t, r});
        ops::sparse_gqa_attention(qn.view({Text::head_dim, Text::q_heads, t, r}),
                                  b.gate.view({Text::head_dim, Text::q_heads, t, r}),
                                  kn.view({Text::head_dim, Text::kv_heads, t, r}),
                                  b.value.view({Text::head_dim, Text::kv_heads, t, r}),
                                  c.positions, Tensor{}, c.lanes, ids, counts,
                                  Variant::attention_scale,
                                  kv->batch_layer_view(static_cast<std::uint32_t>(index)), work,
                                  attention, s);
        Variant::attention_output_projection(b.attention, w.output, span.y, c.phase, work, s);
    }

    // A prefill span advances its lane's state in place; a decode round runs the snapshot forms
    // over the layer's lane slots, each row reading and then overwriting its own slot.
    void gdn_mixer(int index, const SpanControl& c, SpanBuffers<Text>& span) {
        cudaStream_t s     = device.stream;
        const auto& w      = model.gdn_layers[static_cast<std::size_t>(index)];
        const auto n       = static_cast<std::int32_t>(span.x.ne[1]);
        const auto slots   = static_cast<std::int32_t>(max_concurrency);
        const auto d       = Text::gdn_head_dim;
        auto scope         = workspace.scope();
        GdnBuffers<Text> b = GdnBuffers<Text>::alloc(workspace, n);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.gdn, 1)));
        Tensor conv_layer      = conv.slice(2, index, 1).view({Text::conv_dim, Text::conv_state, slots});
        Tensor recurrent_layer = recurrent.slice(3, index, 1).view({d, d, Text::gdn_v_heads, slots});

        Variant::gdn_input_projection(span.x, w.projection, b.qkv, b.z, b.g, b.beta, c.phase, work,
                                      s);
        if (c.prefill_lane >= 0) {
            Tensor state = conv_layer.slice(2, c.prefill_lane, 1).view(
                {Text::conv_dim, Text::conv_state});
            ops::causal_conv1d_silu(b.qkv, w.convolution, state, state, b.convolved, s);
        } else {
            Tensor out = b.convolved.view({Text::conv_dim, c.tokens, c.rows});
            ops::causal_conv1d_silu_snapshot(b.qkv.view({Text::conv_dim, c.tokens, c.rows}),
                                             w.convolution, conv_layer, Tensor{}, c.lanes,
                                             c.lanes, out, s);
        }
        ops::extract_bf16_columns(b.convolved, 0, b.query, s);
        ops::extract_bf16_columns(b.convolved, Text::key_dim, b.key, s);
        ops::extract_bf16_columns(b.convolved, 2 * Text::key_dim, b.value, s);
        if (c.prefill_lane >= 0) {
            Tensor state = recurrent_layer.slice(3, c.prefill_lane, 1).view(
                {d, d, Text::gdn_v_heads});
            Tensor core = b.core.view({d, Text::gdn_v_heads, n});
            ops::gated_delta_net(b.query.view({d, Text::gdn_qk_heads, n}),
                                 b.key.view({d, Text::gdn_qk_heads, n}),
                                 b.value.view({d, Text::gdn_v_heads, n}), b.g, b.beta,
                                 Variant::gdn_scale, /*normalize_qk=*/true, work, state, core, s);
        } else {
            const std::int32_t t = c.tokens;
            const std::int32_t r = c.rows;
            Tensor core          = b.core.view({d, Text::gdn_v_heads, t, r});
            ops::gated_delta_net_snapshot(
                b.query.view({d, Text::gdn_qk_heads, t, r}), b.key.view({d, Text::gdn_qk_heads, t, r}),
                b.value.view({d, Text::gdn_v_heads, t, r}), b.g.view({Text::gdn_v_heads, t, r}),
                b.beta.view({Text::gdn_v_heads, t, r}), Variant::gdn_scale,
                /*normalize_qk=*/true, recurrent_layer, Tensor{}, c.lanes, c.lanes, core, s);
        }
        Tensor normed = b.normed.view({d, Text::gdn_v_heads, n});
        ops::gated_rmsnorm(b.core.view({d, Text::gdn_v_heads, n}), w.norm,
                           b.z.view({d, Text::gdn_v_heads, n}), kEps, ops::RmsGate::Sigmoid,
                           normed, s);
        Variant::gdn_output_projection(b.normed, w.output, span.y, c.phase, work, s);
    }

    // r += PLE(r, ids) before layer 1's attention read.
    void ple(const SpanControl& c, SpanBuffers<Text>& span) {
        cudaStream_t s     = device.stream;
        const auto width   = static_cast<std::int32_t>(span.x.ne[1]);
        auto scope         = workspace.scope();
        PleBuffers<Text> b = PleBuffers<Text>::alloc(workspace, width);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.ple, 1)));

        Tensor history = c.ngram;
        ops::ngram_hash(c.ids, c.segments, history, ngram_params, b.rows, s);
        ops::ple_lookup(model.ple.table, b.rows, b.embedding, s);
        ops::linear(b.embedding, model.ple.key_projection, b.key, ops::LinearPolicy::A16Only, work,
                    s);
        ops::linear(b.embedding, model.ple.value_projection, b.value, ops::LinearPolicy::A16Only,
                    work, s);
        Tensor mix_history = c.ple_history;
        ops::ple_mix(span.residual, b.key, b.value, model.ple.mix, c.segments, mix_history, work,
                     s);
    }
};

} // namespace detail
} // namespace ninfer::targets::qwen4
