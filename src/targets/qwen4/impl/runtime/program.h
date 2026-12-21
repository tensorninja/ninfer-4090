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
//
// With MTP (K drafts), every decode round is one speculative round of B rows of T = K + 1
// columns: the anchor and the lane's K drafts verify through the main model in TextPhase::Verify
// (A16), the accept Op licenses each row's longest matching prefix plus one target token on the
// device, and the draft layer then consumes the verified columns and proposes the next K drafts.
// A verify span leaves the committed state untouched: GDN runs in its ReplaySSM record form, the
// QSA index tails go to per-row scratch slots, the PLE mix publishes its window and the n-gram
// hash runs on a scratch history. The host commits the accepted prefix at resolution
// (commit_speculative): the GDN fold, the QSA tail carry, the PLE window commit and the n-gram
// advance. KV and index-key planes are position-indexed and need no rollback: a rejected
// position is rewritten when the lane reaches it again. The draft layer has its own QSA KV layer
// (the last layer of the shared paged pool), its own tail, and reads the main model's pre-mixer
// four-stream residual of the previous position (the lane's tail hidden).
//
// A request that scores its tokens runs token_logprobs over the logits that licensed each of them,
// outside every captured graph: a prefill right after sampling its token, a decode or MTP round
// once the round has completed, over the head logits the round leaves intact in the workspace
// (round_readouts). A round in which no row scores enqueues nothing more.
//
// A System One decision (decision_impl.h) is a prefill-only lane that never samples, decodes or
// runs the draft layer: its state prefills in ordinary spans, its short question branches run as
// packed passes of segmented spans that read the lane's resident state without writing it, and a
// branch longer than a pass runs chunk by chunk through ordinary spans after the lane state is
// saved to its pinned host buffer, which restores it afterwards. The pointer head scores every
// question from the final mixer's output.

#include <ninfer/targets/qwen4/model_view.h>
#include <ninfer/targets/qwen4/runtime.h>

#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_layers.h"
#include "core/pinned_transfer.h"
#include "core/state_pieces.h"
#include "core/paged_kv_tail.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/vision_lease.h"
#include "runtime/decision/plan.h"
#include "runtime/decision/prompt_cache.h"
#include "runtime/embedding/embedding.h"
#include "runtime/lora/bank.h"
#include "runtime/lora/bank_view.h"
#include "runtime/lora/slot_residency.h"
#include "targets/qwen4/impl/runtime/continuation_image.h"
#include "targets/qwen_vl/decision_state.h"
#include "targets/qwen_vl/vision_control.h"
#include "targets/qwen_vl/vision_encoder.h"
#include "targets/qwen_vl/prefix_identity.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/mtp_round.h"
#include "ninfer/ops/pointer_head.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sparse_gqa_attention.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/types.h"
#include "runtime/contract/kv_codec.h"
#include "runtime/contract/logprob_rows.h"
#include "runtime/generation/row_commit.h"
#include "runtime/generation/speculative_stats.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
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
// An MTP round adds the verify columns, the draft layer's alignment pass and one draft step per
// further draft to the same executable family: K = 3 measured 138 MiB over eight batch sizes,
// and 152 MiB lets eight 262,144-token rk4v4 lanes start on 24 GB.
inline constexpr std::size_t kMtpGraphAllowancePerBatch = std::size_t{19} << 20;
// With a LoRA pool every corrected step is captured twice, the base leaf and the LoRA leaf behind
// a node switch. Over eight batch sizes the switched steps measured 104 -> 170 MiB at K = 0,
// 114 -> 170 MiB at K = 1, 138 -> 172 MiB at K = 2 and 138 -> 206 MiB at K = 3: at most
// 8.5 MiB per batch.
inline constexpr std::size_t kLoraGraphAllowancePerBatch = std::size_t{9} << 20;
[[nodiscard]] constexpr std::size_t graph_allowance_per_batch(std::uint32_t drafts,
                                                              bool lora) noexcept {
    return (drafts == 0 ? kGraphAllowancePerBatch : kMtpGraphAllowancePerBatch) +
           (lora ? kLoraGraphAllowancePerBatch : 0);
}
// Pinned staging of one continuation transfer direction.
inline constexpr std::size_t kContinuationTransferBytes = std::size_t{16} << 20;

using runtime::KvCodec;
using runtime::kv_codec;

// Columns of one draft-layer call over a prefill span.
inline constexpr std::int32_t kMtpBlock = 256;
inline constexpr std::uint32_t kMaximumVerifyWidth = kMaximumMtpDrafts + 1U;
inline constexpr std::size_t kMaximumVerifyColumns = kMaximumConcurrency * kMaximumVerifyWidth;
// One token_logprobs call scores every column of any round.
static_assert(kMaximumVerifyColumns <= ops::kTokenLogprobsMaxColumns &&
              kMaximumConcurrency <= ops::kTokenLogprobsMaxRows);

// Positions past a lane's execution frontier F that one MTP round may write, as Qwen3.8 bounds
// them: a round offers extent E = min(K, budget - 1, capacity - F - 1) drafts, so its valid verify
// columns end at F + E and its valid draft steps below F + E + K, never at or past the context.
// The lane maps pages through min(capacity, F + 1 + 2K) and decodes to the last context position. A
// verify or draft column past its row's valid count writes no KV; the index plane's group records
// stay inside the context because a group past it would complete at capacity + 3 or later, beyond
// the K <= 3 columns a round adds.
[[nodiscard]] constexpr std::uint32_t mtp_headroom(std::uint32_t drafts) noexcept {
    return 2U * drafts;
}

// The index-selection context of a round whose positions reach at most `context` + 2: a multiple
// of four, so the visible groups of every column fit the score rows, on the same last table page.
[[nodiscard]] constexpr std::int32_t index_context(std::int32_t context) noexcept {
    return (context + 3) & ~3;
}

// The pinned host frame of one MTP round: B rows in ascending lane order of T = K + 1 columns,
// uploaded by one copy at the head of the round. The accept Op advances `lengths` and `anchors`
// in the device copy; the next round's upload replaces them. Slot indices name QSA tail slots:
// L lanes, then L verify scratch slots, then (draft layer only) L draft scratch slots.
struct SpecIngress {
    std::int32_t anchors[kMaximumConcurrency];
    std::int32_t frontiers[kMaximumConcurrency]; // F, the anchor's position
    std::int32_t lengths[kMaximumConcurrency];   // F, advanced to F + L by the accept Op
    std::int32_t extents[kMaximumConcurrency];   // drafts offered in this round
    std::int32_t valid[kMaximumConcurrency];     // extents + 1
    std::int32_t lanes[kMaximumConcurrency];
    std::int32_t budgets[kMaximumConcurrency]; // generated tokens remaining
    std::int32_t rope_deltas[kMaximumConcurrency];
    std::int32_t conv_slots[kMaximumConcurrency];             // b * T, the row's verify window
    std::int32_t drafts[kMaximumMtpDrafts * kMaximumConcurrency]; // [K,B]
    std::int32_t ids[kMaximumVerifyColumns];                     // [T,B] anchor, drafts, anchor
    std::int32_t positions[kMaximumVerifyColumns];               // [T,B]
    std::int32_t rope[3 * kMaximumVerifyColumns];                // planes at stride T * B
    std::int32_t conv_gather[kMaximumVerifyColumns];             // the lane of each column
    std::int32_t tail_slots[2 * kMaximumConcurrency];  // main verify (lane, L + b)
    std::int32_t mtp_slots[2 * kMaximumConcurrency];   // draft-layer verify (lane, L + b)
    std::int32_t draft_carry[2 * kMaximumConcurrency]; // (lane, 2L + b)
    std::int32_t draft_slots[2 * kMaximumConcurrency]; // (2L + b, 2L + b)
    std::int32_t segments[2 * kMaximumConcurrency];    // PLE (first column, length) per lane
    std::int32_t adapters[kMaximumConcurrency];        // bank slot of each row, -1: base weights
    ops::SamplingConfig sampling[kMaximumConcurrency];
};

// What one MTP round (or a prefill's draft chain) returns, by one copy at its end.
struct SpecEgress {
    std::int32_t licensed[kMaximumVerifyColumns]; // [T,B]
    std::int32_t counts[kMaximumConcurrency];
    std::int32_t accepted[kMaximumConcurrency];
    std::int32_t drafts[kMaximumMtpDrafts * kMaximumConcurrency]; // [B,K], step-major
};

// The device controls of a resolution's commit, indexed by round row unless noted.
struct CommitIngress {
    std::int32_t starts[kMaximumConcurrency];      // F
    std::int32_t ends[kMaximumConcurrency];        // F + committed
    std::int32_t slots[2 * kMaximumConcurrency];   // (lane, lane)
    std::int32_t commits[2 * kMaximumConcurrency]; // per lane: (first column, committed)
    std::int32_t ngram[2 * kMaximumConcurrency];   // per lane: the last two executed ids
};

// The device controls of one draft-layer call outside a round (a prefill block, the bridge, or
// one draft step): positions [n], rope planes at stride n, then start, lane and tail slots.
struct MtpCallIo {
    std::int32_t positions[kMtpBlock];
    std::int32_t rope[3 * kMtpBlock];
    std::int32_t start;
    std::int32_t lane;
    std::int32_t slots[2];
};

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
    // The adapter bank's slots and sizing rank; zero slots without a pool, and then no LoRA
    // leaf, workspace or graph node exists.
    runtime::lora::StartupSlots lora;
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
    std::int32_t adapters[kMaximumConcurrency];       // bank slot of each row, -1: base weights
    ops::SamplingConfig sampling[kMaximumConcurrency];
};

// The startup-fixed device I/O of a span: I32 tokens [C], positions [C], rotary positions
// [3,C] (plane-major at the span width), then the lane controls.
struct IoLayout {
    std::int32_t chunk = 0;

    [[nodiscard]] std::int32_t tokens() const noexcept { return 0; }
    [[nodiscard]] std::int32_t positions() const noexcept { return chunk; }
    [[nodiscard]] std::int32_t rope() const noexcept { return 2 * chunk; }
    // start, table row, tail slots (in, out), segment (first, length), logical position, and the
    // lane's adapter bank slot (-1: base weights)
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
    // ops::LogprobRecord per column of the widest round, lanes x T, in that round's column order
    // (a prefill scores into column 0).
    TensorRegion logprob_records;

    // MTP only. QSA tails above hold 2L slots per layer (lanes, then verify scratch).
    TensorRegion mtp_tails;       // BF16 [kQsaTailWords, 3L]: lanes, verify and draft scratch
    TensorRegion tail_hidden;     // BF16 [residual, L]: pre-mixer residual of the last position
    TensorRegion ngram_scratch;   // I32 [2, L]: the n-gram history a verify span advances
    TensorRegion spec_scratch;    // I32 round intermediates (spec_scratch_ints)
    LayoutRegion spec_ingress;    // SpecIngress
    LayoutRegion spec_egress;     // SpecEgress
    LayoutRegion commit_ingress;  // CommitIngress
    LayoutRegion mtp_io;          // MtpCallIo [mtp_io_calls]

    // With a decision head: the option keys of each lane's long decision branch in flight, FP32
    // [pointer_dim, kMaximumDecisionOptions, lanes], projected chunk by chunk.
    std::optional<TensorRegion> decision_keys;
    std::size_t bytes = 0;
};

// MTP only: what a round records for its resolution. They live from the verify of one round to
// its resolve_pending_batch, which the executor calls next with no Program call in between, so
// they occupy the workspace tail: rounds and resolution keep their arena use below it, and a
// prefill span may overwrite it.
template <class Variant>
struct RoundRecordLayout {
    std::optional<GdnReplayRecordLayout> replay; // GDN records of the round's T columns
    TensorRegion index_records; // BF16 [index_rows, T*L, qsa_layers + 1]: indexer inputs
    TensorRegion ple_window;    // BF16 [residual, T*L]: normalized PLE mix columns
    std::size_t bytes = 0;
};

template <class Variant>
[[nodiscard]] RoundRecordLayout<Variant> plan_round_records(const PlanInputs& inputs) {
    using Text = typename Variant::TextConfig;
    RoundRecordLayout<Variant> out;
    if (inputs.features.mtp_drafts == 0) { return out; }
    const auto lanes   = static_cast<std::int32_t>(inputs.max_concurrency);
    const auto width   = static_cast<std::int32_t>(inputs.features.mtp_drafts) + 1;
    const auto columns = width * lanes;
    LayoutBuilder builder;
    out.replay = plan_gdn_replay_records(
        builder, GdnReplayRecordSpec{.layers          = Text::gdn_layers,
                                     .record_capacity = lanes,
                                     .width           = width,
                                     .conv_channels   = Text::conv_dim,
                                     .qk_heads        = Text::gdn_qk_heads,
                                     .value_heads     = Text::gdn_v_heads,
                                     .key_dim         = Text::gdn_head_dim,
                                     .value_dim       = Text::gdn_head_dim});
    out.index_records = builder.add_tensor(
        DType::BF16, {Text::index_rows, columns, Text::qsa_layers + 1}, 256, "qwen4.index_records");
    out.ple_window =
        builder.add_tensor(DType::BF16, {Text::residual, columns}, 256, "qwen4.ple_window");
    out.bytes = builder.finish(256, "qwen4.round_records");
    return out;
}

// Draft-layer calls one prefill span or bridge may stage before the host synchronizes.
[[nodiscard]] inline std::int32_t mtp_io_calls(const PlanInputs& inputs) noexcept {
    return static_cast<std::int32_t>((inputs.prefill_chunk + kMtpBlock - 1) / kMtpBlock +
                                     kMaximumMtpDrafts + 1U);
}

// I32 round intermediates, at these offsets: target tokens and alignment ids [T,B]; next extents
// [B]; draft positions, rope coordinates and validity [B, max(K-1,1)]; one draft step's rope
// planes [B,3].
struct SpecScratch {
    static constexpr auto kColumns = static_cast<std::int32_t>(kMaximumVerifyColumns);
    static constexpr auto kRows    = static_cast<std::int32_t>(kMaximumConcurrency);
    static constexpr auto kSteps   = static_cast<std::int32_t>(kMaximumMtpDrafts);
    static constexpr std::int32_t targets    = 0;
    static constexpr std::int32_t alignment  = kColumns;
    static constexpr std::int32_t extents    = 2 * kColumns;
    static constexpr std::int32_t positions  = extents + kRows;
    static constexpr std::int32_t rope       = positions + kRows * kSteps;
    static constexpr std::int32_t valid      = rope + kRows * kSteps;
    static constexpr std::int32_t step_rope  = valid + kRows * kSteps;
    static constexpr std::int32_t ints       = step_rope + 3 * kRows;
};
[[nodiscard]] constexpr std::int32_t spec_scratch_ints() noexcept { return SpecScratch::ints; }

template <class Variant>
[[nodiscard]] PersistentLayout<Variant> plan_persistent(const PlanInputs& inputs,
                                                        std::uint32_t page_groups) {
    using Text = typename Variant::TextConfig;
    const auto lanes  = static_cast<std::int32_t>(inputs.max_concurrency);
    const auto drafts = inputs.features.mtp_drafts;
    const bool mtp    = drafts != 0;
    LayoutBuilder builder;
    PersistentLayout<Variant> out;
    // The draft layer's QSA KV is the pool's last layer: it shares the block tables and pages.
    out.kv = plan_layered_paged_kv_cache(
        builder, LayeredPagedKVCacheSpec{
                     .layers   = static_cast<std::uint32_t>(Text::qsa_layers) + (mtp ? 1U : 0U),
                     .capacity = inputs.capacity,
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
    out.tails = builder.add_tensor(DType::BF16,
                                   {ops::kQsaTailWords, (mtp ? 2 : 1) * lanes, Text::qsa_layers},
                                   256, "qwen4.qsa_tails");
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
    static_assert(sizeof(ops::LogprobRecord) % sizeof(std::int32_t) == 0);
    out.logprob_records = builder.add_tensor(
        DType::I32,
        {static_cast<std::int32_t>(sizeof(ops::LogprobRecord) / sizeof(std::int32_t)),
         lanes * (static_cast<std::int32_t>(drafts) + 1)},
        256, "qwen4.logprob_records");
    if (mtp) {
        out.mtp_tails = builder.add_tensor(DType::BF16, {ops::kQsaTailWords, 3 * lanes}, 256,
                                           "qwen4.mtp_tails");
        out.tail_hidden =
            builder.add_tensor(DType::BF16, {Text::residual, lanes}, 256, "qwen4.tail_hidden");
        out.ngram_scratch =
            builder.add_tensor(DType::I32, {2, lanes}, 256, "qwen4.ngram_scratch");
        out.spec_scratch =
            builder.add_tensor(DType::I32, {spec_scratch_ints()}, 256, "qwen4.spec_scratch");
        out.spec_ingress   = builder.add(sizeof(SpecIngress), 256, "qwen4.spec_ingress");
        out.spec_egress    = builder.add(sizeof(SpecEgress), 256, "qwen4.spec_egress");
        out.commit_ingress = builder.add(sizeof(CommitIngress), 256, "qwen4.commit_ingress");
        out.mtp_io         = builder.add(sizeof(MtpCallIo) * static_cast<std::size_t>(
                                                         mtp_io_calls(inputs)),
                                         256, "qwen4.mtp_io");
    }
    if (inputs.lora.has_decision_head) {
        out.decision_keys = builder.add_tensor(
            DType::FP32,
            {Variant::DecisionConfig::pointer_dim, static_cast<std::int32_t>(kMaximumDecisionOptions),
             lanes},
            256, "qwen4.decision_keys");
    }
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

// The pointer-head readout of one decision span of up to `chunk` columns, after its layers. The
// span's residual columns are gathered and read through the final mixer in blocks of
// kReadoutBlock, each block projected into its columns of `queries` or `keys`. A unit reads out at
// most `chunk` queries and max(chunk, kMaximumDecisionOptions) option keys (a long branch's final
// chunk scores every option key it accumulated).
template <class Text, int Pointer>
struct DecisionHeadBuffers {
    Tensor columns, residual, hidden, queries, keys, questions, probabilities;

    template <class Arena>
    static DecisionHeadBuffers alloc(Arena& arena, std::int32_t chunk) {
        const std::int32_t keys =
            std::max(chunk, static_cast<std::int32_t>(kMaximumDecisionOptions));
        DecisionHeadBuffers out;
        out.columns       = arena.alloc(DType::I32, {keys});
        out.residual      = arena.alloc(DType::BF16, {Text::residual, kReadoutBlock}, 256);
        out.hidden        = arena.alloc(DType::BF16, {Text::hidden, kReadoutBlock}, 256);
        out.queries       = arena.alloc(DType::FP32, {Pointer, chunk}, 256);
        out.keys          = arena.alloc(DType::FP32, {Pointer, keys}, 256);
        out.questions     = arena.alloc(DType::I32, {3, chunk});
        out.probabilities = arena.alloc(DType::FP32, {keys});
        return out;
    }
};

// The decision route runs decisions and embeddings: its segmented Op forms and pass scratch exist
// when the pool holds a decision head or an embedding head.
[[nodiscard]] inline bool serves_branch_route(const PlanInputs& inputs) noexcept {
    return inputs.lora.has_decision_head || inputs.lora.embedding_head_dim != 0;
}

// Branch readouts of one embedding unit: a pass reads at most this many items (one per branch,
// runtime::embedding::kMaxReadoutsPerPass), a long branch's final chunk one.
[[nodiscard]] inline std::int32_t embedding_readouts(std::uint32_t pass_columns) noexcept {
    return static_cast<std::int32_t>(
        std::min(pass_columns, runtime::embedding::kMaxReadoutsPerPass));
}

// The embedding-head readout of one decision-route span: up to `readouts` pooling columns
// gathered and read through the final mixer in blocks of kReadoutBlock, each block projected
// through the leading rows of the adapter's head into its columns of `vectors` (FP32 [dim,
// readouts], dim the pool's largest D).
template <class Text>
struct EmbeddingHeadBuffers {
    Tensor columns, residual, hidden, vectors;

    template <class Arena>
    static EmbeddingHeadBuffers alloc(Arena& arena, std::int32_t readouts, std::int32_t dim) {
        EmbeddingHeadBuffers out;
        out.columns  = arena.alloc(DType::I32, {readouts});
        out.residual = arena.alloc(DType::BF16, {Text::residual, kReadoutBlock}, 256);
        out.hidden   = arena.alloc(DType::BF16, {Text::hidden, kReadoutBlock}, 256);
        out.vectors  = arena.alloc(DType::FP32, {dim, readouts}, 256);
        return out;
    }
};

// Op transient capacities over every prefill width in [1, chunk] (one lane), every decode batch
// of B in [1, max_concurrency] rows of T columns (T = K + 1 with MTP, else 1), and with MTP every
// draft-layer call of up to max(kMtpBlock, B * T) columns, fixed at startup.
struct StageWorkspace {
    std::size_t hc   = 0;
    std::size_t qsa  = 0;
    std::size_t gdn  = 0;
    std::size_t ple  = 0;
    std::size_t moe  = 0;
    std::size_t head = 0;
    std::size_t mtp  = 0; // the draft-layer stem's projections
};

// The widest draft-layer call: a prefill block or a round's verified columns.
[[nodiscard]] inline std::int32_t mtp_call_columns(const PlanInputs& inputs) noexcept {
    if (inputs.features.mtp_drafts == 0) { return 0; }
    const auto verify = static_cast<std::int32_t>(inputs.max_concurrency) *
                        static_cast<std::int32_t>(inputs.features.mtp_drafts + 1U);
    return std::max(std::min(kMtpBlock, static_cast<std::int32_t>(inputs.prefill_chunk)), verify);
}

template <class Variant>
[[nodiscard]] StageWorkspace stage_workspace(const PlanInputs& inputs) {
    using Text          = typename Variant::TextConfig;
    const auto chunk    = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto batch    = static_cast<std::int32_t>(inputs.max_concurrency);
    const auto width    = static_cast<std::int32_t>(inputs.features.mtp_drafts) + 1;
    const auto decode   = batch * width; // the widest decode round
    const auto columns  = std::max(chunk, decode); // the widest span of either kind
    const auto widest   = std::max(columns, kReadoutBlock);
    const auto context  = index_context(static_cast<std::int32_t>(inputs.capacity));
    const auto prefill  = TextPhase::Prefill;
    const auto verify   = TextPhase::Verify;
    const auto policy   = ops::LinearPolicy::A16Only;
    const auto mtp_cols = mtp_call_columns(inputs);
    StageWorkspace out;
    out.hc  = ops::gated_residual_workspace_capacity_bytes(1, widest);
    out.qsa = std::max({Variant::qsa_projection_workspace_capacity_bytes(prefill, 1, columns),
                        Variant::qsa_projection_workspace_capacity_bytes(verify, 1, decode),
                        ops::qsa_index_select_workspace_capacity_bytes(1, context, 1, chunk),
                        ops::sparse_gqa_attention_workspace_capacity_bytes(1, 1, chunk),
                        Variant::attention_output_projection_workspace_capacity_bytes(prefill, 1,
                                                                                      columns),
                        Variant::attention_output_projection_workspace_capacity_bytes(verify, 1,
                                                                                      decode)});
    for (std::int32_t rows = 1; rows <= batch; ++rows) {
        out.qsa = std::max(
            {out.qsa, ops::qsa_index_select_workspace_capacity_bytes(rows, context, 1, width),
             ops::sparse_gqa_attention_workspace_capacity_bytes(rows, 1, width)});
    }
    out.gdn = std::max({Variant::gdn_input_projection_workspace_capacity_bytes(prefill, 1, columns),
                        Variant::gdn_input_projection_workspace_capacity_bytes(verify, 1, decode),
                        ops::gated_delta_net_workspace_capacity_bytes(
                            Text::gdn_qk_heads, Text::gdn_v_heads, true, 1, chunk),
                        Variant::gdn_output_projection_workspace_capacity_bytes(prefill, 1,
                                                                                columns),
                        Variant::gdn_output_projection_workspace_capacity_bytes(verify, 1,
                                                                                decode)});
    out.ple = std::max({ops::ple_mix_workspace_bytes(ops::PleMixForm::UpdateHistory, 1, columns),
                        ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::residual,
                                                             Text::hidden, policy, 1, columns),
                        ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::hidden,
                                                             Text::hidden, policy, 1, columns)});
    out.moe  = std::max(Variant::post_mixer_workspace_capacity_bytes(prefill, 1, columns),
                        Variant::post_mixer_workspace_capacity_bytes(verify, 1, decode));
    if (inputs.lora.slots != 0) {
        // The Text layers' corrected leaves at the bank's rank; the draft layer is uncorrected.
        const auto rank = static_cast<std::int32_t>(inputs.lora.sizing_rank);
        out.qsa         = std::max(
            {out.qsa, Variant::qsa_projection_lora_workspace_capacity_bytes(prefill, rank, 1, columns),
             Variant::qsa_projection_lora_workspace_capacity_bytes(verify, rank, 1, decode),
             Variant::attention_output_projection_lora_workspace_capacity_bytes(prefill, rank, 1,
                                                                                columns),
             Variant::attention_output_projection_lora_workspace_capacity_bytes(verify, rank, 1,
                                                                                decode)});
        out.gdn = std::max(
            {out.gdn,
             Variant::gdn_input_projection_lora_workspace_capacity_bytes(prefill, rank, 1, columns),
             Variant::gdn_input_projection_lora_workspace_capacity_bytes(verify, rank, 1, decode),
             Variant::gdn_output_projection_lora_workspace_capacity_bytes(prefill, rank, 1,
                                                                          columns),
             Variant::gdn_output_projection_lora_workspace_capacity_bytes(verify, rank, 1,
                                                                          decode)});
        out.moe = std::max(
            {out.moe, Variant::post_mixer_lora_workspace_capacity_bytes(prefill, rank, 1, columns),
             Variant::post_mixer_lora_workspace_capacity_bytes(verify, rank, 1, decode)});
    }
    if (serves_branch_route(inputs)) {
        // A packed decision or embedding pass of up to `chunk` columns runs the segmented forms,
        // each reading the lane's resident state; its branches reach at most the context capacity.
        const auto capacity = static_cast<std::int32_t>(inputs.capacity);
        out.qsa = std::max(
            {out.qsa, ops::qsa_index_select_segmented_workspace_capacity_bytes(capacity, 1, chunk),
             ops::sparse_gqa_attention_segmented_workspace_capacity_bytes(inputs.codec.dtype, 1,
                                                                          chunk)});
        out.gdn = std::max(out.gdn, ops::gated_delta_net_segmented_workspace_capacity_bytes(
                                        Text::gdn_qk_heads, Text::gdn_v_heads, true, chunk));
        out.ple = std::max(out.ple, ops::ple_mix_workspace_bytes(ops::PleMixForm::RecordWindow, 1,
                                                                 chunk));
    }
    // A head's scratch also serves token_logprobs over the logits it produced: a prefill's sampled
    // token, or every column of a decode round once the round is done.
    out.head = std::max({ops::linear_workspace_capacity_bytes(QType::Q6G64_F16S, Text::vocab_rows,
                                                              Text::hidden, policy, 1,
                                                              std::max(kReadoutBlock, decode)),
                         ops::sampling_workspace_capacity_bytes(Text::token_domain, 1, batch),
                         ops::token_logprobs_workspace_capacity_bytes(Text::token_domain, 1,
                                                                      decode)});
    if (width > 1) {
        const auto drafts = static_cast<std::int32_t>(inputs.features.mtp_drafts);
        out.ple  = std::max(out.ple, ops::ple_mix_workspace_bytes(ops::PleMixForm::RecordWindow, 1,
                                                                  decode));
        out.head = std::max(out.head, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                                          Text::token_domain, drafts, drafts, 1, batch));
        out.mtp  = ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::hidden,
                                                        Text::hidden, policy, 1,
                                                        Text::hc_streams * mtp_cols);
        out.hc   = std::max(out.hc, ops::gated_residual_workspace_capacity_bytes(1, mtp_cols));
        out.qsa  = std::max({out.qsa,
                             Variant::qsa_projection_workspace_capacity_bytes(prefill, 1, mtp_cols),
                             Variant::attention_output_projection_workspace_capacity_bytes(
                                 prefill, 1, mtp_cols)});
        out.moe  = std::max(out.moe,
                            Variant::post_mixer_workspace_capacity_bytes(prefill, 1, mtp_cols));
    }
    return out;
}

// Peak arena use of a span of `chunk` columns: its buffers, one scoped stage at a time, the
// readout, then with MTP a draft-layer call. A verify span also holds the GDN scratch windows.
template <class Variant>
[[nodiscard]] std::size_t span_workspace_peak(const PlanInputs& inputs,
                                              const StageWorkspace& stages, std::int32_t chunk,
                                              bool verify) {
    using Text = typename Variant::TextConfig;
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
        if (verify) { (void)builder.alloc(DType::BF16, {Text::conv_dim, Text::conv_state, chunk}); }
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
    if (verify) {
        // A verify round's head logits stay intact through the draft layer until the round ends,
        // when token_logprobs may read them.
        (void)HeadBuffers<Text>::alloc(builder, chunk);
        auto scope = builder.scope();
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.head, 1));
    } else {
        auto scope = builder.scope();
        (void)HeadBuffers<Text>::alloc(builder, kReadoutBlock);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.head, 1));
    }
    if (inputs.features.mtp_drafts != 0) {
        // A draft-layer call while the span's buffers live (mtp_round, mtp_prefill, mtp_bridge):
        // the selected draft residual, the call's hidden input and output residual, then
        // mtp_layer's own buffers with one scoped stage at a time, or the proposal head.
        const auto columns = mtp_call_columns(inputs);
        const auto rows    = static_cast<std::int32_t>(inputs.max_concurrency);
        auto scope         = builder.scope();
        (void)builder.alloc(DType::BF16, {Text::residual, rows});
        (void)builder.alloc(DType::BF16, {Text::residual, columns});
        (void)builder.alloc(DType::BF16, {Text::residual, columns});
        {
            auto layer = builder.scope();
            {
                auto stem = builder.scope();
                (void)builder.alloc(DType::BF16, {Text::hidden, columns});
                (void)builder.alloc(DType::BF16, {Text::hidden, columns});
                (void)builder.alloc(DType::BF16, {Text::residual, columns});
                (void)builder.alloc_bytes(std::max<std::size_t>(stages.mtp, 1));
            }
            (void)builder.alloc(DType::BF16, {Text::hidden, columns});
            (void)builder.alloc(DType::BF16, {Text::hidden, columns});
            (void)builder.alloc(DType::FP32, {Text::hc_streams, columns});
            (void)builder.alloc(DType::FP32, {Text::hc_streams, columns});
            {
                auto stage = builder.scope();
                (void)QsaBuffers<Text>::alloc(builder, columns);
                (void)builder.alloc_bytes(std::max<std::size_t>(stages.qsa, 1));
            }
            {
                auto stage = builder.scope();
                (void)builder.alloc_bytes(std::max<std::size_t>(stages.moe, 1));
            }
        }
        {
            auto head = builder.scope();
            (void)HeadBuffers<Text>::alloc(builder, rows);
            (void)builder.alloc_bytes(std::max<std::size_t>(stages.head, 1));
        }
    }
    return builder.peak_bytes(256);
}

// Peak arena use of a decision span of `chunk` columns (a state chunk, a packed branch pass or a
// long-branch chunk): question-image destinations, its buffers, one scoped stage at a time with a
// pass's segmented extras (the QSA local keys, the PLE normalized window), then the pointer-head
// or embedding-head readout. It never runs the draft layer or the output head.
template <class Variant>
[[nodiscard]] std::size_t decision_workspace_peak(const PlanInputs& inputs,
                                                  const StageWorkspace& stages,
                                                  std::int32_t chunk) {
    using Text = typename Variant::TextConfig;
    WorkspaceLayoutBuilder builder;
    (void)builder.alloc(DType::I32, {2, chunk}); // Vision destinations, or a pass's segments
    (void)SpanBuffers<Text>::alloc(builder, chunk);
    (void)builder.alloc_bytes(std::max<std::size_t>(stages.hc, 1));
    {
        auto scope = builder.scope();
        (void)QsaBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc(DType::BF16, {Text::index_dim, chunk}, 256);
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
        (void)builder.alloc(DType::BF16, {Text::residual, chunk});
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.ple, 1));
    }
    {
        auto scope = builder.scope();
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.moe, 1));
    }
    if (inputs.lora.has_decision_head) {
        auto scope = builder.scope();
        (void)DecisionHeadBuffers<Text, Variant::DecisionConfig::pointer_dim>::alloc(builder,
                                                                                     chunk);
    }
    if (inputs.lora.embedding_head_dim != 0) {
        auto scope = builder.scope();
        (void)EmbeddingHeadBuffers<Text>::alloc(
            builder, embedding_readouts(std::min(inputs.prefill_chunk, inputs.capacity)),
            static_cast<std::int32_t>(inputs.lora.embedding_head_dim));
    }
    return builder.peak_bytes(256);
}

// Vision. Every item's merged tokens are bounded by vision_max_tokens and the context; the
// frontend's video sampling bounds one item's attention segments at 384 frames' worth.
inline constexpr std::uint32_t kVisionSegmentLimit = 768 / 2;
// Prompt pages a dynamic lease leaves outside the KV pool's leased tail (kVisionLeasePromptPages
// of Qwen3.8).
inline constexpr std::uint32_t kVisionLeasePromptPages = 2;

template <class Variant>
using VisionEncoderOf = qwen_vl::VisionEncoder<Variant::TextConfig::hidden>;
template <class Variant>
using VisionSessionOf = qwen_vl::VisionPrefillSession<Variant::TextConfig::hidden>;

[[nodiscard]] inline std::uint32_t vision_merged_limit(const PlanInputs& inputs) noexcept {
    return std::min(inputs.capacity, inputs.features.vision_max_tokens);
}

// The encoder workspace of the largest item.
template <class Variant>
[[nodiscard]] std::size_t vision_encode_bytes(const PlanInputs& inputs) {
    if (!inputs.features.vision) { return 0; }
    const std::uint32_t merged = vision_merged_limit(inputs);
    return VisionEncoderOf<Variant>::workspace_capacity_bytes(
        merged, std::min(merged, kVisionSegmentLimit));
}

// The encoder output of the largest item: the request transient (`on`) or the lease's output.
template <class Variant>
[[nodiscard]] std::size_t vision_output_bytes(const PlanInputs& inputs) {
    if (!inputs.features.vision) { return 0; }
    return VisionEncoderOf<Variant>::output_transient_bytes(vision_merged_limit(inputs));
}

// A dynamic lease of `pinned_bytes` encoder weights; empty without one.
template <class Variant>
[[nodiscard]] runtime::VisionLeaseLayout vision_lease_layout(const PlanInputs& inputs,
                                                             std::size_t pinned_bytes) {
    return runtime::VisionLeaseLayout(pinned_bytes, vision_encode_bytes<Variant>(inputs),
                                      vision_output_bytes<Variant>(inputs));
}

// The larger of a prefill span's peak and, with MTP, a verify round's peak below the round records
// at the workspace tail (plan_round_records), and of a resident encoder's workspace.
template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    const StageWorkspace stages = stage_workspace<Variant>(inputs);
    const auto prefill          = static_cast<std::int32_t>(inputs.prefill_chunk);
    std::size_t bytes           = span_workspace_peak<Variant>(inputs, stages, prefill, false);
    if (inputs.features.mtp_drafts != 0) {
        const auto verify = static_cast<std::int32_t>(inputs.max_concurrency) *
                            static_cast<std::int32_t>(inputs.features.mtp_drafts + 1U);
        bytes = std::max(bytes, span_workspace_peak<Variant>(inputs, stages, verify, true) +
                                    plan_round_records<Variant>(inputs).bytes);
    }
    if (inputs.features.vision) {
        // A Vision span stages its scatter columns ahead of the span buffers, and each draft-layer
        // call of the span its own (visual_scatter).
        bytes += 2U * (sizeof(std::int32_t) * inputs.prefill_chunk + 512U);
    }
    if (serves_branch_route(inputs)) {
        bytes = std::max(bytes, decision_workspace_peak<Variant>(inputs, stages, prefill));
    }
    if (!inputs.features.dynamic_vision) {
        bytes = std::max(bytes, vision_encode_bytes<Variant>(inputs));
    }
    // The round records sit at capacity - records.bytes, so the capacity keeps their alignment.
    constexpr std::size_t kAlign = 256;
    return (bytes + kAlign - 1U) / kAlign * kAlign;
}

template <class Variant>
struct SequencePlanImpl {
    PlanInputs inputs;
    std::uint32_t page_groups            = 0;
    std::uint32_t kv_capacity            = 0;
    std::size_t persistent_bytes         = 0;
    std::size_t workspace_bytes          = 0;
    std::size_t graph_allowance_bytes    = 0;
    std::size_t request_transient_bytes  = 0; // the resident encoder's output (`on`)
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
    std::shared_ptr<RouteTrace> routes;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    bool reusable                     = false;
    std::int32_t adapter              = -1; // pool index, -1: the base weights
    // The prompt's publish boundaries strictly inside it, ascending.
    std::vector<std::uint32_t> publish_depths;
    // The prompt's Vision items and the encoder output of its largest one.
    std::shared_ptr<const qwen_vl::VisionControl> vision_control;
    std::size_t vision_output_bytes = 0;
    // Present for a System One decision. Its distinct question images (DecisionBranchMedia::store)
    // are encoded once into a store of `branch_vision_bytes` in the request transient (or the
    // lease's output).
    std::shared_ptr<const runtime::decision::DecisionPlan> decision;
    std::shared_ptr<const qwen_vl::VisionControl> branch_vision_control;
    std::size_t branch_vision_bytes = 0;
};

template <class Variant>
struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::optional<runtime::LogprobScoring> logprobs;
    std::shared_ptr<RouteTrace> routes;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
    bool reusable                     = false;
    std::int32_t adapter              = -1;
    PrefixReusePath reuse             = PrefixReusePath::FullReset;
    std::uint32_t reuse_base          = 0;
    // Prompt depths past reuse_base whose state the prefill exports as stable-prefix images.
    std::vector<std::uint32_t> capture_frontiers;
    // The items the prefill past reuse_base consumes; empty when every item is reused.
    std::optional<qwen_vl::VisionPrefillPlan> vision;
    std::shared_ptr<const runtime::decision::DecisionPlan> decision;
    std::shared_ptr<const qwen_vl::VisionControl> branch_vision_control;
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
        inputs.use_cuda_graph
            ? graph_allowance_per_batch(inputs.features.mtp_drafts, inputs.lora.slots != 0) *
                  inputs.max_concurrency
            : 0;
    if (inputs.features.vision && !inputs.features.dynamic_vision) {
        plan->request_transient_bytes = vision_output_bytes<Variant>(inputs);
    }
    plan->device_reservation_bytes = plan->persistent_bytes + plan->workspace_bytes +
                                     plan->graph_allowance_bytes + plan->request_transient_bytes;
    if (inputs.features.dynamic_vision) {
        plan->device_reservation_bytes += PagedKVTailBacking::padding(
            plan->persistent_bytes, PagedKVTailBacking::allocation_granularity());
    }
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
    // Set when the request scores its tokens: every round that licenses one of its tokens then
    // runs token_logprobs over the logits that licensed it.
    std::optional<runtime::LogprobScoring> logprobs;
    std::shared_ptr<RouteTrace> routes;
    GenerationTimings timings;
    std::uint32_t kv_page_ceiling = 0;
    std::optional<PreparedPrompt> prompt;
    std::uint32_t cursor        = 0;
    std::uint32_t prompt_tokens = 0;
    // The pool adapter whose weights the lane runs and whose state it holds, -1 for the base
    // weights. A running lane pins its slot; retained state continues only under this adapter.
    std::int32_t adapter = -1;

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

    // The retained state is a System One decision state [0, execution_frontier): no sampled
    // token, draft-layer state or turn checkpoint. Only a later decision of the same adapter and
    // prompt-cache partition (`prompt_cache_key`) continues it.
    bool decision_state = false;
    std::string decision_partition;

    // MTP. The draft layer has run every position below mtp_frontier, the next one it runs: the
    // execution frontier after a decode round or the bridge, one less inside a prompt (its pair
    // with the next token waits for that token). `drafts` are the next round's proposals.
    std::uint32_t mtp_frontier = 0;
    std::array<TokenId, kMaximumMtpDrafts> drafts{};
    std::uint32_t pending_offered  = 0; // drafts the pending round offered
    std::uint32_t pending_produced = 0; // tokens it licensed
    std::array<TokenId, kMaximumVerifyWidth> pending_tokens{};
    SpeculativeStats speculative;
};

// The per-lane synchronization of continuation transfers.
struct LaneEvents {
    CudaEvent checkpoint;   // the last turn-checkpoint capture has landed in host memory
    CudaEvent export_fence; // the lane's state is final for a background export
};

// Which half of the expert route counters a span adds to.
enum class RoutePhase : std::uint8_t { Prefill = 0, Decode = 1 };

// How a span's Text layers treat the adapter bank. Off runs the base leaves; On runs the corrected
// leaves, whose rows with a negative selector stay bit-identical to the base; Switched (capture of
// a decode graph with a pool) records the base leaves as the off side and the corrected leaves as
// the on side of the graph's switch, which the host flips by whether any row selects an adapter.
enum class LoraMode : std::uint8_t { Off, On, Switched };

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
    // With `every_position` and MTP, the draft head's logits BF16 [vocab_rows, R] of a prefill
    // span's draft-layer pairs [first_pair, first_pair + R): pair p reads the residual at p and
    // token p + 1, and predicts token p + 2.
    virtual void draft_readout(std::uint32_t /*first_pair*/, const Tensor& /*logits*/) {}
    // With `every_position`, the final-mixer hidden (BF16 [hidden, R]) of R consecutive columns of
    // a decision span: column c is position positions[c] of the sequence state + branch
    // windows[c] (-1 for a state column).
    virtual void decision_hidden(std::span<const std::int32_t> /*windows*/,
                                 std::span<const std::int32_t> /*positions*/,
                                 const Tensor& /*hidden*/) {}
};

class RoundFault final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The sizes of a Program's pinned host staging that its plan fixes (ProgramImpl::host_sizes).
struct ProgramHostSizes {
    std::size_t io         = 0;
    std::size_t logprob    = 0;
    std::size_t spec_in    = 0;
    std::size_t spec_out   = 0;
    std::size_t commit     = 0;
    std::size_t mtp_io     = 0;
    std::size_t decision   = 0;
    std::size_t embedding  = 0;
    std::size_t checkpoint = 0; // one lane's state
    std::uint32_t lanes    = 0;

    bool operator==(const ProgramHostSizes&) const = default;
};

// The pinned host staging a Program borrows (runtime.h ProgramHost). A Program reinitializes the
// frames it reads before their first use, and a lane's checkpoint is valid only once that lane
// saved it, so nothing a previous Program left behind is ever read.
template <class Variant>
struct ProgramHostImpl {
    using Text = typename Variant::TextConfig;

    explicit ProgramHostImpl(const ProgramHostSizes& sizes_in)
        : sizes(sizes_in), io(sizes.io), egress(sizeof(std::int32_t) * kMaximumConcurrency),
          ingress(sizeof(DecodeIngress)), sampled(sizeof(std::int32_t) * kMaximumConcurrency),
          logprob(sizes.logprob), spec_in(sizes.spec_in), spec_out(sizes.spec_out),
          commit(sizes.commit), mtp_io(sizes.mtp_io), decision(sizes.decision),
          embedding(sizes.embedding),
          routes(sizeof(std::uint32_t) * 2U * static_cast<std::size_t>(Text::layers) *
                 static_cast<std::size_t>(Text::experts)) {
        checkpoint.reserve(sizes.lanes);
        for (std::uint32_t lane = 0; lane < sizes.lanes; ++lane) {
            checkpoint.emplace_back(sizes.checkpoint);
        }
    }

    const ProgramHostSizes sizes;
    PinnedHostBuffer io;
    PinnedHostBuffer egress;
    PinnedHostBuffer ingress;
    PinnedHostBuffer sampled;
    PinnedHostBuffer logprob;
    PinnedHostBuffer spec_in;
    PinnedHostBuffer spec_out;
    PinnedHostBuffer commit;
    PinnedHostBuffer mtp_io;
    PinnedHostBuffer decision;
    PinnedHostBuffer embedding;
    PinnedHostBuffer routes;
    std::vector<PinnedHostBuffer> checkpoint;
    PinnedTransferBuffer continuation{kContinuationTransferBytes};
    PinnedTransferBuffer exports{kContinuationTransferBytes};
    // The device memory each decode graph executable took when the startup Program instantiated
    // and uploaded it, by topology in the order of each class's first profile. A later Program
    // with deferred graphs sets that much aside for each.
    std::vector<std::size_t> graph_bytes;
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
          io_layout{.chunk = static_cast<std::int32_t>(plan.inputs.prefill_chunk)},
          layout(plan_persistent<Variant>(plan.inputs, plan.page_groups)),
          stages(stage_workspace<Variant>(plan.inputs)),
          owned_host(host != nullptr
                         ? nullptr
                         : std::make_unique<ProgramHostImpl<Variant>>(host_sizes(plan.inputs))),
          staging(host != nullptr ? *host : *owned_host),
          lease_layout(vision_lease_layout<Variant>(
              plan.inputs, model_in.pinned_vision ? model_in.pinned_vision->size() : 0U)),
          tail(layout.bytes, layout.kv.pool, lease_layout.bytes, kVisionLeasePromptPages),
          persistent(tail.persistent_arena(layout.bytes)), workspace(plan.workspace_bytes),
          io_host(staging.io), egress_host(staging.egress), ingress_host(staging.ingress),
          sampled_host(staging.sampled), logprob_host(staging.logprob),
          ngram_params(ops::make_ngram_parameters(Text::vocab_rows, Text::eos_token, Text::ple_base,
                                                  0, Text::ple_seed)),
          decode_profiles(decode_graph_profiles(plan.inputs.capacity)),
          graph_allowance_bytes(plan.graph_allowance_bytes), graph_capture(graph_capture_in),
          drafts(plan.inputs.features.mtp_drafts),
          verify_width(static_cast<std::int32_t>(plan.inputs.features.mtp_drafts) + 1),
          headroom(mtp_headroom(plan.inputs.features.mtp_drafts)),
          tail_slot_count(static_cast<std::size_t>(plan.inputs.max_concurrency) *
                          (plan.inputs.features.mtp_drafts == 0 ? 1U : 2U)),
          lane_state_bytes(lane_bytes(plan.inputs)), spec_in_host(staging.spec_in),
          spec_out_host(staging.spec_out), commit_host(staging.commit), mtp_io_host(staging.mtp_io),
          decision_host(staging.decision), embedding_host(staging.embedding),
          route_host(staging.routes), checkpoint_host(staging.checkpoint),
          continuation_transfer(staging.continuation), export_transfer(staging.exports) {
        if (!(staging.sizes == host_sizes(plan.inputs))) {
            throw std::logic_error("Qwen4 host staging was sized for another plan");
        }
        if ((model.vision.has_value() || model.pinned_vision != nullptr) !=
                plan.inputs.features.vision ||
            (model.pinned_vision != nullptr) != plan.inputs.features.dynamic_vision) {
            throw std::invalid_argument("Qwen4 loaded Vision weights do not match the startup features");
        }
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        kv.emplace(backing, layout.kv);
        if (model.pinned_vision != nullptr) {
            kv->pool().configure_tail(tail.tail_pages());
            leased_weights = model.bind_vision(lease_layout.weights.bind(tail.alias()));
            encoder_work.emplace(lease_layout.scratch.bind(tail.alias()));
        }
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
        logprob_records =
            static_cast<ops::LogprobRecord*>(layout.logprob_records.bind(backing).data);
        ingress        = static_cast<DecodeIngress*>(ingress_host.data());
        *ingress       = DecodeIngress{};
        if (drafts != 0) {
            mtp_tails     = layout.mtp_tails.bind(backing);
            tail_hidden   = layout.tail_hidden.bind(backing);
            ngram_scratch = layout.ngram_scratch.bind(backing);
            spec_scratch  = layout.spec_scratch.bind(backing);
            const RoundRecordLayout<Variant> records = plan_round_records<Variant>(plan.inputs);
            round_limit = workspace.capacity() - records.bytes;
            const DeviceSpan tail{static_cast<std::byte*>(workspace.base()) + round_limit,
                                  records.bytes};
            index_records = records.index_records.bind(tail);
            ple_window    = records.ple_window.bind(tail);
            replay.emplace(tail, *records.replay);
            spec_in_device     = layout.spec_ingress.bind(backing).data;
            spec_out_device    = layout.spec_egress.bind(backing).data;
            commit_device      = layout.commit_ingress.bind(backing).data;
            mtp_io_device      = layout.mtp_io.bind(backing).data;
            *spec_in()         = SpecIngress{};
        }
        if (layout.decision_keys) { decision_keys = layout.decision_keys->bind(backing); }
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        const std::uint32_t kv_layers = kv->layers();
        index_keys.reserve(kv_layers);
        const auto pages = static_cast<std::int32_t>(kv->pool().page_group_count());
        for (std::uint32_t layer = 0; layer < kv_layers; ++layer) {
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
            .lane_bytes           = lane_state_bytes,
            .token_domain         = static_cast<std::uint32_t>(Text::token_domain)});
        decision_key     = image::decision_state_compatibility_key(continuation_key);
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            lanes[lane].speculative = runtime::initial_speculative_stats(
                drafts == 0 ? SpeculativeBackend::None : SpeculativeBackend::Mtp, drafts);
        }
        if (drafts != 0 && model.features.mtp_drafts == 0) {
            throw std::invalid_argument("Qwen4 MTP requires a model loaded with its draft layer");
        }
        validate_graph_profiles(decode_profiles, capacity - 1U, "Qwen4 decode");
        device.synchronize();
        if (inputs.use_cuda_graph) {
            if (graph_capture == runtime::GraphCapture::Eager) {
                prepare_decode_graphs();
            } else {
                plan_deferred_graphs();
            }
        }
    }

    // The bytes of one lane's fixed state (lane_pieces).
    [[nodiscard]] static std::size_t lane_bytes(const PlanInputs& inputs) noexcept {
        return Text::gdn_layers * (kConvRun + kRecurrentRun) + Text::qsa_layers * kTailRun +
               kNgramRun + kPleRun + (inputs.features.mtp_drafts == 0 ? 0U : kTailRun + kHiddenRun);
    }

    // The staging sizes `inputs` fixes; a frame a plan does not use keeps one byte.
    [[nodiscard]] static ProgramHostSizes host_sizes(const PlanInputs& inputs) {
        const bool mtp = inputs.features.mtp_drafts != 0;
        ProgramHostSizes sizes;
        sizes.io = sizeof(std::int32_t) *
                   static_cast<std::size_t>(
                       IoLayout{.chunk = static_cast<std::int32_t>(inputs.prefill_chunk)}.ints());
        sizes.logprob =
            sizeof(ops::LogprobRecord) * inputs.max_concurrency * (inputs.features.mtp_drafts + 1U);
        sizes.spec_in  = mtp ? sizeof(SpecIngress) : 1;
        sizes.spec_out = mtp ? sizeof(SpecEgress) : 1;
        sizes.commit   = mtp ? sizeof(CommitIngress) : 1;
        sizes.mtp_io = mtp ? sizeof(MtpCallIo) * static_cast<std::size_t>(mtp_io_calls(inputs)) : 1;
        sizes.decision   = inputs.lora.has_decision_head
                               ? sizeof(float) * std::max<std::size_t>(inputs.prefill_chunk,
                                                                       kMaximumDecisionOptions)
                               : 1;
        sizes.embedding  = inputs.lora.embedding_head_dim != 0
                               ? sizeof(float) * inputs.lora.embedding_head_dim *
                                    static_cast<std::size_t>(embedding_readouts(
                                        std::min(inputs.prefill_chunk, inputs.capacity)))
                               : 1;
        sizes.checkpoint = lane_bytes(inputs);
        sizes.lanes      = inputs.max_concurrency;
        return sizes;
    }

    // The staging this Program allocated for want of a caller's; null when it borrows one.
    [[nodiscard]] std::unique_ptr<ProgramHostImpl<Variant>> take_staging() noexcept {
        return std::move(owned_host);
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
        require_pool_adapter(options.adapter);
        auto base                             = std::make_unique<RequestBasePlanImpl<Variant>>();
        base->adapter                         = options.adapter;
        base->summary.prompt_tokens           = static_cast<std::uint32_t>(size);
        base->summary.requested_output_tokens = options.requested_output_tokens;
        // A traced request consumes even its final draw, so it needs one more KV position.
        const std::uint32_t final_draw = options.routes ? 0U : 1U;
        const std::uint32_t capacity_output =
            base->summary.prompt_tokens < capacity
                ? capacity - base->summary.prompt_tokens + final_draw
                : final_draw;
        base->summary.effective_output_tokens =
            std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                                   ? FinishReason::OutputLimit
                                                   : FinishReason::ContextCapacity;
        base->summary.transient_alignment    = 1;
        base->summary.transient_bytes        = 0;
        base->sampling                       = translate_sampling(options.sampling);
        base->logprobs                       = options.logprobs;
        base->routes                         = options.routes;
        base->reusable = options.allow_prefix_reuse && prompt.identity.reusable;
        for (const qwen_vl::PromptBoundary& boundary : prompt.identity.boundaries) {
            if (boundary.publish && boundary.depth != 0 && boundary.depth < size) {
                base->publish_depths.push_back(boundary.depth);
            }
        }
        if (prompt.has_media()) { plan_vision(*base, prompt); }
        const std::uint32_t full_output      = base->summary.effective_output_tokens == 0
                                                   ? 0U
                                                   : base->summary.effective_output_tokens - 1U;
        const auto reach                     = [&](std::uint32_t output) {
            return pages_for_tokens(
                std::min(capacity, base->summary.prompt_tokens + output + headroom));
        };
        base->kv_page_ceiling     = reach(full_output + (options.routes ? 1U : 0U));
        base->kv_page_entitlement = options.routes
                                        ? base->kv_page_ceiling
                                        : reach(std::min(full_output, kDecodeReservationWindow));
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
        plan->logprobs                           = base.logprobs;
        plan->routes                             = base.routes;
        plan->kv_page_entitlement                = base.kv_page_entitlement;
        plan->kv_page_ceiling                    = base.kv_page_ceiling;
        plan->reusable                           = base.reusable;
        plan->adapter                            = base.adapter;
        const LaneState& state                   = lanes[lane];
        // Retained state encodes the weights of the adapter that produced it; no other adapter
        // continues it, and a decision state continues only a decision.
        if (base.reusable && state.retained && state.kv && state.adapter == base.adapter &&
            !state.decision_state) {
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
        if (base.vision_control != nullptr) {
            // Only the items the prefill past reuse_base reaches are encoded.
            qwen_vl::VisionPrefillPlan vision;
            vision.control = base.vision_control;
            for (std::size_t index = 0; index < base.vision_control->items.size(); ++index) {
                const qwen_vl::VisionItemControl& item = base.vision_control->items[index];
                const auto first = static_cast<std::uint32_t>(item.scatter_indices.front());
                const auto end   = static_cast<std::uint32_t>(item.scatter_indices.back()) + 1U;
                if (end <= plan->reuse_base) { continue; }
                vision.uses.push_back(
                    qwen_vl::VisionUseSpan{first, end, static_cast<std::uint32_t>(index)});
            }
            if (!vision.uses.empty()) {
                plan->summary.transient_alignment = 256;
                plan->summary.transient_bytes     = encoder_work ? 0U : base.vision_output_bytes;
                plan->summary.kv_tail_pages       = encoder_work ? tail.tail_pages() : 0U;
                plan->summary.admission.main_kv_pages =
                    plan->kv_page_entitlement + plan->summary.kv_tail_pages;
                plan->vision = std::move(vision);
            }
        }
        plan->summary.service_work_quanta =
            service_work(plan->summary, plan->reuse_base) + plan->capture_frontiers.size() +
            (plan->vision ? plan->vision->uses.size() : 0U);
        return Plan(std::move(plan));
    }

    // The Vision items of a media prompt: their Text consumer spans, ascending and disjoint, and
    // the encoder workspace and output of the largest.
    void plan_vision(RequestBasePlanImpl<Variant>& base, const PreparedPrompt& prompt) const {
        if (!inputs.features.vision) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        auto control =
            std::make_shared<qwen_vl::VisionControl>(qwen_vl::build_vision_control(prompt));
        std::size_t max_merged     = 0;
        std::uint32_t previous_end = 0;
        const std::size_t scratch  = encoder_work ? encoder_work->capacity() : workspace.capacity();
        for (const qwen_vl::VisionItemControl& item : control->items) {
            if (item.scatter_indices.empty()) {
                throw std::invalid_argument("vision item has no Text consumer columns");
            }
            const auto first = static_cast<std::uint32_t>(item.scatter_indices.front());
            const auto end   = static_cast<std::uint32_t>(item.scatter_indices.back()) + 1U;
            if (first < previous_end) {
                throw std::invalid_argument("vision item consumer spans overlap");
            }
            if (end > base.summary.prompt_tokens) {
                throw std::invalid_argument("vision item consumer span exceeds prompt");
            }
            if (VisionEncoderOf<Variant>::workspace_bytes(item) > scratch) {
                throw std::invalid_argument("vision item exceeds the Program workspace envelope");
            }
            previous_end = end;
            max_merged   = std::max(max_merged, item.merged_count);
        }
        base.vision_output_bytes = VisionEncoderOf<Variant>::output_transient_bytes(max_merged);
        if (encoder_work && base.vision_output_bytes > lease_layout.output.bytes) {
            throw std::invalid_argument("vision item exceeds the lease's output envelope");
        }
        base.vision_control = std::move(control);
    }

    // Whether the plan's Vision lease can take the KV pool's tail now (`evict`: once every other
    // retained lane has released its pages). A lane holding tail pages blocks it unless it is the
    // admitted lane itself starting over or, with `evict`, a retained lane.
    [[nodiscard]] bool lease_fits(std::uint32_t lane, const Plan& plan, bool evict) const noexcept {
        if (plan.impl_->summary.kv_tail_pages == 0) { return true; }
        const PagedKVPool& pool = kv->pool();
        if (pool.tail_busy()) { return false; }
        std::uint32_t credit = 0, tail_credit = 0;
        for (std::uint32_t n = 0; n < max_concurrency; ++n) {
            if (!lanes[n].kv || (n != lane && !(evict && lanes[n].retained))) { continue; }
            credit += lanes[n].kv->page_entitlement();
            if (n != lane || plan.impl_->reuse == PrefixReusePath::FullReset) {
                tail_credit += lanes[n].kv->tail_page_count();
            }
        }
        return pool.mapped_tail_pages() == tail_credit &&
               plan.impl_->summary.admission.main_kv_pages <=
                   pool.page_group_count() - (pool.entitled_pages() - credit);
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const Plan& plan,
                                      bool include_encoder = true) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        if (include_encoder && !lease_fits(lane, plan, false)) { return false; }
        const std::uint32_t old = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        return kv->pool().can_replace_entitlement(old, plan.impl_->kv_page_entitlement);
    }

    // Whether the plan fits once every other retained lane has released its pages.
    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane, const Plan& plan,
                                                              bool include_encoder = true) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        if (include_encoder && !lease_fits(lane, plan, true)) { return false; }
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
                                                                Plan&& plan_in,
                                                                runtime::TransientRegion transient = {}) {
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
                state.mtp_frontier = 0;
            } else {
                const bool append = plan.reuse == PrefixReusePath::AppendAtFrontier;
                if (!state.retained || !state.kv || state.adapter != plan.adapter ||
                    (append ? state.execution_frontier != plan.reuse_base
                            : !state.checkpoint.valid ||
                                  state.checkpoint.frontier != plan.reuse_base)) {
                    throw std::logic_error("request plan no longer matches the retained lane");
                }
                if (!append) {
                    buffer_to_pieces(lane_pieces(lane), checkpoint_host[lane].data(),
                                     device.stream);
                    // A checkpoint is captured before the bridge: the draft layer waits for the
                    // prompt's next token there.
                    state.mtp_frontier = drafts == 0 ? 0U : plan.reuse_base - 1U;
                }
                state.kv->trim_tokens(plan.reuse_base);
                state.kv->set_page_entitlement(
                    std::max(state.kv->mapped_page_count(), plan.kv_page_entitlement));
                state.checkpoint = {};
            }
            state.retained       = false;
            state.decision_state = false;
            if (plan.adapter >= 0) { (void)lora_residency.slot_of(plan.adapter); } // resident
            state.adapter      = plan.adapter;
            LaneVision& vision = lane_vision[lane];
            vision.reset();
            if (plan_in.impl_->vision) {
                vision.transient = transient;
                if (encoder_work) {
                    // The lease takes the KV pool's tail before the lane maps its prompt pages.
                    vision.lease = std::make_unique<runtime::VisionLease>(
                        kv->pool(), *model.pinned_vision,
                        lease_layout.weights.bind(tail.alias()), device.stream);
                    const DeviceSpan out = lease_layout.output.bind(tail.alias());
                    vision.transient     = {static_cast<std::byte*>(out.data), out.bytes, 256};
                }
            }
            state.kv->materialize_tokens(std::min(capacity, prompt_tokens + headroom),
                                         device.stream);
            install_sampling(lane, plan.sampling);
            state.logprobs = plan.logprobs;
            state.routes   = plan.routes;
            if (state.routes) {
                state.routes->layers = Text::layers;
                state.routes->top_k  = Text::experts_per_token;
                if (!route_staging) {
                    const auto columns =
                        std::max<std::size_t>(prefill_chunk, kMaximumVerifyColumns);
                    route_staging.emplace(columns * kRouteWidth * sizeof(std::int32_t));
                }
            }
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.identity.assign(prompt);
            state.rope_delta         = prompt.rope_delta;
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.timings            = {};
            state.speculative        = runtime::initial_speculative_stats(
                drafts == 0 ? SpeculativeBackend::None : SpeculativeBackend::Mtp, drafts);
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
            if (plan_in.impl_->vision) {
                vision.plan = std::move(plan_in.impl_->vision);
                vision.session = std::make_unique<VisionSessionOf<Variant>>(
                    device, leased_weights ? *leased_weights : *model.vision,
                    encoder_work ? *encoder_work : workspace, *state.prompt, *vision.plan,
                    vision.transient);
            } else if (state.prompt->has_media()) {
                // Every item lies in the reused prefix; its patches are not needed.
                state.prompt->release_media_payload();
            }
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
            return decisions[lane] ? advance_decision(lane) : advance_prefill(lane);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
    }

    // ----------------------------------------------------------------- decisions (decision_impl.h)

    using DecisionPlan = runtime::decision::DecisionPlan;

    [[nodiscard]] BasePlan plan_decision_base(const DecisionPrompt& prompt,
                                              const runtime::ResolvedDecisionOptions& options);
    [[nodiscard]] Plan plan_decision_for_lane(std::uint32_t lane, const DecisionPrompt& prompt,
                                              const BasePlan& base_plan,
                                              std::span<const std::uint32_t> capture_depths);
    [[nodiscard]] runtime::PrefillStepResult start_decision_lane(std::uint32_t lane,
                                                                 DecisionPrompt&& prompt,
                                                                 Plan&& plan_in,
                                                                 runtime::TransientRegion transient);
    [[nodiscard]] DecisionOutcome take_decision_lane(std::uint32_t lane);
    [[nodiscard]] bool retained_lane_holds_decision(std::uint32_t lane) const noexcept {
        return lane < max_concurrency && lanes[lane].retained && lanes[lane].decision_state;
    }
    [[nodiscard]] std::optional<std::string> decision_state_alias(const DecisionPrompt& prompt,
                                                                  std::uint32_t depth) const;
    [[nodiscard]] cache::ContinuationImage export_decision_state_background(std::uint32_t lane) const;
    [[nodiscard]] std::uint32_t
    preflight_decision_state_metadata(const cache::SessionCandidateDescriptor& candidate,
                                      const DecisionPrompt& prompt) const noexcept;
    [[nodiscard]] std::uint32_t
    preflight_decision_state(const cache::ContinuationImage& candidate,
                             const DecisionPrompt& prompt, std::int32_t adapter,
                             std::uint32_t* divergence_tokens) const noexcept;
    [[nodiscard]] std::shared_ptr<DecodedContinuation>
    decode_decision_state(const cache::ContinuationImage& candidate) const;
    [[nodiscard]] ContinuationRestoreFailure
    import_decision_state_lane(std::uint32_t lane, const cache::ContinuationImage& candidate,
                               const DecodedContinuation& decoded, const DecisionPrompt& prompt,
                               std::int32_t adapter, runtime::KvPageFootprint entitlement) noexcept;

    // The decision schedule's units and their spans (decision_impl.h).
    struct DecisionRun;
    using SpanReadout = std::function<void(const SpanBuffers<Text>&, WorkspaceArena&)>;
    [[nodiscard]] runtime::PrefillStepResult advance_decision(std::uint32_t lane);
    std::uint32_t decision_state_unit(std::uint32_t lane, DecisionRun& decision,
                                      bool& host_input_consumed);
    void decision_image_unit(DecisionRun& decision);
    void decision_pass_unit(std::uint32_t lane, DecisionRun& decision,
                            const runtime::branch_pack::Pass& pass);
    std::uint32_t decision_long_unit(std::uint32_t lane, DecisionRun& decision);
    void decision_span(std::uint32_t lane, std::span<const TokenId> ids, std::uint32_t begin,
                       std::span<const std::int32_t> rope, const qwen_vl::VisionChunk& chunk,
                       std::span<const std::pair<Tensor, std::int32_t>> image_runs,
                       std::span<const runtime::branch_pack::Segment> segments,
                       const SpanReadout& readout);
    void project_readouts(const SpanBuffers<Text>& span, WorkspaceArena& hc_work,
                          const Tensor& column_storage, const Tensor& residual_block,
                          const Tensor& hidden_block, std::span<const std::int32_t> columns,
                          const Tensor& weight, const Tensor& bias, Tensor& out);
    // Projects the span's pooling columns `columns`, one per branch in `branches`, through the
    // leading embedding_dimensions rows of the lane adapter's embedding head and stores each
    // branch's raw vector.
    void store_embeddings(std::uint32_t lane, DecisionRun& decision, const SpanBuffers<Text>& span,
                          WorkspaceArena& hc_work, std::span<const std::uint32_t> branches,
                          std::span<const std::int32_t> columns);
    [[nodiscard]] cache::ContinuationImage decision_state_image(std::uint32_t lane,
                                                                std::uint32_t depth,
                                                                std::int32_t rope_delta,
                                                                PinnedTransferBuffer& transfer,
                                                                cudaStream_t stream) const;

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
            if (drafts != 0 && state.mtp_frontier != state.execution_frontier) {
                throw std::logic_error("MTP decode row's draft layer is not at its frontier");
            }
        }
        if (drafts != 0) { return decode_mtp_batch(batch_lanes, budgets); }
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
            round_adapters             = false;
            std::array<std::uint32_t, kMaximumConcurrency> column_lanes{};
            for (std::int32_t column = 0; column < rows; ++column) {
                const std::uint32_t lane = batch_lanes[order[static_cast<std::size_t>(column)]];
                column_lanes[static_cast<std::size_t>(column)] = lane;
                LaneState& state         = lanes[lane];
                max_frontier             = std::max(max_frontier, state.execution_frontier);
                round_adapters           = round_adapters || state.adapter >= 0;
                order_after_checkpoint(lane);
                stage_decode_row(column, rows, lane, state.ledger.back(),
                                 state.execution_frontier, state.rope_delta, state.sampling,
                                 adapter_slot(state.adapter));
                state.kv->materialize_tokens(state.execution_frontier + 1U, device.stream);
            }
            stage_decode_segments(rows);
            launch_round(batch_lanes, max_frontier);
            const bool scored =
                score_round(std::span<const std::uint32_t>(column_lanes.data(),
                                                           static_cast<std::size_t>(rows)),
                            1, sampled.slice(0, 0, rows), nullptr);
            device.synchronize();
            const auto* tokens = static_cast<const std::int32_t*>(sampled_host.data());
            for (std::int32_t column = 0; column < rows; ++column) {
                const std::size_t row = order[static_cast<std::size_t>(column)];
                append_routes(lanes[column_lanes[column]], rows, column, 1);
                egress_rows[row]      = tokens[column];
                if (scored) { round_logprobs[row] = host_logprobs()[column]; }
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
                .tokens   = std::span<const TokenId>(egress_rows.data(), batch_lanes.size()),
                .logprobs = scored ? std::span<const ops::LogprobRecord>(round_logprobs.data(),
                                                                         batch_lanes.size())
                                   : std::span<const ops::LogprobRecord>()};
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
        if (drafts != 0) {
            resolve_mtp_batch(batch_lanes, accepted, terminal, cancelled);
            return;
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
        const auto required_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(state.execution_frontier) + 1ULL + headroom));
        const std::uint32_t required = pages_for_tokens(required_tokens);
        const std::uint32_t current  = state.kv->page_entitlement();
        if (required <= current) { return true; }
        if (required > state.kv_page_ceiling) { return false; }
        const std::uint32_t chunked =
            std::min(capacity, required_tokens + kDecodeGrowthChunkTokens);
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
                            runtime::lora::Replacement* replacement = nullptr) {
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
        if (!model.lora) { throw std::invalid_argument("selected LoRA adapter is outside the pool"); }
        return runtime::lora::adapter_scope(model.lora->fingerprints, adapter);
    }

    [[nodiscard]] std::int32_t retained_lane_adapter(std::uint32_t lane) const noexcept {
        return lane < max_concurrency && lanes[lane].retained ? lanes[lane].adapter : -1;
    }

    // ----------------------------------------------------------------- retention and images

    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept {
        return lane < max_concurrency && lanes[lane].retained;
    }

    [[nodiscard]] std::size_t retained_lane_resident_bytes(std::uint32_t lane) const noexcept {
        if (!has_retained_lane(lane) || !lanes[lane].kv) { return 0; }
        return static_cast<std::size_t>(lanes[lane].kv->mapped_page_count()) *
                   kv->pool().page_payload_bytes() +
               lane_state_bytes;
    }

    [[nodiscard]] std::size_t retained_lane_reused_bytes(std::uint32_t lane,
                                                         const Plan& plan) const noexcept {
        if (!has_retained_lane(lane) || plan.impl_ == nullptr ||
            plan.impl_->reuse == PrefixReusePath::FullReset) {
            return 0;
        }
        return static_cast<std::size_t>(pages_for_tokens(plan.impl_->reuse_base)) *
                   kv->pool().page_payload_bytes() +
               lane_state_bytes;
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
        ImageFacts facts;
        try {
            facts = validate_image(candidate);
            // The image's state encodes its producer's weights: it restores only into a request
            // of that same adapter. An adapter lane's slot was made resident at admission.
            if (facts.adapter != adapter_fingerprint(adapter) ||
                (adapter >= 0 && lora_residency.slot_of(adapter) < 0)) {
                return Failure::MetadataMismatch;
            }
            if (reusable_depth(prompt, facts.ledger, facts.identity, facts.frontier,
                               facts.boundary) == 0) {
                return Failure::VerifyDepthMismatch;
            }
        } catch (...) { return Failure::MetadataMismatch; }
        if (decoded.text_kv.valid_tokens != facts.frontier ||
            decoded.lane.size() != lane_state_bytes ||
            decoded.checkpoint.has_value() != facts.boundary.has_value() ||
            (decoded.checkpoint && decoded.checkpoint->size() != lane_state_bytes)) {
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
        snapshot.session_digest = image::ledger_digest(lanes[lane].ledger);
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
        const std::int32_t adapter = adapter_of(facts.adapter);
        const std::shared_ptr<DecodedContinuation> decoded = decode_continuation(restored);
        const std::uint32_t pages                          = pages_for_tokens(facts.frontier);
        if (!kv_reservation_fits(pages, 0)) {
            throw std::invalid_argument(
                "session snapshot does not fit the free KV capacity; evict other sessions first");
        }
        if (!ensure_adapter_resident(adapter, release_retained)) {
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
        for (std::size_t index = 0; index < graph_eager.size(); ++index) {
            out.cuda_graphs_pending +=
                graph_eager[index] || graphs.profiles[index].definition.ready() ? 0U : 1U;
        }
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
        for (std::size_t index = 0; index < graph_eager.size(); ++index) {
            if (graph_eager[index] || graphs.profiles[index].definition.ready()) { continue; }
            capture_deferred(index);
            return true;
        }
        return false;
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
        CUDA_CHECK(cudaEventRecord(route_read.get(), device.stream));
    }

    [[nodiscard]] bool expert_routing_read_ready() const {
        const cudaError_t status = cudaEventQuery(route_read.get());
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        return true;
    }

    void wait_expert_routing_read() const { CUDA_CHECK(cudaEventSynchronize(route_read.get())); }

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
    // The pinned host staging: borrowed from the Engine (runtime.h ProgramHost), or owned here
    // when the caller has none. Every pinned host buffer below except route_staging is a part of
    // it.
    std::unique_ptr<ProgramHostImpl<Variant>> owned_host;
    ProgramHostImpl<Variant>& staging;

    // Vision `dynamic`: the lease's layout over the KV pool's tail pages, which the persistent
    // arena's backing maps a second time (empty layout and tail without a lease).
    const runtime::VisionLeaseLayout lease_layout;
    PagedKVTailBacking tail;
    DeviceArena persistent;
    WorkspaceArena workspace;
    // Which pool adapter occupies each bank slot; no slots without a pool.
    runtime::lora::SlotResidency no_adapters;
    runtime::lora::SlotResidency& lora_residency =
        model.lora ? model.lora->bank->residency() : no_adapters;
    // Whether a staged decode or MTP row selects an adapter, which sets the round's LoRA mode and
    // the installed executable's switch; and the definition a decode graph capture is recording,
    // whose switched regions hold both sides of every LoRA leaf.
    bool round_adapters                = false;
    DecodeGraphDefinition* capturing   = nullptr;
    std::optional<qwen_vl::VisionWeights> leased_weights; // the encoder bound over the lease
    std::optional<WorkspaceArena> encoder_work;            // the lease's encoder scratch
    std::optional<LayeredPagedKVCache> kv;
    std::vector<Tensor> index_keys; // per QSA layer, the index plane as [128, 16, pages]
    Tensor conv, recurrent, tails, ngram, ple_history, token_counts, route_counts, hc_sync, io,
        egress;
    ops::SamplingConfig* sampling_device = nullptr;

    PinnedHostBuffer& io_host;
    PinnedHostBuffer& egress_host;
    PinnedHostBuffer& ingress_host;
    PinnedHostBuffer& sampled_host;
    std::array<TokenId, kMaximumConcurrency> egress_rows{};
    // Log probabilities: the device records of the round being scored in its column order, their
    // pinned landing buffer, and the last round's records in the caller's row order (the
    // BatchedGeneratedRound or prefill GeneratedRound it returned).
    ops::LogprobRecord* logprob_records = nullptr;
    PinnedHostBuffer& logprob_host;
    std::array<ops::LogprobRecord, kMaximumVerifyColumns> round_logprobs{};
    const ops::NgramHashParameters ngram_params;

    // Decode rounds: the pinned frame, its device copy, the sampled tokens, and the exact-B
    // graph family over the context profiles.
    DecodeIngress* ingress = nullptr;
    void* ingress_device   = nullptr;
    Tensor sampled;
    const std::vector<GraphExecutionProfile> decode_profiles;
    DecodeGraphFamily graphs;
    static constexpr std::size_t kRouteWidth = Text::layers * Text::experts_per_token;
    std::optional<PinnedHostBuffer> route_staging;

    struct TracedGraph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        std::optional<bool> adapters;
    };

    std::vector<TracedGraph> traced_graphs;
    const std::size_t graph_allowance_bytes;
    const runtime::GraphCapture graph_capture;

    // ------------------------------------------------------------------------------- MTP
    // K, T = K + 1, the positions a round writes past the frontier, QSA tail slots per layer,
    // and the bytes of one lane's fixed state (lane_pieces).
    const std::uint32_t drafts;
    const std::int32_t verify_width;
    const std::uint32_t headroom;
    const std::size_t tail_slot_count;
    const std::size_t lane_state_bytes;
    PinnedHostBuffer& spec_in_host;
    PinnedHostBuffer& spec_out_host;
    PinnedHostBuffer& commit_host;
    PinnedHostBuffer& mtp_io_host;
    // Decisions: the landing buffer of one unit's probabilities, and each lane's long-branch
    // option keys (layout.decision_keys); empty without a decision head.
    PinnedHostBuffer& decision_host;
    Tensor decision_keys;
    // Embeddings: the landing buffer of one unit's head outputs, FP32 [D, readouts]; one byte
    // without an embedding head.
    PinnedHostBuffer& embedding_host;
    void* spec_in_device  = nullptr;
    void* spec_out_device = nullptr;
    void* commit_device   = nullptr;
    void* mtp_io_device   = nullptr;
    Tensor mtp_tails, tail_hidden, ngram_scratch, spec_scratch;
    // The round records at the workspace tail, above round_limit (plan_round_records).
    Tensor index_records, ple_window;
    std::optional<GdnReplayRecords> replay;
    std::size_t round_limit = 0;
    // The last round's rows in ascending lane order, and its licensed tokens and counts in the
    // caller's row order (the BatchedGeneratedRound it returned).
    std::array<std::uint32_t, kMaximumConcurrency> round_lanes{};
    std::int32_t round_rows = 0;
    std::array<TokenId, kMaximumVerifyColumns> spec_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> spec_counts{};
    std::int32_t mtp_calls = 0; // MtpCallIo entries the current prefill step has staged

    std::size_t graph_observed_bytes = 0;
    // Deferred capture (plan_deferred_graphs): the memory set aside for each uncaptured topology,
    // the topology classes in reservation order, what instantiations took, and the profiles whose
    // capture failed.
    GraphMemoryReservation graph_reservation;
    std::vector<std::uint32_t> graph_classes;
    std::size_t graph_instantiated_bytes = 0;
    std::vector<bool> graph_eager;
    // The readout of the decode or MTP round of B rows, recorded where the round body (eager, or
    // at graph capture) allocates it: the head logits BF16 [vocab_rows, B * T] in its column
    // (ascending lane, then verify position) order, which stay intact once the round has run until
    // the next span, and the head scratch that follows them, free once the round's sampling or
    // acceptance is done. Read by token_logprobs and by the qualification hooks.
    struct RoundReadout {
        Tensor logits;
        DeviceSpan scratch;
    };
    std::array<RoundReadout, kMaximumConcurrency> round_readouts{};

    static constexpr std::size_t kRouteCounterCells =
        2U * static_cast<std::size_t>(Text::layers) * static_cast<std::size_t>(Text::experts);
    PinnedHostBuffer& route_host;
    CudaEvent route_read;

    std::array<LaneState, kMaximumConcurrency> lanes{};

    // One lane's Vision prefill: the items it encodes, the session encoding them into the
    // transient (or the lease's output) as chunks reach them, and the lease while it holds the
    // KV pool's tail. The session refers to the plan and to the lane's prompt.
    struct LaneVision {
        std::optional<qwen_vl::VisionPrefillPlan> plan;
        runtime::TransientRegion transient;
        std::unique_ptr<runtime::VisionLease> lease;
        std::unique_ptr<VisionSessionOf<Variant>> session;

        void reset() noexcept {
            session.reset();
            lease.reset();
            plan.reset();
            transient = {};
        }
    };
    std::array<LaneVision, kMaximumConcurrency> lane_vision{};

    // One lane's System One decision in progress (decision_impl.h). It stays Prefilling until every
    // unit ran: its state chunks from `state_cursor`, the distinct question images, the packed
    // passes, then the long branches. The lane's LaneVision encodes the state's images and holds
    // the lease; the question images land in `branch_store`, in the same transient (or the lease's
    // output) once the state's images are consumed.
    struct DecisionRun {
        DecisionPrompt prompt;
        std::shared_ptr<const DecisionPlan> plan;
        std::uint32_t media_payloads          = 0;
        bool host_input_consumed_pending      = false;
        std::uint32_t reused_state_tokens     = 0;
        std::uint32_t state_cursor            = 0;
        std::vector<std::uint32_t> capture_frontiers;
        std::shared_ptr<const qwen_vl::VisionControl> branch_vision;
        Tensor branch_store;
        std::vector<std::uint32_t> branch_rows;
        std::size_t next_image = 0;
        std::vector<CudaEventTimer> branch_timers;
        std::size_t next_pass = 0;
        std::size_t next_long = 0;
        // The current long branch: its tokens already computed and its option keys projected. The
        // lane's state is saved to checkpoint_host before the first long branch.
        std::uint32_t long_cursor = 0;
        std::uint32_t long_keys   = 0;
        bool state_saved          = false;
        bool complete             = false;
        DecisionOutcome outcome;
    };
    std::array<std::optional<DecisionRun>, kMaximumConcurrency> decisions{};

    SpanObserver* observer = nullptr;
    // With an every-position observer, the window and position of each column of the next decision
    // span (SpanObserver::decision_hidden); its callers fill them.
    std::vector<std::int32_t> observed_windows;
    std::vector<std::int32_t> observed_positions;

    // Continuation identity and transfers. The staging that holds the turn-checkpoint buffers
    // outlives the streams that write them.
    cache::Bytes continuation_key;
    cache::Bytes decision_key; // image kind `decision_state` (continuation_image.h)
    // Per lane: the turn checkpoint of a generation, or the saved state a decision's long branch
    // continues from and restores.
    std::vector<PinnedHostBuffer>& checkpoint_host;
    PinnedTransferBuffer& continuation_transfer;
    PinnedTransferBuffer& export_transfer;
    CudaStream checkpoint_stream;
    CudaStream export_stream;
    CudaEvent checkpoint_fork;
    std::array<LaneEvents, kMaximumConcurrency> events;

    // ---------------------------------------------------------------------- lane state image
    //
    // The fixed state of one lane, in image order (continuation_image.h): per GDN layer the
    // convolution window, per GDN layer the recurrent state, per QSA layer the index tail, the
    // n-gram history and the PLE mix history; with MTP then the draft layer's index tail and the
    // tail hidden (the pre-mixer residual at mtp_frontier - 1). Every slot tensor is lane-major
    // inside a layer, so each is one strided run.

    static constexpr std::size_t kConvRun =
        sizeof(std::uint16_t) * static_cast<std::size_t>(Text::conv_dim) * Text::conv_state;
    static constexpr std::size_t kRecurrentRun = sizeof(float) *
                                                 static_cast<std::size_t>(Text::gdn_head_dim) *
                                                 Text::gdn_head_dim * Text::gdn_v_heads;
    static constexpr std::size_t kTailRun = sizeof(std::uint16_t) * ops::kQsaTailWords;
    static constexpr std::size_t kNgramRun = sizeof(std::int32_t) * 2U;
    static constexpr std::size_t kPleRun =
        sizeof(std::uint16_t) * static_cast<std::size_t>(Text::residual) * Text::ple_history;
    static constexpr std::size_t kHiddenRun =
        sizeof(std::uint16_t) * static_cast<std::size_t>(Text::residual);

    [[nodiscard]] static bool drafts_enabled(const SequencePlanImpl<Variant>& plan) noexcept {
        return plan.inputs.features.mtp_drafts != 0;
    }

    [[nodiscard]] std::vector<StatePiece> lane_pieces(std::uint32_t lane) const {
        std::vector<StatePiece> out;
        out.reserve(7);
        std::size_t offset = 0;
        const auto add = [&](const Tensor& slots, std::size_t run, int layers, std::size_t slots_per_layer) {
            out.push_back(StatePiece{.device       = static_cast<std::uint8_t*>(slots.data) +
                                                     static_cast<std::size_t>(lane) * run,
                                     .device_pitch = run * slots_per_layer,
                                     .offset       = offset,
                                     .host_pitch   = run,
                                     .width        = run,
                                     .height       = static_cast<std::size_t>(layers)});
            offset += run * static_cast<std::size_t>(layers);
        };
        add(conv, kConvRun, Text::gdn_layers, max_concurrency);
        add(recurrent, kRecurrentRun, Text::gdn_layers, max_concurrency);
        add(tails, kTailRun, Text::qsa_layers, tail_slot_count);
        add(ngram, kNgramRun, 1, max_concurrency);
        add(ple_history, kPleRun, 1, max_concurrency);
        if (drafts != 0) {
            add(mtp_tails, kTailRun, 1, max_concurrency);
            add(tail_hidden, kHiddenRun, 1, max_concurrency);
        }
        if (offset != lane_state_bytes) {
            throw std::logic_error("Qwen4 lane state layout does not match its byte count");
        }
        return out;
    }

private:
    void require_lane(std::uint32_t lane) const {
        if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    }

    [[nodiscard]] static bool running(const LaneState& state) noexcept {
        return state.lifecycle == Lifecycle::Prefilling || state.lifecycle == Lifecycle::Active ||
               state.lifecycle == Lifecycle::Pending;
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
        const auto found = std::find(fingerprints.begin(), fingerprints.end(), fingerprint);
        if (found == fingerprints.end()) {
            throw std::invalid_argument("continuation names a LoRA adapter outside the pool");
        }
        return static_cast<std::int32_t>(found - fingerprints.begin());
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
        lane_vision[lane].reset(); // its session may refer to the decision's state prompt
        decisions[lane].reset();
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
        state.decision_state = false;
        state.decision_partition.clear();
        state.logprobs.reset();
        state.routes.reset();
        // A cleared lane holds no adapter-dependent state and stops pinning a slot.
        state.adapter   = -1;
        state.pending   = PendingKind::None;
        state.lifecycle = Lifecycle::Empty;
    }

    // A finished request. A reusable one leaves the lane retained: its pages through the
    // execution frontier, its ledger (with the sampled, unexecuted last token) and its turn
    // checkpoint. Otherwise the lane releases everything.
    void complete_lane(std::uint32_t lane) {
        LaneState& state                = lanes[lane];
        if (state.routes && state.routes->ids.size() == state.execution_frontier * kRouteWidth) {
            // No later round will consume this draw. Run just the trunk, never the sampler.
            const auto start = Clock::now();
            state.kv->materialize_tokens(state.ledger_frontier, device.stream);
            round_adapters = state.adapter >= 0;
            stage_decode_row(0, 1, lane, state.ledger.back(), state.execution_frontier,
                             state.rope_delta, state.sampling, adapter_slot(state.adapter));
            stage_decode_segments(1);
            decode_round(1, decode_context(state.execution_frontier), true, false);
            device.synchronize();
            append_routes(state, 1, 0, 1);
            state.timings.decode_seconds +=
                std::chrono::duration<double>(Clock::now() - start).count();
        }
        const GenerationTimings timings = state.timings;
        if (state.reusable && state.kv && state.execution_frontier != 0) {
            try {
                state.kv->trim_tokens(state.execution_frontier);
                state.kv->cancel_unmapped_entitlement();
                lane_vision[lane].reset();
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
            .rope_delta         = rope_delta,
            .mtp_frontier       = drafts == 0 ? 0U : state.mtp_frontier,
            .adapter            = adapter_fingerprint(state.adapter)});
        out.boundary_metadata = image::encode_boundary(boundary);
        image::kCodec.emit_paged(out.segments, image::kTextKvSegment,
                                 export_paged_kv_logical(*state.kv, frontier, transfer, stream));
        cache::Bytes current(lane_state_bytes);
        pieces_to_bytes(lane_pieces(lane), current, transfer, stream);
        out.segments.emplace(image::kLaneSegment, std::move(current));
        if (boundary) {
            const std::uint8_t* host = settled_checkpoint_host(lane);
            out.segments.emplace(image::kCheckpointSegment,
                                 cache::Bytes(host, host + lane_state_bytes));
        }
        return out;
    }

    [[nodiscard]] cache::ContinuationImage export_lane_image(std::uint32_t lane,
                                                             PinnedTransferBuffer& transfer,
                                                             cudaStream_t stream) const {
        require_lane(lane);
        const LaneState& state       = lanes[lane];
        const std::uint32_t frontier = state.execution_frontier;
        if (!state.retained || !state.kv || frontier == 0 || state.decision_state ||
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
        std::int32_t rope_delta    = 0;
        std::uint32_t mtp_frontier = 0;
        image::AdapterFingerprint adapter{};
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
        facts.frontier     = metadata.execution_frontier;
        facts.rope_delta   = metadata.rope_delta;
        facts.mtp_frontier = metadata.mtp_frontier;
        facts.adapter      = metadata.adapter;
        if (drafts == 0 ? facts.mtp_frontier != 0
                        : facts.mtp_frontier + 1U != facts.frontier &&
                              facts.mtp_frontier != facts.frontier) {
            throw std::invalid_argument("continuation image draft-layer frontier is inconsistent");
        }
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

    [[nodiscard]] cache::Bytes lane_segment(const cache::ContinuationImage& candidate,
                                            std::string_view name) const {
        const auto found = candidate.segments.find(std::string(name));
        if (found == candidate.segments.end() || found->second.size() != lane_state_bytes) {
            throw std::invalid_argument("continuation lane state is missing or missized");
        }
        return found->second;
    }

    // Installs a validated, decoded image into a free lane as its retained continuation: the KV,
    // the lane state at the frontier and the turn checkpoint.
    void install_image(std::uint32_t lane, ImageFacts&& facts, const DecodedContinuation& decoded,
                       std::uint32_t pages, std::int32_t adapter) {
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
        state.mtp_frontier       = facts.mtp_frontier;
        state.execution_frontier = facts.frontier;
        state.ledger_frontier    = static_cast<std::uint32_t>(state.ledger.size());
        state.adapter            = adapter;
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
        // A Vision chunk overlaps one item's run at most; it encodes the item on first use.
        LaneVision& vision = lane_vision[lane];
        qwen_vl::VisionChunk chunk;
        if (vision.session) {
            chunk = vision.session->prepare_chunk(begin, end - begin);
            end   = begin + static_cast<std::uint32_t>(chunk.length);
        }
        const bool last = end == state.prompt_tokens;
        const std::span<const TokenId> ids(state.prompt->token_ids);
        run_span(lane, ids.subspan(begin, end - begin), begin, last, chunk);
        if (last && drafts != 0) {
            // The turn checkpoint is the state at the prompt end, before the bridge pairs the
            // last prompt position with the sampled token in the draft layer.
            if (state.reusable) {
                capture_checkpoint(lane, end);
                order_after_checkpoint(lane);
            }
            mtp_bridge(lane, end);
        }
        TokenId token = 0;
        if (last) { token = read_sampled(); }
        device.synchronize();
        append_routes(state, end - begin, 0, end - begin);
        if (last && drafts != 0) {
            std::copy_n(spec_out()->drafts, drafts, state.drafts.begin());
        }
        state.cursor = end;
        if (vision.session) {
            (void)vision.session->release_consumed_media_payload();
            if (vision.lease && end >= vision.plan->uses.back().end) {
                state.timings.vision_seconds += vision.session->elapsed_seconds();
                vision.lease.reset(); // the tail returns to the KV pool
            }
        }
        if (capture != state.capture_frontiers.end() && *capture == end) {
            const std::vector<TokenId> prefix(ids.begin(), ids.begin() + end);
            state.captured.push_back(CapturedContinuation{
                .depth = end,
                .image = build_image(lane, end, prefix, state.identity.export_prefix(end),
                                     state.rope_delta, std::nullopt, continuation_transfer,
                                     device.stream)});
        }
        if (last && state.reusable && drafts == 0) { capture_checkpoint(lane, end); }
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        runtime::PrefillStepResult result;
        result.summary = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                               .reused_prompt_tokens = state.reuse_base,
                                               .prefix_reuse_path    = state.reuse};
        result.processed_prompt_tokens = end - begin;
        result.host_input_consumed     = true;
        result.holding_kv_tail         = vision.lease != nullptr;
        if (!last) { return result; }

        validate_token(token);
        state.ledger.push_back(token);
        state.identity.append_generated(1, state.rope_delta);
        egress_rows[0] = token;
        if (vision.session && !encoder_work) {
            state.timings.vision_seconds += vision.session->elapsed_seconds();
        }
        vision.reset();
        state.prompt.reset();
        state.pending   = PendingKind::Begin;
        state.lifecycle = Lifecycle::Pending;
        result.complete = true;
        result.round = runtime::GeneratedRound{.tokens = std::span<const TokenId>(egress_rows.data(), 1)};
        if (state.logprobs) {
            round_logprobs[0]     = host_logprobs()[0]; // run_span scored it
            result.round.logprobs = std::span<const ops::LogprobRecord>(round_logprobs.data(), 1);
        }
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
        // An MTP verify span: GDN records instead of advancing, PLE publishes its window, the
        // QSA indexer inputs are kept for the tail carry, and only `valid` columns append KV.
        bool speculative = false;
        Tensor valid;       // I32 [B] valid columns of each row; empty: every column
        Tensor conv_gather; // I32 [T*B] lane of each column (speculative)
        Tensor conv_slots;  // I32 [B] first window slot of each row, b * T (speculative)
        // A Vision prefill span: the merged embeddings BF16 [hidden, V] that replace the token
        // embeddings of columns `visual_columns` I32 [V]. Empty: every column embeds its token.
        Tensor visual;
        Tensor visual_columns;
        // A decision's question-image runs: (store rows BF16 [hidden, n], first span column),
        // copied over the embedding's columns [first, first + n) after `visual`.
        std::span<const std::pair<Tensor, std::int32_t>> visual_runs;
        // A packed decision pass (prefill_lane's resident state is read, never written): I32 [2,S]
        // (first column, length) segments tiling the span, each continuing the lane's state of
        // `branch_prefix` positions on its own through the segmented QSA, GDN and PLE forms. Empty
        // for every other span.
        Tensor branch_segments;
        std::int32_t branch_prefix = 0;
        // LoRA: the mode, the bank slot of every row (I32 [B]; [1] for a prefill span), and a
        // prefill lane's adapter, which narrows the corrections to the sites and rank it trained.
        // The draft layer never reads them.
        LoraMode lora = LoraMode::Off;
        Tensor adapters;
        const runtime::lora::PoolEntry* occupant = nullptr;
    };

    // The Vision columns of positions [first, first + count) in a chunk's item: the item's
    // embedding columns and their span-local destinations, staged into the workspace.
    [[nodiscard]] std::pair<Tensor, Tensor> visual_scatter(const qwen_vl::VisionChunk& chunk,
                                                           std::uint32_t first,
                                                           std::int32_t count) {
        if (chunk.control == nullptr) { return {}; }
        const std::span<const std::int32_t> indices(chunk.control->scatter_indices);
        const auto lo = std::lower_bound(indices.begin(), indices.end(),
                                         static_cast<std::int32_t>(first));
        const auto hi = std::lower_bound(lo, indices.end(),
                                         static_cast<std::int32_t>(first) + count);
        if (lo == hi) { return {}; }
        const auto visual = static_cast<std::int32_t>(hi - lo);
        std::vector<std::int32_t> columns(static_cast<std::size_t>(visual));
        for (std::int32_t i = 0; i < visual; ++i) {
            columns[static_cast<std::size_t>(i)] = lo[i] - static_cast<std::int32_t>(first);
        }
        Tensor destination = workspace.alloc(DType::I32, {visual});
        CUDA_CHECK(cudaMemcpyAsync(destination.data, columns.data(), destination.bytes(),
                                   cudaMemcpyHostToDevice, device.stream));
        return {chunk.embeddings.slice(1, static_cast<std::int32_t>(lo - indices.begin()), visual),
                destination};
    }

    [[nodiscard]] Tensor io_i32(std::int32_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::int32_t*>(io.data) + offset, DType::I32, shape);
    }

    [[nodiscard]] Tensor ingress_i32(std::size_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::byte*>(ingress_device) + offset, DType::I32, shape);
    }

    [[nodiscard]] SpecIngress* spec_in() const noexcept {
        return static_cast<SpecIngress*>(spec_in_host.data());
    }
    [[nodiscard]] const SpecEgress* spec_out() const noexcept {
        return static_cast<const SpecEgress*>(spec_out_host.data());
    }
    [[nodiscard]] CommitIngress* commit_in() const noexcept {
        return static_cast<CommitIngress*>(commit_host.data());
    }
    [[nodiscard]] Tensor spec_i32(std::size_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::byte*>(spec_in_device) + offset, DType::I32, shape);
    }
    [[nodiscard]] Tensor egress_i32(std::size_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::byte*>(spec_out_device) + offset, DType::I32, shape);
    }
    [[nodiscard]] Tensor commit_i32(std::size_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::byte*>(commit_device) + offset, DType::I32, shape);
    }
    [[nodiscard]] Tensor scratch_i32(std::int32_t offset, std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::int32_t*>(spec_scratch.data) + offset, DType::I32, shape);
    }
    [[nodiscard]] Tensor mtp_io_i32(std::int32_t call, std::size_t offset,
                                    std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<std::byte*>(mtp_io_device) +
                          sizeof(MtpCallIo) * static_cast<std::size_t>(call) + offset,
                      DType::I32, shape);
    }

    // The controls of one lane's span of `width` columns at positions [begin, begin + width) over
    // the io region stage_io filled: the lane's own state slots, and its adapter.
    [[nodiscard]] SpanControl prefill_control(std::uint32_t lane, std::int32_t width,
                                              std::uint32_t begin) {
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
        if (const std::int32_t adapter = lanes[lane].adapter; adapter >= 0) {
            c.lora     = LoraMode::On;
            c.adapters = io_i32(control + 7, {1});
            c.occupant = &model.lora->bank->pool()[static_cast<std::size_t>(adapter)];
        }
        return c;
    }

    // One lane's `tokens` at positions [begin, begin + W): every layer, then (with `sample`) the
    // last column's readout and one sampled token in egress[0].
    void run_span(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t begin,
                  bool sample, const qwen_vl::VisionChunk& chunk = {}) {
        const auto width = static_cast<std::int32_t>(tokens.size());
        if (width <= 0 || width > static_cast<std::int32_t>(prefill_chunk)) {
            throw std::logic_error("Qwen4 span width is outside the planned chunk");
        }
        cudaStream_t s = device.stream;
        stage_io(lane, tokens, begin);
        SpanControl c        = prefill_control(lane, width, begin);
        const Tensor logical = io_i32(io_layout.controls() + 6, {1});

        workspace.reset();
        std::tie(c.visual, c.visual_columns) = visual_scatter(chunk, begin, width);
        SpanBuffers<Text> span = SpanBuffers<Text>::alloc(workspace, width);
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        run_layers(c, span, hc_work, lanes[lane].routes != nullptr);
        mtp_calls = 0;
        if (drafts != 0) { mtp_prefill(lane, begin, width, span, hc_work, chunk); }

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
        // Scored before the draft layer's bridge reuses the logits; advance_prefill synchronizes
        // before it reads the record.
        if (const std::optional<runtime::LogprobScoring>& scoring = lanes[lane].logprobs) {
            ops::TokenLogprobRows rows;
            runtime::enable_logprob_row(rows, 0, *scoring, lanes[lane].sampling);
            ops::token_logprobs(head.logits, out, nullptr, Text::token_domain, rows,
                                logprob_records, sample_work, s);
            CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logprob_records,
                                       sizeof(ops::LogprobRecord), cudaMemcpyDeviceToHost, s));
        }
    }

    void append_routes(LaneState& state, std::size_t columns, std::size_t first,
                       std::size_t count) {
        if (!state.routes) { return; }
        static_assert(Text::experts <= 256);
        auto& ids         = state.routes->ids;
        const auto offset = ids.size();
        ids.resize(offset + count * kRouteWidth);
        auto* out      = ids.data() + offset;
        const auto* in = static_cast<const std::int32_t*>(route_staging->data());
        for (auto col = first; col < first + count; ++col) {
            for (int layer = 0; layer < Text::layers; ++layer) {
                out = std::copy_n(in + (layer * columns + col) * Text::experts_per_token,
                                  Text::experts_per_token, out);
            }
        }
    }

    void capture_round(DecodeGraphDefinition& definition, std::int32_t rows, std::int32_t context,
                       bool trace) {
        definition.capture(device.stream, [&] {
            capturing = &definition;
            try {
                if (drafts) {
                    mtp_round(rows, context, trace);
                } else {
                    decode_round(rows, context, trace);
                }
            } catch (...) {
                capturing = nullptr;
                throw;
            }
            capturing = nullptr;
        });
    }

    void launch_round(std::span<const std::uint32_t> batch, std::uint32_t frontier) {
        const auto rows  = static_cast<std::int32_t>(batch.size());
        const bool trace = std::any_of(batch.begin(), batch.end(),
                                       [&](auto lane) { return lanes[lane].routes != nullptr; });
        if (!inputs.use_cuda_graph) {
            if (drafts) {
                mtp_round(rows, decode_context(frontier), trace);
            } else {
                decode_round(rows, decode_context(frontier), trace);
            }
            return;
        }
        auto& profile = select_graph_profile(graphs, rows, frontier, "Qwen4 decode");
        if (!trace) {
            const auto index = static_cast<std::size_t>(&profile - graphs.profiles.data());
            if (!profile.definition.ready() && !graph_eager[index]) { capture_deferred(index); }
            if (graph_eager[index]) {
                if (drafts) {
                    mtp_round(rows, decode_context(frontier));
                } else {
                    decode_round(rows, decode_context(frontier));
                }
                return;
            }
            install_graph_profile(graphs, profile, "Qwen4 decode", round_adapters)
                .launch(device.stream);
            return;
        }
        // Only traced profiles pay for the D2H nodes. Their destinations never move, even
        // when a different set of lanes occupies the same graph rows on the next replay.
        if (traced_graphs.empty()) { traced_graphs.resize(graphs.profiles.size()); }
        auto& graph = traced_graphs[&profile - graphs.profiles.data()];
        if (!graph.executable.ready()) {
            capture_round(graph.definition, rows, profile.max_execution_frontier + 1, true);
            graph.executable.instantiate(graph.definition);
        }
        if (graph.adapters != round_adapters) {
            graph.executable.set_switch(graph.definition.switch_nodes(), round_adapters);
            graph.adapters = round_adapters;
        }
        graph.executable.launch(device.stream);
    }

    // One decode round of `rows` staged rows (ingress rows [0,rows)): the ingress upload, every
    // layer, the readout of every row, sampling, and the sampled tokens' download. This is the
    // body every decode graph captures; it reads no host value at execution time except the
    // pinned ingress frame it uploads, and starts the gated residual's counters at zero.
    void decode_round(std::int32_t rows, std::int32_t max_context, bool trace = false,
                      bool sample = true) {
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
        c.lora        = round_lora_mode();
        c.adapters    = ingress_i32(offsetof(DecodeIngress, adapters), {rows});
        const Tensor logical = ingress_i32(offsetof(DecodeIngress, logical), {rows});
        const auto* configs  = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(ingress_device) + offsetof(DecodeIngress, sampling));

        workspace.reset();
        SpanBuffers<Text> span = SpanBuffers<Text>::alloc(workspace, rows);
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        run_layers(c, span, hc_work, trace);
        if (!sample) { return; }
        auto scope             = workspace.scope();
        HeadBuffers<Text> head = readout(span, hc_work, 0, rows);
        const DeviceSpan head_scratch =
            workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1));
        round_readouts[static_cast<std::size_t>(rows - 1)] = {head.logits, head_scratch};
        WorkspaceArena sample_work(head_scratch);
        Tensor out = sampled.slice(0, 0, rows);
        ops::sample(head.logits, out, Text::token_domain, configs, logical,
                    ops::kSamplePurposeDecode, sample_work, s);
        CUDA_CHECK(cudaMemcpyAsync(sampled_host.data(), sampled.data,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                                   cudaMemcpyDeviceToHost, s));
    }

    // Once a decode or MTP round over `column_lanes` (its rows in column order) is enqueued:
    // token_logprobs over the round's readout and the tokens it licensed, I32 [B * width] (with
    // MTP, `counts` I32 [B] valid columns per row), into the device records, then one copy of
    // them to the pinned host buffer. Returns false, having enqueued nothing, when no row scores;
    // the caller synchronizes before reading the records.
    [[nodiscard]] bool score_round(std::span<const std::uint32_t> column_lanes, std::int32_t width,
                                   const Tensor& tokens, const Tensor* counts) {
        const auto rows = static_cast<std::int32_t>(column_lanes.size());
        ops::TokenLogprobRows scored{.cols_per_row = width};
        for (std::int32_t row = 0; row < rows; ++row) {
            const LaneState& lane = lanes[column_lanes[static_cast<std::size_t>(row)]];
            if (lane.logprobs) {
                runtime::enable_logprob_row(scored, row, *lane.logprobs, lane.sampling);
            }
        }
        if (scored.enabled == 0) { return false; }
        const RoundReadout& view = round_readouts[static_cast<std::size_t>(rows - 1)];
        const std::int32_t columns = rows * width;
        if (view.logits.data == nullptr || view.logits.ne[1] != columns ||
            tokens.ne[0] != columns) {
            throw std::logic_error("Qwen4 round readout does not match the scored round");
        }
        WorkspaceArena work(view.scratch);
        ops::token_logprobs(view.logits, tokens, counts, Text::token_domain, scored,
                            logprob_records, work, device.stream);
        CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logprob_records,
                                   sizeof(ops::LogprobRecord) * static_cast<std::size_t>(columns),
                                   cudaMemcpyDeviceToHost, device.stream));
        return true;
    }

    [[nodiscard]] const ops::LogprobRecord* host_logprobs() const noexcept {
        return static_cast<const ops::LogprobRecord*>(logprob_host.data());
    }

    // ---------------------------------------------------------------------------- MTP rounds

    // One MTP round over decode-ready rows (validated by decode_batch): stage the frame, run the
    // round, and leave each row Pending with its licensed tokens and next drafts.
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> batch_lanes,
                     std::span<const runtime::RoundBudget> budgets) {
        const auto start = Clock::now();
        try {
            const auto rows  = static_cast<std::int32_t>(batch_lanes.size());
            const auto width = verify_width;
            const auto n     = width * rows;
            const auto lanes_count = static_cast<std::int32_t>(max_concurrency);
            std::array<std::uint32_t, kMaximumConcurrency> order{};
            for (std::int32_t row = 0; row < rows; ++row) {
                order[static_cast<std::size_t>(row)] = static_cast<std::uint32_t>(row);
            }
            std::sort(order.begin(), order.begin() + rows, [&](std::uint32_t a, std::uint32_t b) {
                return batch_lanes[a] < batch_lanes[b];
            });
            SpecIngress& in = *spec_in();
            in              = SpecIngress{};
            std::array<std::uint32_t, kMaximumConcurrency> extents{};
            std::uint32_t max_frontier = 0;
            round_adapters             = false;
            for (std::int32_t b = 0; b < rows; ++b) {
                const auto col           = static_cast<std::size_t>(b);
                const std::uint32_t lane = batch_lanes[order[col]];
                LaneState& state         = lanes[lane];
                const std::uint32_t F    = state.execution_frontier;
                const std::uint32_t budget = budgets[order[col]].generated_tokens_remaining;
                max_frontier               = std::max(max_frontier, F);
                order_after_checkpoint(lane);
                const std::uint32_t extent = std::min({drafts, budget - 1U, capacity - F - 1U});
                extents[col]               = extent;
                const TokenId anchor       = state.ledger.back();
                const auto l               = static_cast<std::int32_t>(lane);
                in.anchors[col]            = anchor;
                in.frontiers[col]          = static_cast<std::int32_t>(F);
                in.lengths[col]            = static_cast<std::int32_t>(F);
                in.extents[col]            = static_cast<std::int32_t>(extent);
                in.valid[col]              = static_cast<std::int32_t>(extent) + 1;
                in.lanes[col]              = l;
                in.budgets[col]            = static_cast<std::int32_t>(budget);
                in.rope_deltas[col]        = state.rope_delta;
                in.conv_slots[col]         = b * width;
                for (std::uint32_t j = 0; j < drafts; ++j) {
                    in.drafts[col * drafts + j] = state.drafts[j];
                }
                for (std::int32_t j = 0; j < width; ++j) {
                    const auto column = static_cast<std::size_t>(b * width + j);
                    const auto u      = static_cast<std::uint32_t>(j);
                    const auto position =
                        static_cast<std::int32_t>(F + std::min(u, extent));
                    in.ids[column]       = j == 0 || u > extent ? anchor : state.drafts[u - 1U];
                    in.positions[column] = position;
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        in.rope[axis * static_cast<std::size_t>(n) + column] =
                            position + state.rope_delta;
                    }
                    in.conv_gather[column] = l;
                }
                in.tail_slots[2 * col]      = l;
                in.tail_slots[2 * col + 1]  = lanes_count + b;
                in.mtp_slots[2 * col]       = l;
                in.mtp_slots[2 * col + 1]   = lanes_count + b;
                in.draft_carry[2 * col]     = l;
                in.draft_carry[2 * col + 1] = 2 * lanes_count + b;
                in.draft_slots[2 * col]     = 2 * lanes_count + b;
                in.draft_slots[2 * col + 1] = 2 * lanes_count + b;
                in.sampling[col]            = state.sampling;
                in.adapters[col]            = adapter_slot(state.adapter);
                round_adapters              = round_adapters || state.adapter >= 0;
                state.kv->materialize_tokens(std::min(capacity, F + 1U + headroom), device.stream);
                round_lanes[col] = lane;
            }
            std::int32_t column = 0;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                const bool active =
                    column < rows && round_lanes[static_cast<std::size_t>(column)] == lane;
                in.segments[2 * lane]     = column * width;
                in.segments[2 * lane + 1] = active ? width : 0;
                column += active ? 1 : 0;
            }
            round_rows = rows;
            // Keyed by the last verify position, the round's largest.
            const std::uint32_t key = std::min(max_frontier + drafts, capacity - 1U);
            launch_round(batch_lanes, key);
            // Licensed position j of a row was chosen from verify column j of that row.
            const Tensor licensed_counts = egress_i32(offsetof(SpecEgress, counts), {rows});
            const bool scored            = score_round(
                std::span<const std::uint32_t>(round_lanes.data(), static_cast<std::size_t>(rows)),
                width, egress_i32(offsetof(SpecEgress, licensed), {n}), &licensed_counts);
            device.synchronize();
            const SpecEgress& out = *spec_out();
            const double seconds  = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::int32_t b = 0; b < rows; ++b) {
                const auto col          = static_cast<std::size_t>(b);
                const std::size_t row   = order[col];
                LaneState& state        = lanes[batch_lanes[row]];
                const std::int32_t count    = out.counts[col];
                const std::int32_t accepted = out.accepted[col];
                if (count < 1 || count > static_cast<std::int32_t>(extents[col]) + 1 ||
                    accepted + 1 != count ||
                    static_cast<std::uint32_t>(count) > budgets[row].generated_tokens_remaining) {
                    throw RoundFault("MTP round returned invalid row metadata");
                }
                for (std::int32_t j = 0; j < count; ++j) {
                    const TokenId token =
                        out.licensed[col * static_cast<std::size_t>(width) +
                                     static_cast<std::size_t>(j)];
                    validate_token(token);
                    spec_tokens[row * static_cast<std::size_t>(width) +
                                static_cast<std::size_t>(j)] = token;
                    state.pending_tokens[static_cast<std::size_t>(j)] = token;
                }
                if (scored) {
                    std::copy_n(host_logprobs() + col * static_cast<std::size_t>(width), width,
                                round_logprobs.begin() +
                                    static_cast<std::ptrdiff_t>(row * static_cast<std::size_t>(width)));
                }
                spec_counts[row] = count;
                for (std::uint32_t step = 0; step < drafts; ++step) {
                    state.drafts[step] =
                        out.drafts[step * static_cast<std::size_t>(rows) + col];
                }
                runtime::record_speculative_round(state.speculative, extents[col],
                                                  static_cast<std::uint32_t>(accepted));
                state.pending_offered  = extents[col];
                state.pending_produced = static_cast<std::uint32_t>(count);
                state.pending_base     = state.execution_frontier;
                state.lifecycle        = Lifecycle::Pending;
                state.pending          = PendingKind::Ordinary;
                state.timings.decode_seconds += seconds;
            }
            return runtime::BatchedGeneratedRound{
                .tokens = std::span<const TokenId>(spec_tokens.data(),
                                                   static_cast<std::size_t>(n)),
                .row_counts = std::span<const std::int32_t>(spec_counts.data(),
                                                            static_cast<std::size_t>(rows)),
                .row_stride = static_cast<std::uint32_t>(width),
                .logprobs   = scored ? std::span<const ops::LogprobRecord>(
                                         round_logprobs.data(), static_cast<std::size_t>(n))
                                     : std::span<const ops::LogprobRecord>()};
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

    // The executed id at `position` of a pending MTP row: the ledger through F, then the
    // licensed tokens.
    [[nodiscard]] static TokenId executed_id(const LaneState& state, std::uint32_t position) {
        const std::uint32_t base = state.pending_base;
        return position <= base ? state.ledger[position]
                                : state.pending_tokens[position - base - 1U];
    }

    // Commits each row's accepted prefix of the last MTP round: the GDN fold, the QSA and draft
    // layer index tails, the PLE mix history and the n-gram history; then the host frontiers.
    void resolve_mtp_batch(std::span<const std::uint32_t> batch_lanes,
                           std::span<const std::uint32_t> accepted,
                           std::span<const std::uint8_t> terminal,
                           std::span<const std::uint8_t> cancelled) {
        std::array<std::int32_t, kMaximumConcurrency> committed{};
        std::array<bool, kMaximumConcurrency> member{};
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::uint32_t lane = batch_lanes[row];
            require_lane(lane);
            const LaneState& state = lanes[lane];
            if (state.lifecycle != Lifecycle::Pending || state.pending != PendingKind::Ordinary ||
                std::find(round_lanes.begin(), round_lanes.begin() + round_rows, lane) ==
                    round_lanes.begin() + round_rows ||
                member[lane]) {
                throw std::logic_error("pending MTP batch no longer matches Program state");
            }
            if (!runtime::row_commit_is_licensed(cancelled[row] != 0, accepted[row],
                                                 state.pending_produced, terminal[row] != 0)) {
                throw RoundFault("MTP row commits an unlicensed prefix");
            }
            member[lane]    = true;
            committed[lane] = cancelled[row] != 0 ? 0 : static_cast<std::int32_t>(accepted[row]);
        }
        cudaStream_t s = device.stream;
        try {
            const auto rows  = round_rows;
            const auto width = verify_width;
            CommitIngress& in = *commit_in();
            in                = CommitIngress{};
            std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold{};
            for (std::int32_t b = 0; b < rows; ++b) {
                const auto col           = static_cast<std::size_t>(b);
                const std::uint32_t lane = round_lanes[col];
                const LaneState& state   = lanes[lane];
                const std::int32_t m     = member[lane] ? committed[lane] : 0;
                const auto F             = static_cast<std::int32_t>(state.pending_base);
                const auto l             = static_cast<std::int32_t>(lane);
                in.starts[col]           = F;
                in.ends[col]             = F + m;
                in.slots[2 * col]        = l;
                in.slots[2 * col + 1]    = l;
                in.commits[2 * lane]     = b * width;
                in.commits[2 * lane + 1] = m;
                fold[col] = ops::GdnReplayFoldRow{.linear_state_slot = l, .commit_columns = m};
                if (m > 0) {
                    const auto last = static_cast<std::uint32_t>(F + m - 1);
                    in.ngram[2 * lane]     = executed_id(state, last - 1U);
                    in.ngram[2 * lane + 1] = executed_id(state, last);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(commit_device, &in, sizeof(CommitIngress),
                                       cudaMemcpyHostToDevice, s));
            ops::gdn_replay_fold(*replay, gdn_states(),
                                 std::span<const ops::GdnReplayFoldRow>(
                                     fold.data(), static_cast<std::size_t>(rows)),
                                 s);
            const Tensor rope   = spec_i32(offsetof(SpecIngress, rope), {width * rows, 3});
            const Tensor starts = commit_i32(offsetof(CommitIngress, starts), {rows});
            const Tensor ends   = commit_i32(offsetof(CommitIngress, ends), {rows});
            const Tensor slots  = commit_i32(offsetof(CommitIngress, slots), {2, rows});
            for (int layer = 0; layer <= Text::qsa_layers; ++layer) {
                const Tensor record = index_records.slice(2, layer, 1).slice(1, 0, width * rows)
                                          .view({Text::index_rows, width, rows});
                Tensor layer_tails =
                    layer < Text::qsa_layers
                        ? tails.slice(2, layer, 1).view(
                              {ops::kQsaTailWords, static_cast<std::int32_t>(tail_slot_count)})
                        : mtp_tails;
                ops::qsa_index_carry(record, rope, starts, slots, ends, layer_tails, s);
            }
            ops::ple_mix_commit(ple_window.slice(1, 0, width * rows),
                                commit_i32(offsetof(CommitIngress, commits),
                                           {2, static_cast<std::int32_t>(max_concurrency)}),
                                ple_history, s);
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                if (!member[lane] || committed[lane] == 0) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(ngram.data) + 2 * lane,
                                           static_cast<std::byte*>(commit_device) +
                                               offsetof(CommitIngress, ngram) +
                                               2 * lane * sizeof(std::int32_t),
                                           2 * sizeof(std::int32_t), cudaMemcpyDeviceToDevice,
                                           s));
            }
            device.synchronize();
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            for (const std::uint32_t lane : batch_lanes) {
                if (lane < max_concurrency) { clear_lane(lane); }
            }
            throw;
        }
        // Drain every row before a terminal forward reuses staging. With m draws the verify
        // consumed the anchor and m-1 drafts. A stop inside the licensed prefix also consumed
        // the final accepted draft in column m.
        for (int b = 0; b < round_rows; ++b) {
            const auto lane = round_lanes[b];
            auto& state     = lanes[lane];
            const auto m    = static_cast<std::uint32_t>(committed[lane]);
            if (m) {
                append_routes(state, round_rows * verify_width, b * verify_width,
                              m + (m < state.pending_produced));
            }
        }
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::uint32_t lane = batch_lanes[row];
            LaneState& state         = lanes[lane];
            if (cancelled[row] != 0) {
                clear_lane(lane);
                continue;
            }
            const auto m = static_cast<std::uint32_t>(committed[lane]);
            state.ledger.insert(state.ledger.end(), state.pending_tokens.begin(),
                                state.pending_tokens.begin() + m);
            state.identity.append_generated(m, state.rope_delta);
            state.execution_frontier = state.pending_base + m;
            state.ledger_frontier    = state.execution_frontier + 1U;
            state.mtp_frontier       = state.execution_frontier;
            state.pending            = PendingKind::None;
            if (terminal[row] != 0) {
                complete_lane(lane);
                continue;
            }
            // The round's pages past the frontier stay mapped for the next round.
            state.lifecycle = Lifecycle::Active;
        }
    }

    // Every GDN layer's lane slots as the fold's all-layer state view.
    [[nodiscard]] LinearAttentionStateAllLayersView gdn_states() const {
        const auto slots = static_cast<std::int32_t>(max_concurrency);
        const auto d     = Text::gdn_head_dim;
        const Tensor conv0 =
            conv.slice(2, 0, 1).view({Text::conv_dim, Text::conv_state, slots});
        const Tensor recurrent0 =
            recurrent.slice(3, 0, 1).view({d, d, Text::gdn_v_heads, slots});
        return LinearAttentionStateAllLayersView{
            .conv_layer0                  = conv0,
            .recurrent_layer0             = recurrent0,
            .conv_layer_stride_bytes      = static_cast<std::int64_t>(conv0.bytes()),
            .recurrent_layer_stride_bytes = static_cast<std::int64_t>(recurrent0.bytes()),
            .spec = LinearAttentionStatePoolSpec{.layers         = Text::gdn_layers,
                                                 .conv_channels  = Text::conv_dim,
                                                 .conv_width     = Text::conv_state,
                                                 .value_heads    = Text::gdn_v_heads,
                                                 .value_head_dim = d,
                                                 .key_head_dim   = d,
                                                 .slot_count     = slots,
                                                 .conv_dtype     = DType::BF16}};
    }

    // One MTP round of `rows` staged rows (SpecIngress rows [0,rows)), the body every MTP decode
    // graph captures: verify T = K + 1 columns per row through the target, accept on the device,
    // align the draft layer on the verified columns, and propose K drafts per row.
    void mtp_round(std::int32_t rows, std::int32_t max_context, bool trace = false) {
        cudaStream_t s     = device.stream;
        const auto width   = verify_width;
        const auto n       = width * rows;
        const auto k       = static_cast<std::int32_t>(drafts);
        const auto steps   = std::max(k - 1, 1);
        const auto lanes_n = static_cast<std::int32_t>(max_concurrency);
        CUDA_CHECK(cudaMemsetAsync(hc_sync.data, 0, hc_sync.bytes(), s));
        CUDA_CHECK(cudaMemcpyAsync(spec_in_device, spec_in(), sizeof(SpecIngress),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(ngram_scratch.data, ngram.data, ngram.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
        SpanControl c;
        c.tokens      = width;
        c.rows        = rows;
        c.ids         = spec_i32(offsetof(SpecIngress, ids), {n});
        c.positions   = spec_i32(offsetof(SpecIngress, positions), {width, rows});
        c.rope        = spec_i32(offsetof(SpecIngress, rope), {n, 3});
        c.starts      = spec_i32(offsetof(SpecIngress, frontiers), {rows});
        c.lanes       = spec_i32(offsetof(SpecIngress, lanes), {rows});
        c.tail_slots  = spec_i32(offsetof(SpecIngress, tail_slots), {2, rows});
        c.segments    = spec_i32(offsetof(SpecIngress, segments), {2, lanes_n});
        c.ngram       = ngram_scratch;
        c.ple_history = ple_history;
        c.max_context = index_context(max_context);
        c.phase       = TextPhase::Verify;
        c.route       = RoutePhase::Decode;
        c.speculative = true;
        c.valid       = spec_i32(offsetof(SpecIngress, valid), {rows});
        c.conv_gather = spec_i32(offsetof(SpecIngress, conv_gather), {n});
        c.conv_slots  = spec_i32(offsetof(SpecIngress, conv_slots), {rows});
        // Each row's selector covers its T verify columns; the draft layer stays uncorrected.
        c.lora        = round_lora_mode();
        c.adapters    = spec_i32(offsetof(SpecIngress, adapters), {rows});
        const auto* configs = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(spec_in_device) + offsetof(SpecIngress, sampling));

        Tensor anchors   = spec_i32(offsetof(SpecIngress, anchors), {rows});
        Tensor lengths   = spec_i32(offsetof(SpecIngress, lengths), {rows});
        Tensor extents   = spec_i32(offsetof(SpecIngress, extents), {rows});
        Tensor budgets   = spec_i32(offsetof(SpecIngress, budgets), {rows});
        Tensor deltas    = spec_i32(offsetof(SpecIngress, rope_deltas), {rows});
        Tensor current   = spec_i32(offsetof(SpecIngress, drafts), {k, rows});
        Tensor licensed  = egress_i32(offsetof(SpecEgress, licensed), {width, rows});
        Tensor counts    = egress_i32(offsetof(SpecEgress, counts), {rows});
        Tensor accepted  = egress_i32(offsetof(SpecEgress, accepted), {rows});
        Tensor targets   = scratch_i32(SpecScratch::targets, {width, rows});
        Tensor alignment = scratch_i32(SpecScratch::alignment, {width, rows});
        Tensor next_ext  = scratch_i32(SpecScratch::extents, {rows});
        Tensor ar_pos    = scratch_i32(SpecScratch::positions, {rows, steps});
        Tensor ar_rope   = scratch_i32(SpecScratch::rope, {rows, steps});
        Tensor ar_valid  = scratch_i32(SpecScratch::valid, {rows, steps});
        Tensor step_rope = scratch_i32(SpecScratch::step_rope, {rows, 3});
        const auto draft = [&](std::int32_t step) {
            return egress_i32(offsetof(SpecEgress, drafts) +
                                  sizeof(std::int32_t) * static_cast<std::size_t>(step * rows),
                              {rows});
        };

        workspace.reset();
        // The round writes its records at the workspace tail; its own buffers stay below them.
        const auto below_records = workspace.limit(round_limit);
        SpanBuffers<Text> span   = SpanBuffers<Text>::alloc(workspace, n);
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        run_layers(c, span, hc_work, trace);
        // The verify logits stay intact below every later allocation of the round, for
        // token_logprobs once the round is done.
        const HeadBuffers<Text> head = readout(span, hc_work, 0, n);
        if (observer != nullptr && !inputs.use_cuda_graph) {
            observer->readout(0, head.hidden, head.logits);
        }
        {
            auto scope          = workspace.scope();
            Tensor flat_targets = targets.view({n});
            ops::argmax(head.logits, flat_targets, Text::token_domain, s);
            const DeviceSpan head_scratch =
                workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1));
            round_readouts[static_cast<std::size_t>(rows - 1)] = {head.logits, head_scratch};
            WorkspaceArena accept_work(head_scratch);
            ops::speculative_accept_greedy_drafts(
                targets, head.logits.view({Text::vocab_rows, width, rows}), current, extents,
                lengths, anchors, licensed, counts, accepted, Text::token_domain, configs,
                accept_work, s);
        }
        ops::mtp_prepare_next_round(c.ids.view({width, rows}), anchors, accepted, lengths, budgets,
                                    counts, deltas, alignment, next_ext, ar_pos, ar_rope, ar_valid,
                                    static_cast<std::int32_t>(capacity), s);

        // The draft layer pairs each verified position's target residual with the next token:
        // its accepted prefix and the correction are valid, the rest only scratch.
        SpanControl a = c;
        a.ids         = alignment.view({n});
        a.tail_slots  = spec_i32(offsetof(SpecIngress, mtp_slots), {2, rows});
        a.valid       = counts;
        a.speculative = false;
        a.lora        = LoraMode::Off;
        a.adapters    = Tensor{};
        Tensor selected = workspace.alloc(DType::BF16, {Text::residual, rows});
        {
            auto scope         = workspace.scope();
            Tensor residual    = workspace.alloc(DType::BF16, {Text::residual, n});
            Tensor record      = index_records.slice(2, Text::qsa_layers, 1).slice(1, 0, n);
            mtp_layer(a, span.residual, residual, hc_work, &record);
            ops::speculative_select_accepted_hidden(
                residual.view({Text::residual, width, rows}), accepted, selected, s);
            ops::qsa_index_carry(record.view({Text::index_rows, width, rows}), c.rope, c.starts,
                                 spec_i32(offsetof(SpecIngress, draft_carry), {2, rows}),
                                 lengths, mtp_tails, s);
        }
        Tensor first = draft(0);
        mtp_propose(selected, first, hc_work);
        for (std::int32_t step = 0; step + 1 < k; ++step) {
            const Tensor positions = ar_pos.slice(1, step, 1).view({rows});
            for (std::int32_t axis = 0; axis < 3; ++axis) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::int32_t*>(step_rope.data) + axis * rows,
                    ar_rope.slice(1, step, 1).data, sizeof(std::int32_t) * rows,
                    cudaMemcpyDeviceToDevice, s));
            }
            SpanControl d;
            d.tokens      = 1;
            d.rows        = rows;
            d.ids         = draft(step);
            d.positions   = positions.view({1, rows});
            d.rope        = step_rope;
            d.starts      = positions;
            d.lanes       = c.lanes;
            d.tail_slots  = spec_i32(offsetof(SpecIngress, draft_slots), {2, rows});
            d.max_context = c.max_context;
            d.valid       = ar_valid.slice(1, step, 1).view({rows}); // no KV past next extents
            d.phase       = TextPhase::Verify;
            d.route       = RoutePhase::Decode;
            {
                auto scope  = workspace.scope();
                Tensor next = workspace.alloc(DType::BF16, {Text::residual, rows});
                mtp_layer(d, selected, next, hc_work, nullptr);
                CUDA_CHECK(cudaMemcpyAsync(selected.data, next.data, next.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
            Tensor proposal = draft(step + 1);
            mtp_propose(selected, proposal, hc_work);
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_out_host.data(), spec_out_device, sizeof(SpecEgress),
                                   cudaMemcpyDeviceToHost, s));
    }

    // ---------------------------------------------------------------------------- draft layer

    // Stages draft-layer call `call`: `n` columns of `lane` at positions [first, first + n)
    // (rotary coordinates offset by `delta`), QSA tail slots (in, out), uploaded at once.
    // Rotary coordinates are position + delta, or a media prompt's MRoPE positions (`mrope`).
    void stage_mtp_call(std::int32_t call, std::int32_t n, std::uint32_t lane, std::uint32_t first,
                        std::int32_t delta, std::int32_t slot_in, std::int32_t slot_out,
                        const qwen_vl::PromptData* mrope = nullptr) {
        if (call >= mtp_io_calls(inputs) || n > kMtpBlock) {
            throw std::logic_error("Qwen4 draft-layer call exceeds its planned controls");
        }
        auto* host = static_cast<MtpCallIo*>(mtp_io_host.data()) + call;
        for (std::int32_t t = 0; t < n; ++t) {
            const auto position = static_cast<std::int32_t>(first) + t;
            host->positions[t]  = position;
            for (std::int32_t axis = 0; axis < 3; ++axis) {
                host->rope[axis * n + t] =
                    mrope != nullptr
                        ? mrope->position_axis(axis)[static_cast<std::size_t>(position)]
                        : position + delta;
            }
        }
        host->start    = static_cast<std::int32_t>(first);
        host->lane     = static_cast<std::int32_t>(lane);
        host->slots[0] = slot_in;
        host->slots[1] = slot_out;
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(mtp_io_device) +
                                       sizeof(MtpCallIo) * static_cast<std::size_t>(call),
                                   host, sizeof(MtpCallIo), cudaMemcpyHostToDevice,
                                   device.stream));
    }

    [[nodiscard]] SpanControl mtp_call_control(std::int32_t call, std::int32_t n, const Tensor& ids,
                                               std::uint32_t lane, std::int32_t max_context,
                                               TextPhase phase) {
        SpanControl c;
        c.tokens       = n;
        c.rows         = 1;
        c.ids          = ids;
        c.positions    = mtp_io_i32(call, offsetof(MtpCallIo, positions), {n, 1});
        c.rope         = mtp_io_i32(call, offsetof(MtpCallIo, rope), {n, 3});
        c.starts       = mtp_io_i32(call, offsetof(MtpCallIo, start), {1});
        c.lanes        = mtp_io_i32(call, offsetof(MtpCallIo, lane), {1});
        c.tail_slots   = mtp_io_i32(call, offsetof(MtpCallIo, slots), {2, 1});
        c.prefill_lane = static_cast<std::int32_t>(lane);
        c.max_context  = max_context;
        c.phase        = phase;
        c.route        = RoutePhase::Prefill;
        return c;
    }

    // The draft layer over a prefill span's positions: every pair (r_p, x[p+1]) with p from the
    // lane's draft frontier (one before the span, or its first position) to the span's second to
    // last position, in blocks of kMtpBlock. The span's last residual becomes the tail hidden.
    //
    // D5: a pair's next-token embedding is the Text input embedding of position p + 1, so a
    // Vision position contributes its merged embedding there, as the reference draft model reads
    // the target's multimodal input embeddings shifted by one. Every p + 1 lies in this span.
    void mtp_prefill(std::uint32_t lane, std::uint32_t begin, std::int32_t width,
                     const SpanBuffers<Text>& span, WorkspaceArena& hc_work,
                     const qwen_vl::VisionChunk& chunk) {
        cudaStream_t s          = device.stream;
        LaneState& state        = lanes[lane];
        const std::uint32_t end = begin + static_cast<std::uint32_t>(width);
        std::uint32_t first     = state.mtp_frontier;
        if (first != begin && first + 1U != begin) {
            throw std::logic_error("Qwen4 draft-layer frontier does not meet the prefill span");
        }
        const auto l             = static_cast<std::int32_t>(lane);
        const std::size_t column = sizeof(std::uint16_t) * Text::residual;
        while (first + 1U < end) {
            const auto n    = static_cast<std::int32_t>(std::min<std::uint32_t>(
                static_cast<std::uint32_t>(kMtpBlock), end - 1U - first));
            const auto call = mtp_calls++;
            stage_mtp_call(call, n, lane, first, 0, l, l,
                           state.prompt->has_media() ? &*state.prompt : nullptr);
            auto scope = workspace.scope();
            Tensor hidden;
            if (first + 1U == begin) {
                hidden = workspace.alloc(DType::BF16, {Text::residual, n});
                CUDA_CHECK(cudaMemcpyAsync(hidden.data,
                                           static_cast<const std::byte*>(tail_hidden.data) +
                                               column * lane,
                                           column, cudaMemcpyDeviceToDevice, s));
                if (n > 1) {
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(hidden.data) + column,
                                               span.residual.data,
                                               column * static_cast<std::size_t>(n - 1),
                                               cudaMemcpyDeviceToDevice, s));
                }
            } else {
                hidden = span.residual.slice(1, static_cast<std::int32_t>(first - begin), n);
            }
            const Tensor ids = io_i32(io_layout.tokens() + static_cast<std::int32_t>(first + 1U - begin),
                                      {n});
            SpanControl c = mtp_call_control(call, n, ids, lane,
                                             static_cast<std::int32_t>(first) + n,
                                             TextPhase::Prefill);
            std::tie(c.visual, c.visual_columns) = visual_scatter(chunk, first + 1U, n);
            Tensor out = workspace.alloc(DType::BF16, {Text::residual, n});
            mtp_layer(c, hidden, out, hc_work, nullptr);
            if (observer != nullptr && observer->every_position()) {
                for (std::int32_t at = 0; at < n; at += kReadoutBlock) {
                    const std::int32_t count = std::min(kReadoutBlock, n - at);
                    auto head_scope          = workspace.scope();
                    HeadBuffers<Text> head   = mtp_head(out.slice(1, at, count), hc_work);
                    observer->draft_readout(first + static_cast<std::uint32_t>(at), head.logits);
                }
            }
            first += static_cast<std::uint32_t>(n);
        }
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(tail_hidden.data) + column * lane,
                                   static_cast<const std::byte*>(span.residual.data) +
                                       column * static_cast<std::size_t>(width - 1),
                                   column, cudaMemcpyDeviceToDevice, s));
        state.mtp_frontier = end - 1U;
    }

    // The bridge at the prompt end: the draft layer pairs the last prompt position's residual
    // with the sampled token (egress[0]) and proposes K drafts by greedy steps, each pairing the
    // previous draft residual with its draft at the next position. Drafts land in the pinned
    // SpecEgress once the stream reaches them.
    void mtp_bridge(std::uint32_t lane, std::uint32_t end) {
        cudaStream_t s   = device.stream;
        LaneState& state = lanes[lane];
        if (state.mtp_frontier + 1U != end) {
            throw std::logic_error("Qwen4 draft-layer bridge is not at the prompt end");
        }
        const auto l       = static_cast<std::int32_t>(lane);
        const auto scratch = 2 * static_cast<std::int32_t>(max_concurrency) + l;
        const auto draft   = [&](std::uint32_t step) {
            return egress_i32(offsetof(SpecEgress, drafts) + sizeof(std::int32_t) * step, {1});
        };
        workspace.reset();
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        Tensor current = workspace.alloc(DType::BF16, {Text::residual, 1});
        Tensor next    = workspace.alloc(DType::BF16, {Text::residual, 1});
        std::int32_t call = mtp_calls++;
        stage_mtp_call(call, 1, lane, end - 1U, state.rope_delta, l, l);
        SpanControl c = mtp_call_control(call, 1, Tensor(egress.data, DType::I32, {1}), lane,
                                         static_cast<std::int32_t>(end), TextPhase::Verify);
        mtp_layer(c, tail_hidden.slice(1, l, 1), current, hc_work, nullptr);
        Tensor proposal = draft(0);
        mtp_propose(current, proposal, hc_work);
        // Draft step s writes position end - 1 + s; the chain stops before the context does.
        const std::uint32_t chain = std::max(1U, std::min(drafts, capacity > end ? capacity - end : 0U));
        for (std::uint32_t step = 1; step < chain; ++step) {
            call = mtp_calls++;
            stage_mtp_call(call, 1, lane, end - 1U + step, state.rope_delta,
                           step == 1 ? l : scratch, scratch);
            c = mtp_call_control(call, 1, draft(step - 1U), lane,
                                 static_cast<std::int32_t>(end + step), TextPhase::Verify);
            mtp_layer(c, current, next, hc_work, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(current.data, next.data, next.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
            proposal = draft(step);
            mtp_propose(current, proposal, hc_work);
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_out_host.data(), spec_out_device, sizeof(SpecEgress),
                                   cudaMemcpyDeviceToHost, s));
        state.mtp_frontier = end;
    }

    // The draft layer over the columns of `c`: the stem of `hidden` [residual, n] (a target
    // pre-mixer residual or a previous draft residual) with the embedding of c.ids, then one QSA
    // (KV layer qsa_layers, tails mtp_tails) and MoE layer. Writes the draft pre-mixer residual
    // `out` [residual, n]. With `record`, the indexer input is kept for a later carry.
    void mtp_layer(const SpanControl& c, const Tensor& hidden, Tensor& out,
                   WorkspaceArena& hc_work, Tensor* record) {
        cudaStream_t s       = device.stream;
        const auto& m        = model.mtp;
        const std::int32_t n = c.tokens * c.rows;
        const auto policy    = ops::LinearPolicy::A16Only;
        auto scope           = workspace.scope();
        {
            auto stem         = workspace.scope();
            Tensor embedded   = workspace.alloc(DType::BF16, {Text::hidden, n});
            Tensor normed     = workspace.alloc(DType::BF16, {Text::hidden, n});
            Tensor projected  = workspace.alloc(DType::BF16, {Text::residual, n});
            WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.mtp, 1)));
            // e = W_e N(embed(x)); u = N_8192(r); r'_s = W_h u_s + e for each stream s.
            ops::embedding(c.ids, model.token_embedding, embedded, s);
            if (c.visual_columns.data != nullptr) {
                ops::scatter(c.visual, c.visual_columns, embedded, s);
            }
            ops::rmsnorm(embedded, m.embedding_norm, kEps, true, normed, s);
            ops::linear(normed, m.embedding_projection, embedded, policy, work, s);
            ops::rmsnorm(hidden, m.hidden_norm, kEps, true, projected, s);
            Tensor streams = out.view({Text::hidden, Text::hc_streams * n});
            ops::linear(projected.view({Text::hidden, Text::hc_streams * n}),
                        m.hidden_projection, streams, policy, work, s);
            const std::size_t row = sizeof(std::uint16_t) * Text::hidden;
            for (int stream = 0; stream < Text::hc_streams; ++stream) {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<std::byte*>(projected.data) + row * stream, row * Text::hc_streams,
                    embedded.data, row, row, static_cast<std::size_t>(n),
                    cudaMemcpyDeviceToDevice, s));
            }
            ops::residual_add(projected, out, s);
        }
        Tensor x  = workspace.alloc(DType::BF16, {Text::hidden, n});
        Tensor y  = workspace.alloc(DType::BF16, {Text::hidden, n});
        Tensor w0 = workspace.alloc(DType::FP32, {Text::hc_streams, n});
        Tensor w1 = workspace.alloc(DType::FP32, {Text::hc_streams, n});
        ops::gated_residual_read(out, m.layer.attention_hc, kEps, x, w0, hc_work, hc_sync, s);
        qsa_attention(m.layer, nullptr, static_cast<std::uint32_t>(Text::qsa_layers), mtp_tails, c,
                      x, y, record);
        ops::gated_residual_combine_read(out, y, w0, m.layer.moe_hc, kEps, out, x, w1, hc_work,
                                         hc_sync, s);
        {
            auto stage = workspace.scope();
            WorkspaceArena moe_work(workspace.alloc_bytes(std::max<std::size_t>(stages.moe, 1)));
            Variant::post_mixer(x, m.layer.post_mixer, y, c.phase, moe_work, s, nullptr);
        }
        ops::gated_residual_combine(out, y, w1, out, s);
    }

    // Greedy drafts from draft residuals [residual, R]: the draft final mixer, the shared output
    // head, and the argmax over the token domain into `tokens` I32 [R].
    void mtp_propose(const Tensor& residual, Tensor& tokens, WorkspaceArena& hc_work) {
        auto scope             = workspace.scope();
        HeadBuffers<Text> head = mtp_head(residual, hc_work);
        ops::argmax(head.logits, tokens, Text::token_domain, device.stream);
    }

    // The draft head's logits of draft residuals [residual, R], in the caller's workspace scope.
    [[nodiscard]] HeadBuffers<Text> mtp_head(const Tensor& residual, WorkspaceArena& hc_work) {
        cudaStream_t s         = device.stream;
        HeadBuffers<Text> head = HeadBuffers<Text>::alloc(
            workspace, static_cast<std::int32_t>(residual.ne[1]));
        Tensor no_inject;
        ops::gated_residual_read(residual, model.mtp.final_mixer, kEps, head.hidden, no_inject,
                                 hc_work, hc_sync, s);
        auto scope = workspace.scope();
        WorkspaceArena head_work(workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1)));
        ops::linear(head.hidden, model.output_head, head.logits, ops::LinearPolicy::A16Only,
                    head_work, s);
        return head;
    }

    // Every layer of a span over the embedding of `c.ids`; span.residual holds the final
    // four-stream residual.
    void run_layers(const SpanControl& c, SpanBuffers<Text>& span, WorkspaceArena& hc_work,
                    bool trace = false) {
        cudaStream_t s    = device.stream;
        auto* counts_base = static_cast<std::uint32_t*>(route_counts.data) +
                            static_cast<std::size_t>(c.route) * Text::layers * Text::experts;
        const bool observe = c.observe && observer != nullptr;

        Tensor* w_now  = &span.w0;
        Tensor* w_next = &span.w1;
        ops::embedding(c.ids, model.token_embedding, span.y, s);
        if (c.visual_columns.data != nullptr) { ops::scatter(c.visual, c.visual_columns, span.y, s); }
        for (const auto& [rows, first] : c.visual_runs) {
            const Tensor to = span.y.slice(1, first, static_cast<std::int32_t>(rows.ne[1]));
            CUDA_CHECK(cudaMemcpyAsync(to.data, rows.data, to.bytes(), cudaMemcpyDeviceToDevice, s));
        }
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
                std::uint32_t* counts = counts_base + static_cast<std::size_t>(layer) * Text::experts;
                auto* ids             = trace ? static_cast<std::int32_t*>(route_staging->data()) +
                                        layer * c.tokens * c.rows * Text::experts_per_token
                                              : nullptr;
                if (!model.lora) {
                    Variant::post_mixer(span.x, post_mixer(layer), span.y, c.phase, moe_work, s,
                                        counts, ids);
                } else {
                    lora_leaf(
                        c, moe_work,
                        [&] {
                            Variant::post_mixer(span.x, post_mixer(layer), span.y, c.phase,
                                                moe_work, s, counts, ids);
                        },
                        [&] {
                            const LoraSharedExpertWeights& lora = lora_shared_expert(layer);
                            Variant::post_mixer_lora(
                                span.x, post_mixer(layer),
                                lora_group(c, {&lora.gate, &lora.up, &lora.down},
                                           {Text::expert_width, Text::expert_width, Text::hidden},
                                           {Text::hidden, Text::hidden, Text::expert_width}),
                                c.adapters, span.y, c.phase, moe_work, s, counts, ids);
                        });
                }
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

    // `rope`, when given, holds the span's axis-major [3, W] MRoPE coordinates (a decision span);
    // otherwise they come from the lane's prompt.
    void stage_io(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t begin,
                  std::span<const std::int32_t> rope = {}) {
        const auto width = static_cast<std::int32_t>(tokens.size());
        auto* host       = static_cast<std::int32_t*>(io_host.data());
        if (!rope.empty() && rope.size() != 3U * tokens.size()) {
            throw std::logic_error("Qwen4 span MRoPE coordinates do not match its width");
        }
        // A media prompt's MRoPE coordinates come from its prepared positions; Text has T = H = W
        // equal to the position.
        const PreparedPrompt* prompt =
            lanes[lane].prompt && lanes[lane].prompt->has_media() ? &*lanes[lane].prompt : nullptr;
        // The previous span's copy has completed: every span ends on a host synchronization.
        for (std::int32_t t = 0; t < width; ++t) {
            const auto position = static_cast<std::int32_t>(begin) + t;
            host[io_layout.tokens() + t]    = tokens[static_cast<std::size_t>(t)];
            host[io_layout.positions() + t] = position;
            for (int axis = 0; axis < 3; ++axis) {
                host[io_layout.rope() + axis * width + t] =
                    !rope.empty() ? rope[static_cast<std::size_t>(axis * width + t)]
                    : prompt != nullptr
                        ? prompt->position_axis(axis)[static_cast<std::size_t>(position)]
                        : position;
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
        controls[7]            = adapter_slot(lanes[lane].adapter);
        CUDA_CHECK(cudaMemcpyAsync(io.data, host, io.bytes(), cudaMemcpyHostToDevice,
                                   device.stream));
        CUDA_CHECK(cudaMemcpyAsync(sampling_device + lane, &lanes[lane].sampling,
                                   sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice,
                                   device.stream));
    }

    // ------------------------------------------------------------------------ decode frame

    // Column `column` of a round of `rows` rows: lane `lane` decodes `token` at `frontier`, at
    // rotary coordinate frontier + `rope_delta` on every axis (a media prompt's MRoPE offset).
    void stage_decode_row(std::int32_t column, std::int32_t rows, std::uint32_t lane,
                          TokenId token, std::uint32_t frontier, std::int32_t rope_delta,
                          const ops::SamplingConfig& sampling_config, std::int32_t slot) {
        const auto c        = static_cast<std::size_t>(column);
        const auto position = static_cast<std::int32_t>(frontier);
        const auto l        = static_cast<std::int32_t>(lane);
        ingress->tokens[c]    = token;
        ingress->positions[c] = position;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            ingress->rope[axis * static_cast<std::size_t>(rows) + c] = position + rope_delta;
        }
        ingress->lanes[c]              = l;
        ingress->tail_slots[2 * c]     = l;
        ingress->tail_slots[2 * c + 1] = l;
        ingress->logical[c]            = position + 1;
        ingress->adapters[c]           = slot;
        ingress->sampling[c]           = sampling_config;
    }

    // The LoRA mode of a decode or MTP round: both sides while a decode graph of an Engine with a
    // pool is captured; otherwise the corrected leaves exactly when a staged row selects an
    // adapter, so a round of base rows runs the base leaves and pays no selector cost.
    [[nodiscard]] LoraMode round_lora_mode() const noexcept {
        if (!model.lora) { return LoraMode::Off; }
        if (capturing != nullptr) { return LoraMode::Switched; }
        return round_adapters ? LoraMode::On : LoraMode::Off;
    }

    // One LoRA leaf call: the base leaf under Off, the corrected leaf under On, and both under
    // Switched, as the off and on sides of the capturing definition's switch. A corrected or
    // switched side runs in its own scope of `work`, so either side starts at the same offset and
    // the leaf's scratch is released before the mixer's next Op.
    template <class Base, class Corrected>
    void lora_leaf(const SpanControl& c, WorkspaceArena& work, Base&& base, Corrected&& corrected) {
        switch (c.lora) {
        case LoraMode::Off:
            base();
            return;
        case LoraMode::On: {
            auto scope = work.scope();
            corrected();
            return;
        }
        case LoraMode::Switched:
            capturing->capture_switched(false, [&] {
                auto scope = work.scope();
                base();
            });
            capturing->capture_switched(true, [&] {
                auto scope = work.scope();
                corrected();
            });
            return;
        }
    }

    // The banked sites of one LoRA leaf call, site i with rows[i] outputs over columns[i] inputs. A
    // prefill span's occupant is fixed while its lane executes, so the call evaluates only the
    // sites that adapter trained at its own rank. A decode or verify round's selectors are
    // device-resident and its graph replays across occupants, so it evaluates the bank profile at
    // the bank rank; an untrained site of a slot holds zeros there.
    [[nodiscard]] ops::LoraGroup
    lora_group(const SpanControl& c, std::initializer_list<const runtime::lora::SiteWeights*> sites,
               std::initializer_list<std::int32_t> rows,
               std::initializer_list<std::int32_t> columns) const {
        const auto& bank = *model.lora;
        ops::LoraGroup group;
        group.rank          = c.occupant != nullptr ? c.occupant->rank : bank.rank;
        group.stored_rank   = bank.rank;
        group.adapter_count = static_cast<std::int32_t>(bank.slots);
        group.site_count    = static_cast<std::int32_t>(sites.size());
        bool any            = false;
        auto row            = rows.begin();
        auto column         = columns.begin();
        std::size_t index   = 0;
        for (const runtime::lora::SiteWeights* site : sites) {
            if (site->present() &&
                (c.occupant == nullptr || c.occupant->inventory.groups.at(site->group))) {
                group.sites[index] = ops::LoraSite{.a                = site->a.data,
                                                   .b                = site->b.data,
                                                   .n                = *row,
                                                   .k                = *column,
                                                   .a_adapter_stride = site->a_adapter_stride,
                                                   .b_adapter_stride = site->b_adapter_stride};
                any                = true;
            }
            ++row;
            ++column;
            ++index;
        }
        if (!any) { group.site_count = 0; }
        return group;
    }

    [[nodiscard]] const LoraSharedExpertWeights& lora_shared_expert(int layer) const {
        return is_qsa(layer)
                   ? model.lora->qsa_layers[static_cast<std::size_t>(layer / 4)].shared_expert
                   : model.lora->gdn_layers[static_cast<std::size_t>(gdn_index(layer))]
                         .shared_expert;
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
    // released afterwards and a request rebinds its row on admission. Records what each executable
    // took in the staging for later Programs. A failed CUDA call throws, so the Program is not
    // built, rather than aborting the process.
    void prepare_decode_graphs() {
        const CudaErrorScope throwing;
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
            if (drafts != 0) {
                CUDA_CHECK(cudaMemsetAsync(mtp_tails.data, 0, mtp_tails.bytes(), s));
                stage_representative_round(frontier >= drafts ? frontier - drafts : 0U,
                                           static_cast<std::int32_t>(batch));
                return;
            }
            *ingress = DecodeIngress{};
            for (std::uint32_t row = 0; row < batch; ++row) {
                stage_decode_row(static_cast<std::int32_t>(row), static_cast<std::int32_t>(batch),
                                 row, 0, frontier, 0, ops::SamplingConfig{}, -1);
            }
            stage_decode_segments(static_cast<std::int32_t>(batch));
        };
        // An MTP profile is keyed by the last verify position, F + K; the representative rounds
        // stage the frontier the key stands for.
        const auto round = [&](std::int32_t rows, std::int32_t context) {
            if (drafts != 0) {
                mtp_round(rows, context);
            } else {
                decode_round(rows, context);
            }
        };

        // One eager round materializes code and library state before capture.
        round_adapters = false;
        prepare(decode_profiles.front().min, 1);
        round(1, static_cast<std::int32_t>(decode_profiles.front().max) + 1);
        device.synchronize();

        plan_graph_profiles();
        for (DecodeGraphProfile& profile : graphs.profiles) {
            // With a pool, every LoRA leaf is captured twice, as the off and on sides of the
            // definition's switch (round_lora_mode).
            capture_round(profile.definition, static_cast<std::int32_t>(profile.batch_size),
                          static_cast<std::int32_t>(profile.max_execution_frontier) + 1, false);
        }
        staging.graph_bytes = instantiate_graph_family(graphs, "Qwen4 decode", device, prepare);
        device.synchronize();
        std::size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        graph_observed_bytes = free_before > free_after ? free_before - free_after : 0;

        // Representative rounds leave no telemetry or lane state behind.
        CUDA_CHECK(cudaMemsetAsync(route_counts.data, 0, route_counts.bytes(), s));
        *ingress = DecodeIngress{};
        if (drafts != 0) { *spec_in() = SpecIngress{}; }
        device.synchronize();
    }

    // One profile per exact batch size and planned context profile, batch-major; one executable
    // serves each batch size and topology class.
    void plan_graph_profiles() {
        graphs.profiles.reserve(decode_profiles.size() * max_concurrency);
        for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
            for (const GraphExecutionProfile planned : decode_profiles) {
                graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = graphs.profiles.back();
                profile.batch_size             = batch;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class = planned.topology_class * max_concurrency + (batch - 1U);
            }
        }
        graph_eager.assign(graphs.profiles.size(), false);
    }

    // Plans every profile without capturing one and sets aside, best effort, what each
    // topology's executable took at the startup capture until its first profile is captured
    // (GraphCapture::Deferred). Observed bytes are then the memory still set aside plus what each
    // instantiation and upload took. The context outlived the startup Program, so the warm round
    // and the smoke replays of prepare_decode_graphs have nothing left to load or prove.
    void plan_deferred_graphs() {
        plan_graph_profiles();
        graph_classes.clear();
        for (const DecodeGraphProfile& profile : graphs.profiles) {
            if (std::find(graph_classes.begin(), graph_classes.end(), profile.topology_class) ==
                graph_classes.end()) {
                graph_classes.push_back(profile.topology_class);
            }
        }
        if (staging.graph_bytes.size() != graph_classes.size()) {
            throw std::logic_error("deferred Qwen4 graphs need the startup capture's sizes");
        }
        graphs.topologies.reserve(graph_classes.size());
        graph_reservation    = GraphMemoryReservation(device.device, staging.graph_bytes);
        graph_observed_bytes = graph_reservation.held_bytes();
    }

    // The reservation index of `topology_class`.
    [[nodiscard]] std::size_t graph_topology(std::uint32_t topology_class) const {
        return static_cast<std::size_t>(
            std::find(graph_classes.begin(), graph_classes.end(), topology_class) -
            graph_classes.begin());
    }

    [[nodiscard]] static std::size_t free_device_memory() {
        std::size_t available = 0;
        std::size_t total     = 0;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        return available;
    }

    // Captures profile `index` of a Deferred Program, between rounds or at a round's launch,
    // and instantiates its topology's executable from it when it is the topology's first; a
    // later profile of the topology installs through an update at its launch, as every profile
    // change does. A failed CUDA call throws here rather than aborting. When the context still
    // works, the failure captures nothing and marks the profile eager until the next Program:
    // its rounds then run the same body eagerly over the same context profile. The topology's
    // memory goes back to the driver once no profile that could still instantiate it remains.
    // After a sticky fault the error propagates and fails the Engine.
    void capture_deferred(std::size_t index) {
        DecodeGraphProfile& profile = graphs.profiles[index];
        const auto instantiated     = [&] {
            return std::any_of(graphs.topologies.begin(), graphs.topologies.end(),
                                   [&](const DecodeGraphTopology& topology) {
                                   return topology.topology_class == profile.topology_class;
                               });
        };
        try {
            const CudaErrorScope throwing;
            capture_round(profile.definition, static_cast<std::int32_t>(profile.batch_size),
                          static_cast<std::int32_t>(profile.max_execution_frontier) + 1, false);
            if (!instantiated()) {
                // Hand the executable's share back to the driver right before it is instantiated,
                // with nothing in between, and count the share as freed in what it took.
                const std::size_t free_before = free_device_memory();
                const std::size_t released =
                    graph_reservation.release(graph_topology(profile.topology_class));
                DecodeGraphExecutable executable;
                executable.instantiate(profile.definition);
                // Instantiation enables every node; the switch starts off.
                if (!profile.definition.switch_nodes().empty()) {
                    executable.set_switch(profile.definition.switch_nodes(), false);
                }
                executable.upload(device.stream);
                const std::size_t free_after  = free_device_memory();
                DecodeGraphTopology& topology = graphs.topologies.emplace_back();
                topology.topology_class       = profile.topology_class;
                topology.executable           = std::move(executable);
                topology.installed_profile    = index;
                topology.instantiated_profile = index;
                topology.switch_on            = false;
                graph_instantiated_bytes +=
                    free_before + released > free_after ? free_before + released - free_after : 0;
            }
        } catch (const std::exception&) {
            profile.definition.reset();
            graph_eager[index] = true;
            bool candidate     = false; // an uncaptured profile that could still instantiate it
            for (std::size_t other = 0; other < graphs.profiles.size(); ++other) {
                candidate = candidate ||
                            (graphs.profiles[other].topology_class == profile.topology_class &&
                             !graph_eager[other] && !graphs.profiles[other].definition.ready());
            }
            if (!instantiated() && !candidate) {
                (void)graph_reservation.release(graph_topology(profile.topology_class));
            }
            graph_observed_bytes = graph_reservation.held_bytes() + graph_instantiated_bytes;
            if (!cuda_context_usable(device.stream)) { throw; }
        }
        graph_observed_bytes = graph_reservation.held_bytes() + graph_instantiated_bytes;
    }

    // A representative MTP frame: `rows` lanes [0,rows) at `frontier` offering every draft.
    void stage_representative_round(std::uint32_t frontier, std::int32_t rows) {
        SpecIngress& in     = *spec_in();
        in                  = SpecIngress{};
        const auto width    = verify_width;
        const auto n        = width * rows;
        const auto lanes_n  = static_cast<std::int32_t>(max_concurrency);
        for (std::int32_t b = 0; b < rows; ++b) {
            const auto col      = static_cast<std::size_t>(b);
            in.frontiers[col]   = static_cast<std::int32_t>(frontier);
            in.lengths[col]     = static_cast<std::int32_t>(frontier);
            in.extents[col]     = static_cast<std::int32_t>(drafts);
            in.valid[col]       = width;
            in.lanes[col]       = b;
            in.budgets[col]     = width + 1;
            in.conv_slots[col]  = b * width;
            for (std::int32_t j = 0; j < width; ++j) {
                const auto column    = static_cast<std::size_t>(b * width + j);
                const auto position  = static_cast<std::int32_t>(frontier) + j;
                in.positions[column] = position;
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    in.rope[axis * static_cast<std::size_t>(n) + column] = position;
                }
                in.conv_gather[column] = b;
            }
            in.tail_slots[2 * col]      = b;
            in.tail_slots[2 * col + 1]  = lanes_n + b;
            in.mtp_slots[2 * col]       = b;
            in.mtp_slots[2 * col + 1]   = lanes_n + b;
            in.draft_carry[2 * col]     = b;
            in.draft_carry[2 * col + 1] = 2 * lanes_n + b;
            in.draft_slots[2 * col]     = 2 * lanes_n + b;
            in.draft_slots[2 * col + 1] = 2 * lanes_n + b;
            in.adapters[col]            = -1;
        }
        for (std::int32_t lane = 0; lane < lanes_n; ++lane) {
            const bool active                                = lane < rows;
            in.segments[2 * static_cast<std::size_t>(lane)]     = std::min(lane, rows) * width;
            in.segments[2 * static_cast<std::size_t>(lane) + 1] = active ? width : 0;
        }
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
        Tensor layer_tails = tails.slice(2, index, 1).view(
            {ops::kQsaTailWords, static_cast<std::int32_t>(tail_slot_count)});
        Tensor record;
        if (c.speculative) {
            record = index_records.slice(2, index, 1)
                         .view({Text::index_rows, static_cast<std::int32_t>(index_records.ne[1])})
                         .slice(1, 0, c.tokens * c.rows);
        }
        qsa_attention(model.qsa_layers[static_cast<std::size_t>(index)],
                      model.lora ? &model.lora->qsa_layers[static_cast<std::size_t>(index)]
                                 : nullptr,
                      static_cast<std::uint32_t>(index), layer_tails, c, span.x, span.y,
                      c.speculative ? &record : nullptr);
    }

    // y = QSA(x) on KV layer `kv_layer` with the index tails `layer_tails`; with `record`, the
    // indexer input [index_rows, T*B] is kept for a later qsa_index_carry. `lora` holds the
    // layer's banked sites, applied as c.lora selects; null (the draft layer) runs uncorrected.
    void qsa_attention(const typename Model::QsaLayer& w, const LoraQsaLayerWeights* lora,
                       std::uint32_t kv_layer, Tensor& layer_tails, const SpanControl& c,
                       const Tensor& x, Tensor& y, Tensor* record) {
        cudaStream_t s       = device.stream;
        const std::int32_t t = c.tokens;
        const std::int32_t r = c.rows;
        const std::int32_t n = t * r;
        auto scope           = workspace.scope();
        QsaBuffers<Text> b   = QsaBuffers<Text>::alloc(workspace, n);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.qsa, 1)));

        if (lora == nullptr) {
            Variant::qsa_projection(x, w.projection, b.query, b.gate, b.key, b.value, b.index,
                                    c.phase, work, s);
        } else {
            lora_leaf(
                c, work,
                [&] {
                    Variant::qsa_projection(x, w.projection, b.query, b.gate, b.key, b.value,
                                            b.index, c.phase, work, s);
                },
                [&] {
                    Variant::qsa_projection_lora(
                        x, w.projection,
                        lora_group(c, {&lora->query, &lora->gate, &lora->key, &lora->value},
                                   {Text::query_size, Text::query_size, Text::kv_size,
                                    Text::kv_size},
                                   {Text::hidden, Text::hidden, Text::hidden, Text::hidden}),
                        c.adapters, b.query, b.gate, b.key, b.value, b.index, c.phase, work, s);
                });
        }
        if (record != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(record->data, b.index.data, b.index.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }
        Tensor q  = b.query.view({Text::head_dim, Text::q_heads, n});
        Tensor k  = b.key.view({Text::head_dim, Text::kv_heads, n});
        Tensor qn = b.query_normed.view({Text::head_dim, Text::q_heads, n});
        Tensor kn = b.key_normed.view({Text::head_dim, Text::kv_heads, n});
        ops::rmsnorm(q, w.query_norm, kEps, true, qn, s);
        ops::rmsnorm(k, w.key_norm, kEps, true, kn, s);
        ops::rope(c.rope, Text::rotary_dim, Text::rope_theta, ops::RopeFrequency::ReciprocalPower,
                  qn, kn, s);

        if (c.branch_segments.data != nullptr) {
            // A packed decision pass: every segment continues the lane's index tail and cache rows
            // [0, branch_prefix) read-only, its own index keys and K/V kept local to the call.
            const Tensor tail = layer_tails.slice(1, c.prefill_lane, 1).view({ops::kQsaTailWords});
            Tensor local_keys  = workspace.alloc(DType::BF16, {Text::index_dim, n}, 256);
            Tensor index_query = b.index_query.view({Text::index_q_heads * Text::index_dim, n});
            ops::qsa_index_prepare_segmented(b.index, c.rope, w.index_query_norm, w.index_key_norm,
                                             c.branch_segments, c.branch_prefix, tail, local_keys,
                                             index_query, s);
            ops::qsa_index_select_segmented(index_query, index_keys[kv_layer],
                                            kv->pool().block_tables(), c.lanes, c.branch_segments,
                                            c.branch_prefix, local_keys, c.max_context, b.ids,
                                            b.counts, work, s);
            Tensor attention = b.attention.view({Text::head_dim, Text::q_heads, n});
            ops::sparse_gqa_attention_segmented(
                qn, b.gate.view({Text::head_dim, Text::q_heads, n}), kn,
                b.value.view({Text::head_dim, Text::kv_heads, n}), c.branch_segments, c.lanes,
                c.branch_prefix, b.ids, b.counts, Variant::attention_scale,
                kv->batch_layer_view(kv_layer), work, attention, s);
        } else {
            const ops::QsaIndexBatch batch{.keys   = index_keys[kv_layer],
                                           .tables = kv->pool().block_tables(),
                                           .rows   = c.lanes,
                                           .starts = c.starts};
            Tensor index_query = b.index_query.view({Text::index_q_heads * Text::index_dim, t, r});
            ops::qsa_index_prepare(b.index.view({Text::index_rows, t, r}), c.rope,
                                   w.index_query_norm, w.index_key_norm, batch, c.tail_slots,
                                   layer_tails, index_query, s);
            Tensor ids    = b.ids.view({ops::kSparseGqaMaximumGroups, t, r});
            Tensor counts = b.counts.view({t, r});
            ops::qsa_index_select(index_query, batch, c.max_context, ids, counts, work, s);
            Tensor attention = b.attention.view({Text::head_dim, Text::q_heads, t, r});
            ops::sparse_gqa_attention(qn.view({Text::head_dim, Text::q_heads, t, r}),
                                      b.gate.view({Text::head_dim, Text::q_heads, t, r}),
                                      kn.view({Text::head_dim, Text::kv_heads, t, r}),
                                      b.value.view({Text::head_dim, Text::kv_heads, t, r}),
                                      c.positions, c.valid, c.lanes, ids, counts,
                                      Variant::attention_scale, kv->batch_layer_view(kv_layer),
                                      work, attention, s);
        }
        if (lora == nullptr) {
            Variant::attention_output_projection(b.attention, w.output, y, c.phase, work, s);
            return;
        }
        lora_leaf(
            c, work,
            [&] { Variant::attention_output_projection(b.attention, w.output, y, c.phase, work, s); },
            [&] {
                Variant::attention_output_projection_lora(
                    b.attention, w.output,
                    lora_group(c, {&lora->output}, {Text::hidden}, {Text::query_size}), c.adapters, y,
                    c.phase, work, s);
            });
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

        const LoraGdnLayerWeights* lora =
            model.lora ? &model.lora->gdn_layers[static_cast<std::size_t>(index)] : nullptr;
        if (lora == nullptr) {
            Variant::gdn_input_projection(span.x, w.projection, b.qkv, b.z, b.g, b.beta, c.phase,
                                          work, s);
        } else {
            lora_leaf(
                c, work,
                [&] {
                    Variant::gdn_input_projection(span.x, w.projection, b.qkv, b.z, b.g, b.beta,
                                                  c.phase, work, s);
                },
                [&] {
                    Variant::gdn_input_projection_lora(
                        span.x, w.projection,
                        lora_group(c, {&lora->query_key_value, &lora->z},
                                   {Text::conv_dim, Text::value_dim}, {Text::hidden, Text::hidden}),
                        lora_group(c, {&lora->a, &lora->b}, {Text::gdn_v_heads, Text::gdn_v_heads},
                                   {Text::hidden, Text::hidden}),
                        c.adapters, b.qkv, b.z, b.g, b.beta, c.phase, work, s);
                });
        }
        if (c.branch_segments.data != nullptr) {
            // A packed decision pass: every segment restarts from the lane's window, unchanged.
            const Tensor window = conv_layer.slice(2, c.prefill_lane, 1).view(
                {Text::conv_dim, Text::conv_state});
            ops::causal_conv1d_silu_segmented(b.qkv, w.convolution, window, c.branch_segments,
                                              b.convolved, s);
        } else if (c.prefill_lane >= 0) {
            Tensor state = conv_layer.slice(2, c.prefill_lane, 1).view(
                {Text::conv_dim, Text::conv_state});
            ops::causal_conv1d_silu(b.qkv, w.convolution, state, state, b.convolved, s);
        } else if (c.speculative) {
            // The raw inputs are the fold's convolution record. Each row convolves from a copy
            // of its lane's window into its own T scratch windows; the lane's window stays.
            const GdnReplayRecordLayer records = replay->layer(index, c.rows);
            CUDA_CHECK(cudaMemcpyAsync(records.conv.data, b.qkv.data, b.qkv.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
            Tensor windows = workspace.alloc(DType::BF16, {Text::conv_dim, Text::conv_state, n});
            Tensor flat    = windows.view({Text::conv_dim * Text::conv_state, n});
            ops::gather_bf16_columns(conv_layer.view({Text::conv_dim * Text::conv_state, slots}),
                                     c.conv_gather, flat, s);
            Tensor out = b.convolved.view({Text::conv_dim, c.tokens, c.rows});
            ops::causal_conv1d_silu_snapshot(b.qkv.view({Text::conv_dim, c.tokens, c.rows}),
                                             w.convolution, windows, c.valid, c.conv_slots,
                                             c.conv_slots, out, s);
        } else {
            Tensor out = b.convolved.view({Text::conv_dim, c.tokens, c.rows});
            ops::causal_conv1d_silu_snapshot(b.qkv.view({Text::conv_dim, c.tokens, c.rows}),
                                             w.convolution, conv_layer, Tensor{}, c.lanes,
                                             c.lanes, out, s);
        }
        ops::extract_bf16_columns(b.convolved, 0, b.query, s);
        ops::extract_bf16_columns(b.convolved, Text::key_dim, b.key, s);
        ops::extract_bf16_columns(b.convolved, 2 * Text::key_dim, b.value, s);
        if (c.branch_segments.data != nullptr) {
            const Tensor state = recurrent_layer.slice(3, c.prefill_lane, 1).view(
                {d, d, Text::gdn_v_heads});
            Tensor core = b.core.view({d, Text::gdn_v_heads, n});
            ops::gated_delta_net_segmented(b.query.view({d, Text::gdn_qk_heads, n}),
                                           b.key.view({d, Text::gdn_qk_heads, n}),
                                           b.value.view({d, Text::gdn_v_heads, n}), b.g, b.beta,
                                           Variant::gdn_scale, /*normalize_qk=*/true, work, state,
                                           c.branch_segments, core, s);
        } else if (c.prefill_lane >= 0) {
            Tensor state = recurrent_layer.slice(3, c.prefill_lane, 1).view(
                {d, d, Text::gdn_v_heads});
            Tensor core = b.core.view({d, Text::gdn_v_heads, n});
            ops::gated_delta_net(b.query.view({d, Text::gdn_qk_heads, n}),
                                 b.key.view({d, Text::gdn_qk_heads, n}),
                                 b.value.view({d, Text::gdn_v_heads, n}), b.g, b.beta,
                                 Variant::gdn_scale, /*normalize_qk=*/true, work, state, core, s);
        } else if (c.speculative) {
            const std::int32_t t               = c.tokens;
            const std::int32_t r               = c.rows;
            const GdnReplayRecordLayer records = replay->layer(index, r);
            Tensor key_record                  = records.key;
            Tensor value_record                = records.value;
            Tensor gate_record                 = records.gate;
            Tensor core                        = b.core.view({d, Text::gdn_v_heads, t, r});
            ops::gated_delta_net_replay_record(
                b.query.view({d, Text::gdn_qk_heads, t, r}), b.key.view({d, Text::gdn_qk_heads, t, r}),
                b.value.view({d, Text::gdn_v_heads, t, r}), b.g.view({Text::gdn_v_heads, t, r}),
                b.beta.view({Text::gdn_v_heads, t, r}), Variant::gdn_scale, recurrent_layer, c.valid,
                c.lanes, key_record, value_record, gate_record, core, s);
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
        if (lora == nullptr) {
            Variant::gdn_output_projection(b.normed, w.output, span.y, c.phase, work, s);
            return;
        }
        lora_leaf(
            c, work,
            [&] { Variant::gdn_output_projection(b.normed, w.output, span.y, c.phase, work, s); },
            [&] {
                Variant::gdn_output_projection_lora(
                    b.normed, w.output,
                    lora_group(c, {&lora->output}, {Text::hidden}, {Text::value_dim}), c.adapters,
                    span.y, c.phase, work, s);
            });
    }

    // r += PLE(r, ids) before layer 1's attention read.
    void ple(const SpanControl& c, SpanBuffers<Text>& span) {
        cudaStream_t s     = device.stream;
        const auto width   = static_cast<std::int32_t>(span.x.ne[1]);
        auto scope         = workspace.scope();
        PleBuffers<Text> b = PleBuffers<Text>::alloc(workspace, width);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.ple, 1)));

        const bool branches = c.branch_segments.data != nullptr;
        if (branches) {
            // A packed decision pass: every segment restarts from the lane's n-gram and mix
            // histories, which stay unchanged.
            ops::ngram_hash_segmented(c.ids, c.branch_segments, c.ngram.view({2}), ngram_params,
                                      b.rows, s);
        } else {
            Tensor history = c.ngram;
            ops::ngram_hash(c.ids, c.segments, history, ngram_params, b.rows, s);
        }
        ops::ple_lookup(model.ple.table, b.rows, b.embedding, s);
        ops::linear(b.embedding, model.ple.key_projection, b.key, ops::LinearPolicy::A16Only, work,
                    s);
        ops::linear(b.embedding, model.ple.value_projection, b.value, ops::LinearPolicy::A16Only,
                    work, s);
        if (branches) {
            Tensor normalized = workspace.alloc(DType::BF16, {Text::residual, width});
            ops::ple_mix_window(span.residual, b.key, b.value, model.ple.mix, c.branch_segments,
                                c.ple_history.view({Text::residual, Text::ple_history}),
                                normalized, work, s);
            return;
        }
        if (c.speculative) {
            Tensor normalized = ple_window.slice(1, 0, width);
            ops::ple_mix_window(span.residual, b.key, b.value, model.ple.mix, c.segments,
                                c.ple_history, normalized, work, s);
            return;
        }
        Tensor mix_history = c.ple_history;
        ops::ple_mix(span.residual, b.key, b.value, model.ple.mix, c.segments, mix_history, work,
                     s);
    }
};

} // namespace detail
} // namespace ninfer::targets::qwen4

#include "targets/qwen4/impl/runtime/decision_impl.h"
