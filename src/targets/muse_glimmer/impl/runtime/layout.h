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
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/types.h"
#include "runtime/contract/kv_codec.h"
#include <ninfer/targets/muse_glimmer/startup_features.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
};

// Decode-round ingress, one pinned host copy and one device mirror at a fixed address (the
// address a captured decode graph reads). Rows are compact batch rows.
struct DecodeIngress {
    std::array<std::int32_t, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    std::array<std::int32_t, kMaximumConcurrency> selectors{};
    // Ring commit counts of a W = 1 round: all one.
    std::array<std::int32_t, kMaximumConcurrency> commit_counts{};
    std::array<std::int32_t, kMaximumConcurrency> logical_positions{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
};

// Prefill ingress (I32): tokens [chunk], positions [chunk], then the selector and the ring commit
// count of the chunk.
[[nodiscard]] inline std::int32_t prefill_io_ints(std::uint32_t prefill_chunk) noexcept {
    return static_cast<std::int32_t>(2U * prefill_chunk + 2U);
}

template <class Text>
struct PersistentLayout {
    CyclicKVCacheLayout rings;
    PagedKVPoolLayout pool;
    TensorRegion token_counts;   // I32 [vocab_rows, lanes]
    TensorRegion prefill_io;     // I32 [prefill_io_ints]
    LayoutRegion decode_ingress; // DecodeIngress
    // ops::LogprobRecord [lanes]: the scores of a round's readout columns.
    LayoutRegion logprob_records;
    std::size_t bytes = 0;
};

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

template <class Text>
[[nodiscard]] PersistentLayout<Text> plan_persistent(const PlanInputs& inputs,
                                                     std::uint32_t page_groups) {
    using Geometry = LaneStateGeometry<Text>;
    LayoutBuilder builder;
    PersistentLayout<Text> layout;
    const auto lanes    = static_cast<std::int32_t>(inputs.max_concurrency);
    layout.rings        = plan_cyclic_kv_cache(builder, Text::sliding_layers, Geometry::ring_rows,
                                               Text::kv_heads, Text::head_dim, lanes);
    layout.pool         = plan_paged_kv_pool(builder, global_pool_spec<Text>(inputs, page_groups));
    layout.token_counts = builder.add_tensor(DType::I32, {Text::vocab_rows, lanes}, 256,
                                             "muse glimmer sampling token counts");
    layout.prefill_io = builder.add_tensor(DType::I32, {prefill_io_ints(inputs.prefill_chunk)}, 256,
                                           "muse glimmer prefill ingress");
    layout.decode_ingress = builder.add(sizeof(DecodeIngress), 256, "muse glimmer decode ingress");
    layout.logprob_records =
        builder.add(sizeof(ops::LogprobRecord) * static_cast<std::size_t>(lanes), 256,
                    "muse glimmer round log probability records");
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
struct RoundReadout {
    Tensor logits;
    Tensor tokens;
    std::size_t reserved = 0;
};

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
    return std::max(
        {ops::causal_swa_workspace_capacity_bytes(batch, min_width, max_width),
         ops::gqa_attention_workspace_capacity_bytes(Text::query_heads, inputs.codec.dtype,
                                                     global_envelope(inputs.capacity), batch,
                                                     min_width, max_width),
         ops::sampling_workspace_capacity_bytes(Text::vocab_rows, readout, readout, kCandidates),
         logprobs});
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

template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    const auto chunk   = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto lanes   = static_cast<std::int32_t>(inputs.max_concurrency);
    std::size_t decode = 0;
    for (std::int32_t batch = 1; batch <= lanes; ++batch) {
        decode = std::max(decode, span_workspace_bytes<Variant>(inputs, 1, 1, batch, batch));
    }
    return std::max(span_workspace_bytes<Variant>(inputs, 1, chunk, 1, 1), decode);
}

} // namespace ninfer::targets::muse_glimmer::detail
