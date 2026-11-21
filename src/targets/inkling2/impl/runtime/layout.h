#pragma once

// Inkling2 family physical layouts: per-lane fixed state, the shared global-visit KV pool, the
// startup-fixed I/O region and the per-span workspace. One function per region serves both the
// planner (dry run) and the Program (binding), so the planned bytes are the bound bytes.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/loop_message_blend.h"
#include "ninfer/ops/relative_attention.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"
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
inline constexpr std::int32_t kKvQuantGroup        = 64;

// Startup KV codec of the global visits (the sliding rings are always BF16).
struct KvCodec {
    KvCacheStorage storage   = KvCacheStorage::BFloat16;
    DType dtype              = DType::BF16;
    std::int32_t quant_group = 0;
    bool packed_v = false, rotate_k = false, rotate_v = false, packed_k = false, e8_root = false;

    [[nodiscard]] bool quantized() const noexcept { return dtype == DType::I8; }
};

[[nodiscard]] inline KvCodec kv_codec(KvCacheStorage storage) {
    KvCodec codec{.storage = storage};
    if (storage == KvCacheStorage::BFloat16) { return codec; }
    codec.dtype        = DType::I8;
    codec.quant_group  = kKvQuantGroup;
    const bool rotated = storage != KvCacheStorage::Int8Group64;
    codec.packed_v     = rotated;
    codec.rotate_k     = rotated;
    codec.rotate_v     = rotated;
    codec.packed_k     = storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    codec.e8_root      = storage == KvCacheStorage::RK2V4E8;
    return codec;
}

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

// Decode-round ingress, one pinned host copy and one device mirror at a fixed address (the
// address a captured decode graph reads). Rows are compact batch rows.
struct DecodeIngress {
    std::array<std::int32_t, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    std::array<std::int32_t, kMaximumConcurrency> selectors{};
    std::array<std::int32_t, kMaximumConcurrency> conv_slots{};
    std::array<std::int32_t, kMaximumConcurrency> logical_positions{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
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

template <class Text>
struct PersistentLayout {
    static constexpr std::size_t kConvTensors = static_cast<std::size_t>(kVisits<Text>) * 4U;

    CyclicKVCacheLayout rings;
    PagedKVPoolLayout pool;
    std::array<TensorRegion, kConvTensors> conv{};
    TensorRegion token_counts;   // I32 [token_domain, lanes]
    TensorRegion prefill_io;     // I32 [2 * prefill_chunk + 4]: tokens, positions, selector
    TensorRegion image_rows;     // projected BF16 rows, kept across interleaved prefill chunks
    LayoutRegion decode_ingress; // DecodeIngress
    TensorRegion blend_sync;     // I32 [kLoopMessageBlendSyncInts]: loop_message_blend counters
    std::size_t bytes = 0;
};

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
    return spec;
}

template <class Text>
[[nodiscard]] PersistentLayout<Text> plan_persistent(const PlanInputs& inputs,
                                                     std::uint32_t page_groups) {
    using Geometry = LaneStateGeometry<Text>;
    LayoutBuilder builder;
    PersistentLayout<Text> layout;
    const auto lanes = static_cast<std::int32_t>(inputs.max_concurrency);
    layout.rings     = plan_cyclic_kv_cache(builder, kSlidingVisits<Text>, Geometry::ring_rows,
                                            Text::kv_heads, Text::head_dim, lanes);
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
    if (inputs.features.vision) {
        const int cells =
            static_cast<int>(std::min(inputs.capacity, inputs.features.vision_max_tokens));
        layout.image_rows = builder.add_tensor(DType::BF16, {Text::hidden, cells, lanes}, 256,
                                               "inkling2 projected image rows");
    }
    layout.prefill_io =
        builder.add_tensor(DType::I32, {static_cast<std::int32_t>(2 * inputs.prefill_chunk + 4)},
                           256, "inkling2 prefill ingress");
    layout.decode_ingress = builder.add(sizeof(DecodeIngress), 256, "inkling2 decode ingress");
    layout.blend_sync     = builder.add_tensor(DType::I32, {ops::kLoopMessageBlendSyncInts}, 256,
                                               "inkling2 loop blend sync");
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
};

template <class Text, class Arena>
[[nodiscard]] SpanBuffers allocate_span(Arena& arena, std::int32_t width, std::int32_t batch,
                                        std::int32_t readout) {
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
    out.hidden  = arena.alloc(DType::BF16, {d, readout});
    out.logits  = arena.alloc(DType::FP32, {Text::vocab_rows, readout});
    out.sampled = arena.alloc(DType::I32, {readout});
    return out;
}

// Workspace one span shape needs: its buffers plus the largest Op workspace that follows them.
template <class Variant>
[[nodiscard]] std::size_t span_workspace_bytes(const PlanInputs& inputs, std::int32_t width,
                                               std::int32_t batch, std::int32_t readout) {
    using Text = typename Variant::TextConfig;
    WorkspaceLayoutBuilder builder;
    (void)allocate_span<Text>(builder, width, batch, readout);
    const auto visible = static_cast<int>(inputs.capacity);
    const std::size_t ops =
        std::max({ops::relative_attention_workspace_bytes(true, visible, width, batch),
                  ops::relative_attention_workspace_bytes(false, visible, width, batch),
                  Variant::post_mixer_workspace_bytes(width * batch),
                  ops::sampling_workspace_capacity_bytes(Text::token_domain, readout, readout)});
    return builder.peak_bytes(256) + ops + 4096U;
}

template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    const auto chunk = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto lanes = static_cast<std::int32_t>(inputs.max_concurrency);
    std::size_t vision_bytes = 0;
    if (inputs.features.vision) {
        const int cells =
            static_cast<int>(std::min(inputs.capacity, inputs.features.vision_max_tokens));
        WorkspaceLayoutBuilder upload;
        (void)upload.alloc(DType::BF16, {1200, 4 * cells});
        vision_bytes = upload.peak_bytes(256) + vision_workspace_bytes(2, 2 * cells);
    }
    return std::max({span_workspace_bytes<Variant>(inputs, chunk, 1, 1),
                     span_workspace_bytes<Variant>(inputs, 1, lanes, lanes), vision_bytes});
}

} // namespace ninfer::targets::inkling2::detail
