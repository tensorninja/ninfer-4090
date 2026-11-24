#include "ops/launcher/relative_attention.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {
using detail::RelativeCodec;
using detail::RelativeParams;

void check(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("relative_attention: ") + what);
}

void shape(const Tensor& t, DType type, int x, int y = 1, int z = 1, int w = 1) {
    check(t.data && t.dtype == type && t.is_contiguous() && t.ne[0] == x && t.ne[1] == y &&
              t.ne[2] == z && t.ne[3] == w,
          "incorrect tensor shape, dtype or strides");
}

void domain(int w, int b) {
    check(b >= 1 && b <= 8 && w >= 1 && w <= (b == 1 ? kRelativeAttentionMaxContext : 8),
          "unsupported width or batch size");
}

// Storage of `b` lanes of `cache` for a call of width `w`.
RelativeParams cache_params(const RelativeAttentionCache& cache, int w, int b) {
    RelativeParams p{};
    p.width = w;
    p.batch = b;
    if (auto* s = std::get_if<RelativeSlidingCache>(&cache)) {
        auto& c = s->ring;
        check(c.capacity == 1032 && c.padded_capacity >= 1032 && c.padded_capacity <= INT32_MAX &&
                  c.num_kv_heads == 8 && c.head_dim == 128 && c.lane_capacity >= b,
              "invalid ring geometry");
        shape(c.k, DType::BF16, 128, c.padded_capacity, 8, c.lane_capacity);
        shape(c.v, DType::BF16, 128, c.padded_capacity, 8, c.lane_capacity);
        if (w > 8) {
            shape(s->displaced_k, DType::BF16, 1024, w, b);
            shape(s->displaced_v, DType::BF16, 1024, w, b);
            p.dk = s->displaced_k.data;
            p.dv = s->displaced_v.data;
        }
        p.stride = c.padded_capacity;
        p.k      = c.k.data;
        p.v      = c.v.data;
        p.codec  = RelativeCodec::Ring;
    } else {
        auto& c = std::get<PagedKVBatchLayerView>(cache);
        bool bf = c.dtype == DType::BF16;
        check((bf || c.dtype == DType::I8) && c.head_dim == 128 && c.num_kv_heads == 8 &&
                  c.quant_group == (bf ? 0 : 64),
              "invalid page geometry");
        check(c.packed_v == c.rotate_k && c.rotate_k == c.rotate_v && (!c.packed_k || c.packed_v) &&
                  (!c.e8_root || (c.packed_v && !c.packed_k)) && (!bf || !c.packed_v),
              "invalid codec combination");
        int n    = c.k_pages.ne[3];
        p.stride = c.block_tables.ne[0];
        check(n > 0 && p.stride > 0 && c.block_tables.ne[1] >= b, "invalid page capacity");
        shape(c.block_tables, DType::I32, p.stride, c.block_tables.ne[1]);
        shape(c.k_pages, (c.packed_k || c.e8_root) ? DType::U8 : c.dtype,
              c.e8_root    ? 32
              : c.packed_k ? 64
                           : 128,
              64, 8, n);
        shape(c.v_pages, c.packed_v ? DType::U8 : c.dtype, c.packed_v ? 64 : 128, 64, 8, n);
        if (!bf) {
            shape(c.k_scale_pages, DType::FP16, 2, 64, 8, n);
            shape(c.v_scale_pages, DType::FP16, 2, 64, 8, n);
        } else
            check(!c.k_scale_pages.data && !c.v_scale_pages.data, "unexpected scale plane");
        p.k     = c.k_pages.data;
        p.v     = c.v_pages.data;
        p.ks    = c.k_scale_pages.data;
        p.vs    = c.v_scale_pages.data;
        p.table = static_cast<const int*>(c.block_tables.data);
        p.codec = bf           ? RelativeCodec::Bf16
                  : c.e8_root  ? RelativeCodec::E8
                  : c.packed_k ? RelativeCodec::R4
                  : c.packed_v ? RelativeCodec::R8
                               : RelativeCodec::I8;
    }
    return p;
}

RelativeParams params(const RelativeAttentionBatch& batch, const RelativeAttentionCache& cache) {
    const int w = batch.positions.ne[0], b = batch.positions.ne[1];
    domain(w, b);
    shape(batch.positions, DType::I32, w, b);
    shape(batch.selectors, DType::I32, b);
    if (batch.valid.data) shape(batch.valid, DType::I32, b);
    RelativeParams p = cache_params(cache, w, b);
    p.pos            = static_cast<const int*>(batch.positions.data);
    p.select         = static_cast<const int*>(batch.selectors.data);
    p.valid          = static_cast<const int*>(batch.valid.data);
    return p;
}

detail::RelativePlan plan(bool sliding, int visible, int w, int b) {
    domain(w, b);
    check(visible >= 1 && visible <= kRelativeAttentionMaxContext, "invalid visible-key envelope");
    // A group spans at most 1024+19 sliding keys and may straddle two partial splits.
    const int splits =
        std::min(1 + detail::relative_split(visible - 1, sliding), sliding ? 34 : INT32_MAX);
    const int per_column =
        b * 24 * 4 *
        (130 * splits +
         (w >= detail::relative_prepare_width ? detail::relative_prepare_floats : 0));
    return {splits, std::min(w, std::max(1, (64 << 20) / per_column))};
}
} // namespace

void relative_attention_prologue(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                                 const Tensor& qs, const Tensor& rs,
                                 const RelativeAttentionBatch& batch,
                                 const RelativeAttentionCache& cache, cudaStream_t stream) {
    auto p = params(batch, cache);
    shape(q, DType::BF16, 3072, p.width, p.batch);
    shape(k, DType::BF16, 1024, p.width, p.batch);
    shape(v, DType::BF16, 1024, p.width, p.batch);
    shape(r, DType::BF16, 384, p.width, p.batch);
    for (auto* s : {&qs, &rs})
        check(s->dtype == DType::BF16 || s->dtype == DType::FP32, "invalid clip scale dtype");
    shape(qs, qs.dtype, 128, 24);
    shape(rs, rs.dtype, 16, 24);
    detail::relative_prologue_launch(q, k, v, r, qs, rs, p, stream);
}

std::size_t relative_attention_workspace_bytes(bool sliding, int visible, int w, int b) {
    auto a = plan(sliding, visible, w, b);
    const size_t column =
        size_t(b) * 24 *
        (a.splits * 130 +
         (w >= detail::relative_prepare_width ? detail::relative_prepare_floats : 0)) *
        sizeof(float);
    return std::min(column * w, std::max(column, size_t(64) << 20));
}

void relative_attention(const Tensor& q, const Tensor& r, const Tensor& proj, const Tensor& sinks,
                        const Tensor& gate, const RelativeAttentionBatch& batch,
                        const RelativeAttentionCache& cache, int visible, WorkspaceArena& workspace,
                        Tensor& out, cudaStream_t stream) {
    auto p       = params(batch, cache);
    bool sliding = p.codec == RelativeCodec::Ring;
    check(sliding || visible <= int64_t(p.stride) * 64, "envelope exceeds page capacity");
    shape(q, DType::BF16, 3072, p.width, p.batch);
    shape(gate, DType::BF16, 3072, p.width, p.batch);
    shape(out, DType::BF16, 3072, p.width, p.batch);
    shape(r, DType::BF16, 384, p.width, p.batch);
    shape(proj, DType::BF16, 1024, 16);
    shape(sinks, DType::BF16, 24, p.width, p.batch);
    auto scope    = workspace.scope();
    auto a        = plan(sliding, visible, p.width, p.batch);
    auto* scratch = static_cast<float*>(
        workspace
            .alloc_bytes(relative_attention_workspace_bytes(sliding, visible, p.width, p.batch))
            .data);
    detail::relative_attention_launch(q, r, proj, sinks, gate, p, a, scratch, out, stream);
}

namespace {
// Partials per row: a ring window spans at most 33 splits plus the frontier cut; a global row at
// most every element up to its position.
int segmented_slots(bool sliding, int frontier, int columns) {
    return sliding ? 34 : detail::relative_split(frontier + columns - 1, false) + 2;
}

size_t segmented_column_bytes(int slots) { return size_t(24) * 130 * sizeof(float) * slots; }

// Columns per launch: whole 20-column groups within 64 MiB of partials, at least one group.
int segmented_chunk(int slots) {
    return std::max(20, int((size_t(64) << 20) / (segmented_column_bytes(slots) * 20)) * 20);
}

detail::RelativeSegmentedParams segmented_params(const RelativeSegmentedPass& pass,
                                                 const RelativeSegmentedState& state,
                                                 const RelativeSegmentedKV& own, int n) {
    const int s = pass.segments.ne[1];
    check(n >= 1 && s >= 1 && s <= n, "invalid pass width or segment count");
    shape(pass.segments, DType::I32, 2, s);
    shape(pass.selector, DType::I32, 1);
    check(pass.frontier >= 1 && int64_t(pass.frontier) + n <= kRelativeAttentionMaxContext,
          "invalid frontier");
    const int pages = (n + 63) / 64;
    RelativeAttentionCache cache;
    if (auto* ring = std::get_if<CyclicKVCacheLayerView>(&state))
        cache = RelativeSlidingCache{*ring, Tensor(), Tensor()};
    else
        cache = std::get<PagedKVBatchLayerView>(state);
    detail::RelativeSegmentedParams p{};
    p.state         = cache_params(cache, 1, 1);
    p.state.select  = static_cast<const int*>(pass.selector.data);
    p.own           = p.state;
    p.own.k         = own.k.data;
    p.own.v         = own.v.data;
    p.own.ks        = own.k_scale.data;
    p.own.vs        = own.v_scale.data;
    const bool ring = p.state.codec == RelativeCodec::Ring;
    if (ring) {
        shape(own.k, DType::BF16, 1024, n);
        shape(own.v, DType::BF16, 1024, n);
        check(!own.k_scale.data && !own.v_scale.data, "unexpected scale plane");
    } else {
        auto& c = std::get<PagedKVBatchLayerView>(state);
        check(pass.frontier <= int64_t(p.state.stride) * 64, "frontier exceeds page capacity");
        shape(own.k, c.k_pages.dtype, c.k_pages.ne[0], 64, 8, pages);
        shape(own.v, c.v_pages.dtype, c.v_pages.ne[0], 64, 8, pages);
        if (c.dtype != DType::BF16) {
            shape(own.k_scale, DType::FP16, 2, 64, 8, pages);
            shape(own.v_scale, DType::FP16, 2, 64, 8, pages);
        } else
            check(!own.k_scale.data && !own.v_scale.data, "unexpected scale plane");
    }
    p.segments = static_cast<const int*>(pass.segments.data);
    p.count    = s;
    p.frontier = pass.frontier;
    p.columns  = n;
    p.cut      = detail::relative_split_start(detail::relative_split(pass.frontier, ring), ring) !=
            pass.frontier;
    p.slots = segmented_slots(ring, pass.frontier, n);
    return p;
}
} // namespace

void relative_attention_segmented_prologue(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                                           const Tensor& qs, const Tensor& rs,
                                           const RelativeSegmentedPass& pass,
                                           const RelativeSegmentedState& state,
                                           const RelativeSegmentedKV& own, cudaStream_t stream) {
    const int n = q.ne[1];
    auto p      = segmented_params(pass, state, own, n);
    shape(q, DType::BF16, 3072, n);
    shape(k, DType::BF16, 1024, n);
    shape(v, DType::BF16, 1024, n);
    shape(r, DType::BF16, 384, n);
    for (auto* s : {&qs, &rs})
        check(s->dtype == DType::BF16 || s->dtype == DType::FP32, "invalid clip scale dtype");
    shape(qs, qs.dtype, 128, 24);
    shape(rs, rs.dtype, 16, 24);
    detail::relative_segmented_prologue_launch(q, k, v, r, qs, rs, p, stream);
}

std::size_t relative_attention_segmented_workspace_bytes(bool sliding, int max_frontier,
                                                         int max_columns) {
    check(max_columns >= 1 && max_frontier >= 1 &&
              int64_t(max_frontier) + max_columns <= kRelativeAttentionMaxContext,
          "invalid segmented envelope");
    // A smaller frontier may launch more columns per chunk, but never more than one group or
    // 64 MiB of partials beyond what max_columns columns at the largest frontier need.
    const size_t column =
        segmented_column_bytes(segmented_slots(sliding, max_frontier, max_columns));
    return std::min(column * max_columns, std::max(column * 20, size_t(64) << 20));
}

void relative_attention_segmented(const Tensor& q, const Tensor& r, const Tensor& proj,
                                  const Tensor& sinks, const Tensor& gate,
                                  const RelativeSegmentedPass& pass,
                                  const RelativeSegmentedState& state,
                                  const RelativeSegmentedKV& own, WorkspaceArena& workspace,
                                  Tensor& out, cudaStream_t stream) {
    const int n = q.ne[1];
    auto p      = segmented_params(pass, state, own, n);
    shape(q, DType::BF16, 3072, n);
    shape(gate, DType::BF16, 3072, n);
    shape(out, DType::BF16, 3072, n);
    shape(r, DType::BF16, 384, n);
    shape(proj, DType::BF16, 1024, 16);
    shape(sinks, DType::BF16, 24, n);
    auto scope      = workspace.scope();
    const int chunk = std::min(n, segmented_chunk(p.slots));
    auto* scratch =
        static_cast<float*>(workspace.alloc_bytes(segmented_column_bytes(p.slots) * chunk).data);
    detail::relative_segmented_launch(q, r, proj, sinks, gate, p, chunk, scratch, out, stream);
}
} // namespace ninfer::ops
