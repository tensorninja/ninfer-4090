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

RelativeParams params(const RelativeAttentionBatch& batch, const RelativeAttentionCache& cache) {
    const int w = batch.positions.ne[0], b = batch.positions.ne[1];
    domain(w, b);
    shape(batch.positions, DType::I32, w, b);
    shape(batch.selectors, DType::I32, b);
    if (batch.valid.data) shape(batch.valid, DType::I32, b);
    RelativeParams p{};
    p.pos    = static_cast<const int*>(batch.positions.data);
    p.select = static_cast<const int*>(batch.selectors.data);
    p.valid  = static_cast<const int*>(batch.valid.data);
    p.width  = w;
    p.batch  = b;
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

detail::RelativePlan plan(bool sliding, int visible, int w, int b) {
    domain(w, b);
    check(visible >= 1 && visible <= kRelativeAttentionMaxContext, "invalid visible-key envelope");
    // A group spans at most 1024+19 sliding keys and may straddle two partial splits.
    const int splits =
        std::min(1 + detail::relative_split(visible - 1, sliding), sliding ? 34 : INT32_MAX);
    const int per_column = b * 24 * 130 * 4 * splits;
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
    auto a              = plan(sliding, visible, w, b);
    const size_t column = size_t(b) * a.splits * 24 * 130 * sizeof(float);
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
} // namespace ninfer::ops
