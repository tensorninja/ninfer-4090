#include "ninfer/ops/bidirectional_gqa_attention.h"
#include "ops/launcher/block_context.h"
#include <algorithm>
#include <stdexcept>

namespace ninfer::ops {
namespace {
int splits(bool ring, int L, int w, int b) {
    if (w <= 0 || w > 8 || b <= 0 || b > 8 || L < 0 || L > 1048576)
        throw std::invalid_argument("block context: invalid envelope");
    return std::min(32, ((ring ? std::min(1024, L) : L) + w + 63) / 64);
}

void shape(const Tensor& x, DType dt, int a, int b = 1, int c = 1, int d = 1) {
    if (!x.data || !x.is_contiguous() || x.dtype != dt || x.ne[0] != a || x.ne[1] != b ||
        x.ne[2] != c || x.ne[3] != d)
        throw std::invalid_argument("block context: invalid tensor");
}
} // namespace

std::size_t block_context_workspace_bytes(bool ring, int L, int w, int b) {
    int n = splits(ring, L, w, b);
    return n > 1 ? sizeof(float) * 130 * n * 24 * w * b : 0;
}

void bidirectional_gqa_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& lengths, const Tensor& selectors,
                                 const BlockContextCache& cache, int max_context,
                                 WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    using detail::BlockContextPlanes;
    bool ring = std::holds_alternative<CyclicKVCacheLayerView>(cache);
    int w = q.ne[2], b = q.ne[3], n = splits(ring, max_context, w, b);
    auto bf = DType::BF16;
    shape(q, bf, 128, 24, w, b);
    shape(out, bf, 128, 24, w, b);
    shape(k, bf, 128, 8, w, b);
    shape(v, bf, 128, 8, w, b);
    shape(lengths, DType::I32, b);
    shape(selectors, DType::I32, b);
    BlockContextPlanes c{};
    if (ring) {
        auto& x = std::get<CyclicKVCacheLayerView>(cache);
        if (x.capacity != 1032 || x.padded_capacity < 1032 || x.lane_capacity < 1 ||
            x.head_dim != 128 || x.num_kv_heads != 8)
            throw std::invalid_argument("block context: invalid ring");
        c.stride = x.padded_capacity;
        shape(x.k, bf, 128, c.stride, 8, x.lane_capacity);
        shape(x.v, bf, 128, c.stride, 8, x.lane_capacity);
        c.k = x.k.data;
        c.v = x.v.data;
    } else {
        auto& x  = std::get<PagedKVBatchLayerView>(cache);
        int p    = x.k_pages.ne[3];
        c.stride = x.block_tables.ne[0];
        if (p < 1 || x.head_dim != 128 || x.num_kv_heads != 8 || x.dtype != bf || x.quant_group ||
            x.block_tables.ne[1] < 1 || 64LL * c.stride < max_context || x.packed_k || x.packed_v ||
            x.rotate_k || x.rotate_v || x.e8_root || x.k_scale_pages.data || x.v_scale_pages.data)
            throw std::invalid_argument("block context: invalid pages");
        shape(x.k_pages, bf, 128, 64, 8, p);
        shape(x.v_pages, bf, 128, 64, 8, p);
        shape(x.block_tables, DType::I32, c.stride, x.block_tables.ne[1]);
        c.pages = static_cast<int*>(x.block_tables.data);
        c.k     = x.k_pages.data;
        c.v     = x.v_pages.data;
    }
    auto scope = workspace.scope();
    float* tmp = n > 1
                     ? static_cast<float*>(workspace.alloc(DType::FP32, {130, n, 24 * w * b}).data)
                     : nullptr;
    detail::block_context_launch(q, k, v, lengths, selectors, c, w, b, n, tmp, out, stream);
}
} // namespace ninfer::ops
