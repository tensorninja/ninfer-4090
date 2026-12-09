// ninfer::ops - sparse_gqa_attention validation, workspace and route dispatch.
#include "ninfer/ops/sparse_gqa_attention.h"

#include "core/layout.h"
#include "ops/sparse_gqa_attention/launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr const char* kOp             = "sparse_gqa_attention";
constexpr std::int32_t kHeadDim       = 256;
constexpr std::int32_t kQHeads        = 16;
constexpr std::int32_t kKVHeads       = 2;
constexpr std::int32_t kQuantGroup    = 64;
constexpr std::int32_t kMaximumBatch  = 8;
constexpr float kExpectedScale        = 0.0625f;

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument(std::string(kOp) + ": " + message);
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        fail(std::string("invalid shape for ") + name);
    }
}

void require_dense(const Tensor& tensor, DType dtype, const char* name) {
    if (tensor.dtype != dtype) { fail(std::string(name) + " has the wrong dtype"); }
    if (tensor.data == nullptr || !tensor.is_contiguous()) {
        fail(std::string(name) + " must be non-null and contiguous");
    }
}

detail::SparseGqaCodec validate_cache(const PagedKVBatchLayerView& cache, std::int32_t batch) {
    if (cache.head_dim != kHeadDim || cache.num_kv_heads != kKVHeads) {
        fail("invalid KV cache geometry");
    }
    detail::SparseGqaCodec codec = detail::SparseGqaCodec::Bf16;
    const bool rotated           = cache.rotate_k && cache.rotate_v;
    if (cache.rotate_k != cache.rotate_v) { fail("K and V rotation must agree"); }
    if (cache.dtype == DType::BF16) {
        if (cache.quant_group != 0 || rotated || cache.packed_k || cache.packed_v || cache.e8_root) {
            fail("BF16 KV cache must not carry codec flags");
        }
    } else if (cache.dtype == DType::I8) {
        if (cache.quant_group != kQuantGroup) { fail("I8 KV cache must use quant_group 64"); }
        if (!rotated && !cache.packed_k && !cache.packed_v && !cache.e8_root) {
            codec = detail::SparseGqaCodec::Int8;
        } else if (rotated && cache.packed_v && !cache.packed_k && !cache.e8_root) {
            codec = detail::SparseGqaCodec::Rk8v4;
        } else if (rotated && cache.packed_v && cache.packed_k && !cache.e8_root) {
            codec = detail::SparseGqaCodec::Rk4v4;
        } else if (rotated && cache.packed_v && !cache.packed_k && cache.e8_root) {
            codec = detail::SparseGqaCodec::Rk2v4E8;
        } else {
            fail("unsupported KV codec flags");
        }
    } else {
        fail("unsupported KV cache dtype");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_tables.ne[0];
    const std::int32_t table_rows     = cache.block_tables.ne[1];
    if (physical_pages <= 0 || logical_pages <= 0 || table_rows < 1 ||
        static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize >
            static_cast<std::int64_t>(kSparseGqaMaximumPositions)) {
        fail("invalid KV cache capacity");
    }
    const bool quantized   = codec != detail::SparseGqaCodec::Bf16;
    const DType k_dtype    = !quantized ? DType::BF16
                             : (cache.packed_k || cache.e8_root) ? DType::U8
                                                                 : DType::I8;
    const DType v_dtype    = !quantized ? DType::BF16 : (cache.packed_v ? DType::U8 : DType::I8);
    const std::int32_t k_n = !quantized       ? kHeadDim
                             : cache.e8_root  ? kHeadDim / 4
                             : cache.packed_k ? kHeadDim / 2
                                              : kHeadDim;
    const std::int32_t v_n = quantized && cache.packed_v ? kHeadDim / 2 : kHeadDim;
    require_dense(cache.k_pages, k_dtype, "cache k pages");
    require_dense(cache.v_pages, v_dtype, "cache v pages");
    require_shape(cache.k_pages, k_n, kPagedKVPageSize, kKVHeads, physical_pages, "cache k pages");
    require_shape(cache.v_pages, v_n, kPagedKVPageSize, kKVHeads, physical_pages, "cache v pages");
    require_dense(cache.block_tables, DType::I32, "block tables");
    require_shape(cache.block_tables, logical_pages, table_rows, 1, 1, "block tables");
    if (quantized) {
        require_dense(cache.k_scale_pages, DType::FP16, "cache k scale pages");
        require_dense(cache.v_scale_pages, DType::FP16, "cache v scale pages");
        require_shape(cache.k_scale_pages, kHeadDim / kQuantGroup, kPagedKVPageSize, kKVHeads,
                      physical_pages, "cache k scale pages");
        require_shape(cache.v_scale_pages, kHeadDim / kQuantGroup, kPagedKVPageSize, kKVHeads,
                      physical_pages, "cache v scale pages");
    } else if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
        fail("BF16 KV cache must not have scales");
    }
    if (table_rows < batch) { fail("block tables have fewer rows than B"); }
    return codec;
}

struct Workspace {
    Tensor union_entries; // I32 [2 * entry_capacity, tiles]: (group, membership) pairs
    Tensor union_counts;  // I32 [tiles]
    Tensor partial_acc;   // FP32 [256, splits, 16 * T * B]
    Tensor partial_ml;    // FP32 [2, splits, 16 * T * B]
};

template <class Allocator>
Workspace allocate_workspace(Allocator& workspace, const detail::SparseGqaPlan& plan,
                             std::int32_t batch, std::int32_t width) {
    Workspace result;
    const std::int32_t tiles = plan.tiles_per_row * batch;
    if (!plan.direct) {
        result.union_entries = workspace.alloc(DType::I32, {2 * plan.entry_capacity, tiles});
        result.union_counts  = workspace.alloc(DType::I32, {tiles});
    }
    if (plan.splits > 1) {
        const std::int32_t rows = kQHeads * width * batch;
        result.partial_acc      = workspace.alloc(DType::FP32, {kHeadDim, plan.splits, rows});
        result.partial_ml       = workspace.alloc(DType::FP32, {2, plan.splits, rows});
    }
    return result;
}

} // namespace

std::size_t sparse_gqa_attention_workspace_capacity_bytes(std::int32_t batch_size,
                                                          std::int32_t min_width,
                                                          std::int32_t max_width) {
    if (batch_size <= 0 || batch_size > kMaximumBatch || min_width <= 0 || max_width < min_width) {
        throw std::invalid_argument("sparse_gqa_attention workspace: invalid profile or interval");
    }
    std::size_t maximum = 0;
    for (std::int32_t width = min_width; width <= max_width; ++width) {
        const detail::SparseGqaPlan plan = detail::sparse_gqa_plan(batch_size, width);
        WorkspaceLayoutBuilder layout;
        (void)allocate_workspace(layout, plan, batch_size, width);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

} // namespace ninfer::ops

namespace ninfer::ops {

void sparse_gqa_attention(const Tensor& q, const Tensor& gate, const Tensor& k, const Tensor& v,
                          const Tensor& positions, const Tensor& valid_columns,
                          const Tensor& kv_table_rows, const Tensor& group_ids,
                          const Tensor& group_counts, float scale, PagedKVBatchLayerView cache,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        fail("scale must be 1/sqrt(256)");
    }
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (width <= 0 || batch <= 0 || batch > kMaximumBatch) { fail("unsupported B/T domain"); }
    require_dense(q, DType::BF16, "q");
    require_dense(gate, DType::BF16, "gate");
    require_dense(out, DType::BF16, "out");
    require_shape(q, kHeadDim, kQHeads, width, batch, "q");
    require_shape(gate, kHeadDim, kQHeads, width, batch, "gate");
    require_shape(out, kHeadDim, kQHeads, width, batch, "out");
    require_dense(positions, DType::I32, "positions");
    require_shape(positions, width, batch, 1, 1, "positions");
    require_dense(kv_table_rows, DType::I32, "KV table rows");
    require_shape(kv_table_rows, batch, 1, 1, 1, "KV table rows");
    require_dense(group_ids, DType::I32, "group ids");
    require_shape(group_ids, kSparseGqaMaximumGroups, width, batch, 1, "group ids");
    require_dense(group_counts, DType::I32, "group counts");
    require_shape(group_counts, width, batch, 1, 1, "group counts");
    const bool masked = valid_columns.data != nullptr;
    if (masked) {
        require_dense(valid_columns, DType::I32, "valid columns");
        require_shape(valid_columns, batch, 1, 1, 1, "valid columns");
    }
    const bool append = k.data != nullptr || v.data != nullptr;
    if (append) {
        require_dense(k, DType::BF16, "k");
        require_dense(v, DType::BF16, "v");
        require_shape(k, kHeadDim, kKVHeads, width, batch, "k");
        require_shape(v, kHeadDim, kKVHeads, width, batch, "v");
    }
    const detail::SparseGqaCodec codec = validate_cache(cache, batch);

    const detail::SparseGqaPlan plan = detail::sparse_gqa_plan(batch, width);
    auto scope                       = workspace.scope();
    const Workspace scratch          = allocate_workspace(workspace, plan, batch, width);

    detail::SparseGqaArguments args;
    args.q             = q.data;
    args.gate          = gate.data;
    args.positions     = static_cast<const std::int32_t*>(positions.data);
    args.valid_columns = masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr;
    args.table_rows    = static_cast<const std::int32_t*>(kv_table_rows.data);
    args.group_ids     = static_cast<const std::int32_t*>(group_ids.data);
    args.group_counts  = static_cast<const std::int32_t*>(group_counts.data);
    args.block_tables  = static_cast<const std::int32_t*>(cache.block_tables.data);
    args.table_stride  = cache.block_tables.ne[0];
    args.k_pages       = cache.k_pages.data;
    args.v_pages       = cache.v_pages.data;
    args.k_scales      = cache.k_scale_pages.data;
    args.v_scales      = cache.v_scale_pages.data;
    args.width         = width;
    args.batch         = batch;
    args.scale         = scale;
    args.union_counts  = static_cast<std::int32_t*>(scratch.union_counts.data);
    args.union_entries = static_cast<int2*>(scratch.union_entries.data);
    args.partial_acc   = static_cast<float*>(scratch.partial_acc.data);
    args.partial_ml    = static_cast<float*>(scratch.partial_ml.data);
    args.out           = out.data;

    if (append) { detail::sparse_gqa_append_launch(k, v, args, cache, codec, stream); }
    if (!plan.direct) {
        const std::int32_t group_capacity =
            cache.block_tables.ne[0] * (kPagedKVPageSize / kSparseGqaGroupPositions);
        detail::sparse_gqa_union_launch(plan, args, group_capacity, stream);
    }
    switch (codec) {
    case detail::SparseGqaCodec::Bf16:
        detail::sparse_gqa_attention_launch<detail::SparseGqaCodec::Bf16>(plan, args, stream);
        break;
    case detail::SparseGqaCodec::Int8:
        detail::sparse_gqa_attention_launch<detail::SparseGqaCodec::Int8>(plan, args, stream);
        break;
    case detail::SparseGqaCodec::Rk8v4:
        detail::sparse_gqa_attention_launch<detail::SparseGqaCodec::Rk8v4>(plan, args, stream);
        break;
    case detail::SparseGqaCodec::Rk4v4:
        detail::sparse_gqa_attention_launch<detail::SparseGqaCodec::Rk4v4>(plan, args, stream);
        break;
    case detail::SparseGqaCodec::Rk2v4E8:
        detail::sparse_gqa_attention_launch<detail::SparseGqaCodec::Rk2v4E8>(plan, args, stream);
        break;
    }
    if (plan.splits > 1) {
        detail::sparse_gqa_merge_launch(plan, args, codec != detail::SparseGqaCodec::Bf16 &&
                                                        codec != detail::SparseGqaCodec::Int8,
                                        stream);
    }
}

std::size_t sparse_gqa_attention_segmented_workspace_capacity_bytes(DType dt, int lo, int hi) {
    if ((dt != DType::BF16 && dt != DType::I8) || lo < 1 || hi < lo)
        fail("segmented workspace profile");
    return dt == DType::BF16 ? 0 : size_t(hi) * 2 * kKVHeads * kHeadDim * sizeof(uint16_t);
}

void sparse_gqa_attention_segmented(const Tensor& q, const Tensor& gate, const Tensor& k,
                                    const Tensor& v, const Tensor& seg, const Tensor& row,
                                    int prefix, const Tensor& ids, const Tensor& counts,
                                    float scale, PagedKVBatchLayerView cache, WorkspaceArena& ws,
                                    Tensor& out, cudaStream_t stream) {
    int n = q.ne[2], s = seg.ne[1];
    auto codec = validate_cache(cache, 1);
    if (n < 1 || s < 1 || s > n || prefix < 0 || prefix >= kSparseGqaMaximumPositions ||
        prefix > cache.block_tables.ne[0] * kPagedKVPageSize || !std::isfinite(scale) ||
        std::abs(scale - kExpectedScale) > 1e-6f)
        fail("invalid segmented geometry");
    auto check = [&](const Tensor& t, DType dt, int x, int y, int z, const char* name) {
        require_dense(t, dt, name);
        require_shape(t, x, y, z, 1, name);
    };
    check(q, DType::BF16, 256, 16, n, "q");
    check(gate, DType::BF16, 256, 16, n, "gate");
    check(out, DType::BF16, 256, 16, n, "out");
    check(k, DType::BF16, 256, 2, n, "k");
    check(v, DType::BF16, 256, 2, n, "v");
    check(seg, DType::I32, 2, s, 1, "segments");
    check(row, DType::I32, 1, 1, 1, "row");
    check(ids, DType::I32, 512, n, 1, "ids");
    check(counts, DType::I32, n, 1, 1, "counts");
    detail::SparseGqaBranch a{};
    a.q             = q.data;
    a.gate          = gate.data;
    a.out           = out.data;
    a.width         = n;
    a.batch         = 1;
    a.scale         = scale;
    a.segments      = (const int*)seg.data;
    a.segment_count = s;
    a.prefix        = prefix;
    a.table_rows    = (const int*)row.data;
    a.block_tables  = (const int*)cache.block_tables.data;
    a.table_stride  = cache.block_tables.ne[0];
    a.k_pages       = cache.k_pages.data;
    a.v_pages       = cache.v_pages.data;
    a.k_scales      = cache.k_scale_pages.data;
    a.v_scales      = cache.v_scale_pages.data;
    a.group_ids     = (const int*)ids.data;
    a.group_counts  = (const int*)counts.data;
    auto scope      = ws.scope();
    auto bytes      = sparse_gqa_attention_segmented_workspace_capacity_bytes(cache.dtype, n, n);
    auto* buf       = bytes ? static_cast<char*>(ws.alloc_bytes(bytes).data) : nullptr;
    a.local_k       = buf ? buf : k.data;
    a.local_v       = buf ? buf + bytes / 2 : v.data;
    detail::sparse_gqa_branch_launch(codec, a, k, v, stream);
}
} // namespace ninfer::ops
