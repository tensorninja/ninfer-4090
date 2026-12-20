// ninfer::ops - GQA A1/A2/A3/A4 validation and finite route dispatch.
#include "ninfer/ops/gqa_attention.h"

#include "core/layout.h"
#include "ops/gqa_attention_d128/launch.h"
#include "ops/launcher/gqa_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeadDim                      = 256;
constexpr std::int32_t kQuantGroup                   = 64;
constexpr float kExpectedScale                       = 0.0625f;
constexpr std::int32_t kSmallTChunkTokens            = 6;
constexpr std::int32_t kMaximumVerifyTokens          = 16;
constexpr std::int32_t kMaximumBatchSize             = 8;
constexpr std::uint32_t kTwoChunkPromptVisibleKeys   = 512;
constexpr std::uint32_t kThreeChunkPromptVisibleKeys = 1024;

std::int32_t kv_heads_for_q_heads(std::int32_t q_heads, const char* op) {
    if (q_heads == 24) { return 4; }
    if (q_heads == 16) { return 2; }
    throw std::invalid_argument(std::string(op) + ": unsupported Q/KV head geometry");
}

void require_kv_heads(std::int32_t kv_heads, const char* op) {
    if (kv_heads != 4 && kv_heads != 2) {
        throw std::invalid_argument(std::string(op) + ": unsupported KV head geometry");
    }
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

std::uint32_t validate_cache(const PagedKVLayerView& cache, std::int32_t kv_heads, const char* op) {
    if ((cache.dtype != DType::BF16 && cache.dtype != DType::I8) ||
        cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }
    if (cache.dtype == DType::BF16 && cache.quant_group != 0) {
        throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have quant_group");
    }
    if (cache.dtype == DType::I8 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": I8 KV cache must use quant_group 64");
    }
    if (cache.rotate_v && !cache.packed_v) {
        throw std::invalid_argument(std::string(op) + ": rotated V requires packed V4");
    }
    if (cache.fractional_q4) {
        throw std::invalid_argument(std::string(op) + ": fq4g32 is registered for head 128 only");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_table.ne[0];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    const DType code_dtype = cache.dtype == DType::I8 ? DType::I8 : DType::BF16;
    if (cache.k_pages.dtype != ((cache.packed_k || cache.e8_root) ? DType::U8 : code_dtype) ||
        cache.v_pages.dtype != (cache.packed_v ? DType::U8 : code_dtype)) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
    }
    const std::int32_t k_dim = cache.e8_root ? kHeadDim / 4 : (cache.packed_k ? kHeadDim / 2 : kHeadDim);
    const std::int32_t v_dim = cache.packed_v ? kHeadDim / 2 : kHeadDim;
    require_shape(cache.k_pages, k_dim, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k pages");
    require_shape(cache.v_pages, v_dim, kPagedKVPageSize,
                  kv_heads, physical_pages, op,
                  "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_table.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block table must be I32");
    }
    require_shape(cache.block_table, logical_pages, 1, 1, 1, op, "block table");
    require_contiguous_nonnull(cache.block_table, op, "block table");

    if (cache.dtype == DType::BF16) {
        if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
            throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have scales");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    const std::int32_t groups = kHeadDim / kQuantGroup;
    if (cache.k_scale_pages.dtype != DType::FP16 || cache.v_scale_pages.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
    }
    require_shape(cache.k_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k scale pages");
    require_shape(cache.v_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache v scale pages");
    require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
    require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

std::uint32_t validate_batch_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                   const char* op) {
    if ((cache.dtype != DType::BF16 && cache.dtype != DType::I8) ||
        cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }
    if (cache.dtype == DType::BF16 && cache.quant_group != 0) {
        throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have quant_group");
    }
    if (cache.dtype == DType::I8 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": I8 KV cache must use quant_group 64");
    }
    if (cache.rotate_v && !cache.packed_v) {
        throw std::invalid_argument(std::string(op) + ": rotated V requires packed V4");
    }
    if (cache.fractional_q4) {
        throw std::invalid_argument(std::string(op) + ": fq4g32 is registered for head 128 only");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_tables.ne[0];
    const std::int32_t table_rows     = cache.block_tables.ne[1];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 || table_rows <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    const DType code_dtype = cache.dtype == DType::I8 ? DType::I8 : DType::BF16;
    if (cache.k_pages.dtype != ((cache.packed_k || cache.e8_root) ? DType::U8 : code_dtype) ||
        cache.v_pages.dtype != (cache.packed_v ? DType::U8 : code_dtype)) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
    }
    const std::int32_t k_dim = cache.e8_root ? kHeadDim / 4 : (cache.packed_k ? kHeadDim / 2 : kHeadDim);
    const std::int32_t v_dim = cache.packed_v ? kHeadDim / 2 : kHeadDim;
    require_shape(cache.k_pages, k_dim, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k pages");
    require_shape(cache.v_pages, v_dim, kPagedKVPageSize,
                  kv_heads, physical_pages, op,
                  "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_tables.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block tables must be I32");
    }
    require_shape(cache.block_tables, logical_pages, table_rows, 1, 1, op, "block tables");
    require_contiguous_nonnull(cache.block_tables, op, "block tables");

    if (cache.dtype == DType::BF16) {
        if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
            throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have scales");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    const std::int32_t groups = kHeadDim / kQuantGroup;
    if (cache.k_scale_pages.dtype != DType::FP16 || cache.v_scale_pages.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
    }
    require_shape(cache.k_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k scale pages");
    require_shape(cache.v_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache v scale pages");
    require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
    require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

void validate_envelope(GqaExecutionEnvelope envelope, const PagedKVLayerView& cache,
                       std::int32_t tokens, const char* op) {
    const std::uint32_t capacity = validate_cache(cache, cache.num_kv_heads, op);
    if (envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope");
    }
    if (envelope.max_visible_keys < static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument(std::string(op) + ": execution envelope is shorter than T");
    }
}

void validate_attention_tensors(const Tensor& q, const Tensor& positions, const Tensor& out,
                                const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                                float scale, const char* op) {
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t kv_heads = kv_heads_for_q_heads(q_heads, op);
    const std::int32_t tokens   = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_shape(q, kHeadDim, q_heads, tokens, 1, op, "q");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_shape(out, kHeadDim, q_heads, tokens, 1, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    validate_envelope(envelope, cache, tokens, op);
}

void validate_batched_attention_tensors(const Tensor& q, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& kv_table_rows,
                                        const Tensor& out, const PagedKVBatchLayerView& cache,
                                        GqaExecutionEnvelope envelope, float scale,
                                        const char* op) {
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument(std::string(op) + ": batch metadata must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t kv_heads = kv_heads_for_q_heads(q_heads, op);
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    if (width <= 0 || batch <= 0 || batch > kMaximumBatchSize ||
        (batch > 1 && width > kMaximumVerifyTokens)) {
        throw std::invalid_argument(std::string(op) + ": unsupported B/W domain");
    }
    require_shape(q, kHeadDim, q_heads, width, batch, op, "q");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    require_shape(out, kHeadDim, q_heads, width, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    const std::uint32_t capacity = validate_batch_cache(cache, kv_heads, op);
    if (cache.block_tables.ne[1] < batch || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity ||
        envelope.max_visible_keys < static_cast<std::uint32_t>(width)) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope or table");
    }
}

struct SmallTWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
SmallTWorkspace allocate_small_t_workspace(Allocator& workspace, std::int32_t q_heads,
                                           std::int32_t tokens, std::int32_t splits,
                                           std::int32_t batch_size = 1) {
    return {
        workspace.alloc(DType::BF16, {kHeadDim, q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
    };
}

template <typename Launch>
void for_each_small_t_chunk(const Tensor& q, const Tensor& positions, WorkspaceArena& workspace,
                            DType cache_dtype, GqaExecutionEnvelope envelope, Tensor& out,
                            Launch&& launch) {
    for (std::int32_t begin = 0; begin < q.ne[2]; begin += kSmallTChunkTokens) {
        const std::int32_t count = std::min(kSmallTChunkTokens, q.ne[2] - begin);
        auto chunk_scope         = workspace.scope();
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], count, cache_dtype, envelope);
        SmallTWorkspace partial = allocate_small_t_workspace(workspace, q.ne[1], count, splits);
        Tensor q_chunk          = q.slice(2, begin, count);
        Tensor position_chunk   = positions.slice(0, begin, count);
        Tensor out_chunk        = out.slice(2, begin, count);
        launch(begin, count, q_chunk, position_chunk, partial, out_chunk);
    }
}

void launch_chunked_small_t(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                            GqaExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor& out,
                            cudaStream_t stream) {
    for (std::int32_t begin = 0; begin < q.ne[2]; begin += kSmallTChunkTokens) {
        const std::int32_t count = std::min(kSmallTChunkTokens, q.ne[2] - begin);
        auto chunk_scope         = workspace.scope();
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], count, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], count, splits, q.ne[3]);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, table_rows, scale,
                                             cache, envelope, begin, count, partial.acc, partial.m,
                                             partial.l, out, stream);
    }
}

void launch_cached_chunked_small_t(const Tensor& q, const Tensor& positions, float scale,
                                   const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    for_each_small_t_chunk(
        q, positions, workspace, cache.dtype, envelope, out,
        [&](std::int32_t, std::int32_t, const Tensor& q_chunk, const Tensor& position_chunk,
            SmallTWorkspace& partial, Tensor& out_chunk) {
            detail::gqa_attention_cached_small_t_launch(q_chunk, position_chunk, scale, cache,
                                                        envelope, partial.acc, partial.m, partial.l,
                                                        out_chunk, stream);
        });
}

// A4 registers the 27B group-6 geometry only.
constexpr std::int32_t kSegmentedQHeads  = 24;
constexpr std::int32_t kSegmentedKVHeads = 4;

struct SegmentedWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
SegmentedWorkspace allocate_segmented_workspace(Allocator& workspace, std::int32_t columns) {
    const std::int32_t splits = detail::gqa_attention_segmented_split_capacity(columns);
    return {
        workspace.alloc(DType::FP32, {kHeadDim, kSegmentedQHeads, columns, splits}),
        workspace.alloc(DType::FP32, {kSegmentedQHeads, columns, splits}),
        workspace.alloc(DType::FP32, {kSegmentedQHeads, columns, splits}),
    };
}

// Head 128, 32 query / 2 KV heads (group 16): BF16 or fq4g32 cache.
constexpr std::int32_t kD128HeadDim = 128;
constexpr std::int32_t kD128QHeads  = 32;
constexpr std::int32_t kD128KVHeads = 2;
constexpr float kD128Scale          = 0.08838834764831845f;

struct D128Cache {
    detail::d128::PagedPlanes planes;
    std::uint32_t capacity  = 0;
    std::int32_t table_rows = 0;
};

D128Cache validate_d128_planes(const Tensor& k_pages, const Tensor& v_pages, const Tensor& k_meta,
                               const Tensor& v_meta, const Tensor& block_tables,
                               std::int32_t head_dim, std::int32_t kv_heads, DType dtype,
                               std::int32_t quant_group, bool packed_or_rotated, bool fq4,
                               const char* op) {
    if (head_dim != kD128HeadDim || kv_heads != kD128KVHeads || packed_or_rotated) {
        throw std::invalid_argument(std::string(op) + ": invalid head-128 KV cache geometry");
    }
    if (fq4 ? (dtype != DType::I8 || quant_group != 32)
            : (dtype != DType::BF16 || quant_group != 0)) {
        throw std::invalid_argument(std::string(op) + ": head-128 KV cache must be BF16 or fq4g32");
    }
    const std::int32_t physical_pages = k_pages.ne[3];
    const std::int32_t logical_pages  = block_tables.ne[0];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 || block_tables.ne[1] <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }
    const DType code_dtype    = fq4 ? DType::U8 : DType::BF16;
    const std::int32_t extent = fq4 ? kD128HeadDim / 2 : kD128HeadDim;
    if (k_pages.dtype != code_dtype || v_pages.dtype != code_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
    }
    require_shape(k_pages, extent, kPagedKVPageSize, kD128KVHeads, physical_pages, op,
                  "cache k pages");
    require_shape(v_pages, extent, kPagedKVPageSize, kD128KVHeads, physical_pages, op,
                  "cache v pages");
    require_contiguous_nonnull(k_pages, op, "cache k pages");
    require_contiguous_nonnull(v_pages, op, "cache v pages");
    if (block_tables.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block tables must be I32");
    }
    require_shape(block_tables, logical_pages, block_tables.ne[1], 1, 1, op, "block tables");
    require_contiguous_nonnull(block_tables, op, "block tables");
    if (fq4) {
        if (k_meta.dtype != DType::FP16 || v_meta.dtype != DType::FP16) {
            throw std::invalid_argument(std::string(op) + ": invalid fq4g32 metadata dtype");
        }
        require_shape(k_meta, 8, kPagedKVPageSize, kD128KVHeads, physical_pages, op,
                      "cache k metadata");
        require_shape(v_meta, 8, kPagedKVPageSize, kD128KVHeads, physical_pages, op,
                      "cache v metadata");
        require_contiguous_nonnull(k_meta, op, "cache k metadata");
        require_contiguous_nonnull(v_meta, op, "cache v metadata");
    } else if (k_meta.data != nullptr || v_meta.data != nullptr) {
        throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have scales");
    }
    D128Cache out;
    out.planes = {
        .k_pages      = k_pages.data,
        .v_pages      = v_pages.data,
        .k_meta       = k_meta.data,
        .v_meta       = v_meta.data,
        .fq4          = fq4,
        .block_tables = static_cast<const std::int32_t*>(block_tables.data),
        .table_stride = logical_pages,
    };
    out.capacity   = static_cast<std::uint32_t>(capacity);
    out.table_rows = block_tables.ne[1];
    return out;
}

template <class View>
D128Cache validate_d128_cache(const View& cache, const Tensor& block_tables, const char* op) {
    return validate_d128_planes(
        cache.k_pages, cache.v_pages, cache.k_scale_pages, cache.v_scale_pages, block_tables,
        cache.head_dim, cache.num_kv_heads, cache.dtype, cache.quant_group,
        cache.packed_v || cache.rotate_k || cache.rotate_v || cache.packed_k || cache.e8_root,
        cache.fractional_q4, op);
}

void validate_d128_scale(float scale, const char* op) {
    if (!std::isfinite(scale) || std::abs(scale - kD128Scale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(128)");
    }
}

void validate_d128_envelope(GqaExecutionEnvelope envelope, std::uint32_t capacity,
                            std::int32_t width, const char* op) {
    if (envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity ||
        envelope.max_visible_keys < static_cast<std::uint32_t>(width)) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope");
    }
}

std::size_t d128_workspace_capacity(GqaExecutionEnvelope envelope, std::int32_t batch,
                                    std::int32_t min_width, std::int32_t max_width) {
    std::size_t maximum = 0;
    for (std::int32_t width = min_width; width <= max_width; ++width) {
        const std::int32_t capacity = detail::d128::split_capacity(
            detail::d128::KeySource::Paged, width, envelope.max_visible_keys);
        if (capacity == 1 && width > 16) { break; } // wider calls never split again
        WorkspaceLayoutBuilder layout;
        (void)detail::d128::allocate_split_workspace(layout, batch, width, capacity);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

void gqa_attention_d128(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                        const Tensor& valid_columns, const Tensor& kv_table_rows, float scale,
                        const PagedKVBatchLayerView& cache, GqaExecutionEnvelope envelope,
                        WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention";
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_attention: q/k/v/out must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("gqa_attention: batch metadata must be I32");
    }
    validate_d128_scale(scale, op);
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (q.ne[1] != kD128QHeads || width <= 0 || batch <= 0 || batch > kMaximumBatchSize ||
        (batch > 1 && width > kMaximumVerifyTokens)) {
        throw std::invalid_argument("gqa_attention: unsupported head-128 B/W domain");
    }
    require_shape(q, kD128HeadDim, kD128QHeads, width, batch, op, "q");
    require_shape(k, kD128HeadDim, kD128KVHeads, width, batch, op, "k");
    require_shape(v, kD128HeadDim, kD128KVHeads, width, batch, op, "v");
    require_shape(out, kD128HeadDim, kD128QHeads, width, batch, op, "out");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    const Tensor& out_view = out;
    for (const Tensor* tensor : {&q, &k, &v, &out_view, &positions, &kv_table_rows}) {
        require_contiguous_nonnull(*tensor, op, "input");
    }
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    const D128Cache paged = validate_d128_cache(cache, cache.block_tables, op);
    if (paged.table_rows < batch) {
        throw std::invalid_argument("gqa_attention: block-table matrix has fewer rows than B");
    }
    validate_d128_envelope(envelope, paged.capacity, width, op);

    auto scope = workspace.scope();
    const std::int32_t capacity = detail::d128::split_capacity(detail::d128::KeySource::Paged,
                                                               width, envelope.max_visible_keys);
    const auto split_workspace =
        detail::d128::allocate_split_workspace(workspace, batch, width, capacity);
    const auto* rows = static_cast<const std::int32_t*>(kv_table_rows.data);
    detail::d128::kv_append(k, v, positions, valid_columns, rows, paged.planes, stream);
    detail::d128::paged_attention(q, positions, valid_columns, rows, paged.planes, scale, capacity,
                                  split_workspace, out, stream);
}

void gqa_kv_append_d128(const Tensor& k, const Tensor& v, const Tensor& positions,
                        const PagedKVLayerView& cache, cudaStream_t stream) {
    constexpr const char* op = "gqa_kv_append";
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16 || positions.dtype != DType::I32) {
        throw std::invalid_argument("gqa_kv_append: k/v must be BF16 and positions I32");
    }
    const std::int32_t tokens = k.ne[2];
    if (tokens <= 0) { throw std::invalid_argument("gqa_kv_append: T must be positive"); }
    require_shape(k, kD128HeadDim, kD128KVHeads, tokens, 1, op, "k");
    require_shape(v, kD128HeadDim, kD128KVHeads, tokens, 1, op, "v");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    require_contiguous_nonnull(positions, op, "positions");
    require_shape(cache.block_table, cache.block_table.ne[0], 1, 1, 1, op, "block table");
    const D128Cache paged = validate_d128_cache(cache, cache.block_table, op);
    if (static_cast<std::uint32_t>(tokens) > paged.capacity) {
        throw std::invalid_argument("gqa_kv_append: T exceeds KV cache capacity");
    }
    detail::d128::kv_append(k, v, positions, Tensor(), nullptr, paged.planes, stream);
}

void gqa_attention_cached_d128(const Tensor& q, const Tensor& positions, float scale,
                               const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention_cached";
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16 || positions.dtype != DType::I32) {
        throw std::invalid_argument("gqa_attention_cached: q/out must be BF16 and positions I32");
    }
    validate_d128_scale(scale, op);
    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument("gqa_attention_cached: T must be positive"); }
    require_shape(q, kD128HeadDim, kD128QHeads, tokens, 1, op, "q");
    require_shape(out, kD128HeadDim, kD128QHeads, tokens, 1, op, "out");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(out, op, "out");
    require_contiguous_nonnull(positions, op, "positions");
    require_shape(cache.block_table, cache.block_table.ne[0], 1, 1, 1, op, "block table");
    const D128Cache paged = validate_d128_cache(cache, cache.block_table, op);
    validate_d128_envelope(envelope, paged.capacity, tokens, op);

    auto scope = workspace.scope();
    const std::int32_t capacity = detail::d128::split_capacity(detail::d128::KeySource::Paged,
                                                               tokens, envelope.max_visible_keys);
    const auto split_workspace =
        detail::d128::allocate_split_workspace(workspace, 1, tokens, capacity);
    detail::d128::paged_attention(q, positions, Tensor(), nullptr, paged.planes, scale, capacity,
                                  split_workspace, out, stream);
}

// Segmented head-128 keys span at most prefix + N virtual positions per column group.
std::int32_t d128_segmented_split_capacity(std::int32_t columns, std::uint32_t max_keys) {
    return detail::d128::split_capacity(detail::d128::KeySource::Paged, columns, max_keys);
}

template <class Allocator>
void allocate_d128_segmented(Allocator& workspace, bool fq4, std::int32_t columns,
                             std::int32_t capacity) {
    (void)detail::d128::allocate_split_workspace(workspace, 1, columns, capacity);
    if (fq4) { (void)detail::d128::allocate_own_pages(workspace, columns); }
}

std::size_t d128_segmented_workspace_capacity(bool fq4, std::int32_t max_columns) {
    std::size_t maximum = 0;
    for (std::int32_t columns = 1; columns <= max_columns; ++columns) {
        WorkspaceLayoutBuilder layout;
        allocate_d128_segmented(
            layout, fq4, columns,
            d128_segmented_split_capacity(columns, kGqaAttentionMaximumVisibleKeys));
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

void gqa_attention_segmented_d128(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& segments, const Tensor& kv_table_rows,
                                  std::int32_t prefix, float scale,
                                  const PagedKVBatchLayerView& cache, WorkspaceArena& workspace,
                                  Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention_segmented";
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_attention_segmented: q/k/v/out must be BF16");
    }
    if (segments.dtype != DType::I32 || kv_table_rows.dtype != DType::I32) {
        throw std::invalid_argument("gqa_attention_segmented: segments/KV table rows must be I32");
    }
    validate_d128_scale(scale, op);
    const std::int32_t columns        = q.ne[2];
    const std::int32_t segments_count = segments.ne[1];
    if (columns <= 0 || segments_count <= 0 || segments_count > columns) {
        throw std::invalid_argument("gqa_attention_segmented: invalid N or segment count");
    }
    require_shape(q, kD128HeadDim, kD128QHeads, columns, 1, op, "q");
    require_shape(k, kD128HeadDim, kD128KVHeads, columns, 1, op, "k");
    require_shape(v, kD128HeadDim, kD128KVHeads, columns, 1, op, "v");
    require_shape(segments, 2, segments_count, 1, 1, op, "segments");
    require_shape(kv_table_rows, 1, 1, 1, 1, op, "KV table rows");
    require_shape(out, kD128HeadDim, kD128QHeads, columns, 1, op, "out");
    const Tensor& out_view = out;
    for (const Tensor* tensor : {&q, &k, &v, &segments, &kv_table_rows, &out_view}) {
        require_contiguous_nonnull(*tensor, op, "input");
    }
    const D128Cache paged  = validate_d128_cache(cache, cache.block_tables, op);
    const std::int64_t end = static_cast<std::int64_t>(prefix) + columns;
    if (prefix < 0 || static_cast<std::uint32_t>(prefix) > paged.capacity ||
        end > kGqaAttentionMaximumVisibleKeys) {
        throw std::invalid_argument(
            "gqa_attention_segmented: prefix exceeds the KV row or prefix + N the visible keys");
    }

    auto scope = workspace.scope();
    const std::int32_t capacity =
        d128_segmented_split_capacity(columns, static_cast<std::uint32_t>(end));
    const auto split_workspace =
        detail::d128::allocate_split_workspace(workspace, 1, columns, capacity);
    const detail::d128::OwnPages own = paged.planes.fq4
                                           ? detail::d128::allocate_own_pages(workspace, columns)
                                           : detail::d128::OwnPages{};
    detail::d128::segmented_paged_attention(
        q, k, v, {static_cast<const std::int32_t*>(segments.data), segments_count, prefix},
        static_cast<const std::int32_t*>(kv_table_rows.data), paged.planes, own, scale, capacity,
        split_workspace, out, stream);
}

} // namespace

namespace detail {

GqaAttentionRoute gqa_attention_resolve_route(std::int32_t q_heads, std::int32_t width,
                                              std::int32_t batch_size,
                                              GqaExecutionEnvelope envelope) {
    if (width >= 1 && width <= kSmallTChunkTokens) { return GqaAttentionRoute::SmallT; }
    if (batch_size > 1) { return GqaAttentionRoute::ChunkedSmallT; }
    const std::uint32_t prompt_visible_keys =
        width <= 2 * kSmallTChunkTokens ? kTwoChunkPromptVisibleKeys : kThreeChunkPromptVisibleKeys;
    if (q_heads == 16 && width <= kMaximumVerifyTokens &&
        envelope.max_visible_keys > prompt_visible_keys) {
        return GqaAttentionRoute::ChunkedSmallT;
    }
    return GqaAttentionRoute::Prompt;
}

const char* gqa_attention_route_name(GqaAttentionRoute route) {
    switch (route) {
    case GqaAttentionRoute::SmallT:
        return "small_t";
    case GqaAttentionRoute::ChunkedSmallT:
        return "chunked_small_t";
    case GqaAttentionRoute::Prompt:
        return "prompt";
    }
    return "unknown";
}

} // namespace detail

std::size_t gqa_attention_workspace_capacity_bytes(std::int32_t q_heads, DType cache_dtype,
                                                   GqaExecutionEnvelope envelope,
                                                   std::int32_t batch_size, std::int32_t min_width,
                                                   std::int32_t max_width) {
    if (q_heads == kD128QHeads) {
        if ((cache_dtype != DType::BF16 && cache_dtype != DType::I8) || batch_size <= 0 ||
            batch_size > kMaximumBatchSize || min_width <= 0 || max_width < min_width ||
            (batch_size > 1 && max_width > kMaximumVerifyTokens) ||
            envelope.min_visible_keys == 0 ||
            envelope.min_visible_keys > envelope.max_visible_keys ||
            envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
            envelope.max_visible_keys < static_cast<std::uint32_t>(max_width)) {
            throw std::invalid_argument("gqa_attention workspace: invalid profile or interval");
        }
        return d128_workspace_capacity(envelope, batch_size, min_width, max_width);
    }
    (void)kv_heads_for_q_heads(q_heads, "gqa_attention workspace");
    if ((cache_dtype != DType::BF16 && cache_dtype != DType::I8) || batch_size <= 0 ||
        batch_size > kMaximumBatchSize || min_width <= 0 || max_width < min_width ||
        (batch_size > 1 && max_width > kMaximumVerifyTokens) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys < static_cast<std::uint32_t>(max_width)) {
        throw std::invalid_argument("gqa_attention workspace: invalid profile or interval");
    }

    const auto chunk_capacity = [&](std::int32_t width) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q_heads, width, cache_dtype, envelope);
        WorkspaceLayoutBuilder layout;
        (void)allocate_small_t_workspace(layout, q_heads, width, splits, batch_size);
        return layout.peak_bytes(1);
    };
    const auto exact_capacity = [&](std::int32_t width) {
        const detail::GqaAttentionRoute route =
            detail::gqa_attention_resolve_route(q_heads, width, batch_size, envelope);
        if (route == detail::GqaAttentionRoute::Prompt) { return std::size_t{0}; }
        if (route == detail::GqaAttentionRoute::SmallT) { return chunk_capacity(width); }
        std::size_t maximum = 0;
        for (std::int32_t begin = 0; begin < width; begin += kSmallTChunkTokens) {
            maximum =
                std::max(maximum, chunk_capacity(std::min(kSmallTChunkTokens, width - begin)));
        }
        return maximum;
    };

    std::size_t maximum = 0;
    if (min_width <= kMaximumVerifyTokens) {
        const std::int32_t last = std::min(max_width, kMaximumVerifyTokens);
        for (std::int32_t width = min_width; width <= last; ++width) {
            maximum = std::max(maximum, exact_capacity(width));
        }
    }
    return maximum;
}

void gqa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                   const Tensor& valid_columns, const Tensor& kv_table_rows, float scale,
                   PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention";
    if (q.ne[0] == kD128HeadDim) {
        gqa_attention_d128(q, k, v, positions, valid_columns, kv_table_rows, scale, cache, envelope,
                           workspace, out, stream);
        return;
    }
    validate_batched_attention_tensors(q, positions, valid_columns, kv_table_rows, out, cache,
                                       envelope, scale, op);
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_attention: k/v must be BF16");
    }
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    const std::int32_t kv_heads = kv_heads_for_q_heads(q.ne[1], op);
    require_shape(k, kHeadDim, kv_heads, width, batch, op, "k");
    require_shape(v, kHeadDim, kv_heads, width, batch, op, "v");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");

    auto scope = workspace.scope();
    const detail::GqaAttentionRoute route =
        detail::gqa_attention_resolve_route(q.ne[1], width, batch, envelope);
    if (route == detail::GqaAttentionRoute::ChunkedSmallT) {
        launch_chunked_small_t(q, k, v, positions, valid_columns, kv_table_rows, scale, cache,
                               envelope, workspace, out, stream);
        return;
    }
    if (route == detail::GqaAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], width, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, kv_table_rows,
                                             scale, cache, envelope, 0, width, partial.acc,
                                             partial.m, partial.l, out, stream);
        return;
    }
    detail::gqa_attention_prompt_launch(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                        cache, out, stream);
}

void gqa_kv_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                   PagedKVLayerView cache, cudaStream_t stream) {
    constexpr const char* op = "gqa_kv_append";
    if (k.ne[0] == kD128HeadDim) {
        gqa_kv_append_d128(k, v, positions, cache, stream);
        return;
    }
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_kv_append: k/v must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("gqa_kv_append: positions must be I32");
    }
    const std::int32_t kv_heads = k.ne[1];
    require_kv_heads(kv_heads, op);
    const std::int32_t tokens = k.ne[2];
    if (tokens <= 0) { throw std::invalid_argument("gqa_kv_append: T must be positive"); }
    require_shape(k, kHeadDim, kv_heads, tokens, 1, op, "k");
    require_shape(v, kHeadDim, kv_heads, tokens, 1, op, "v");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    require_contiguous_nonnull(positions, op, "positions");
    const std::uint32_t capacity = validate_cache(cache, kv_heads, op);
    if (static_cast<std::uint32_t>(tokens) > capacity) {
        throw std::invalid_argument("gqa_kv_append: T exceeds KV cache capacity");
    }
    detail::gqa_kv_append_launch(k, v, positions, cache, stream);
}

void gqa_attention_cached(const Tensor& q, const Tensor& positions, float scale,
                          const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention_cached";
    if (q.ne[0] == kD128HeadDim) {
        gqa_attention_cached_d128(q, positions, scale, cache, envelope, workspace, out, stream);
        return;
    }
    validate_attention_tensors(q, positions, out, cache, envelope, scale, op);

    auto scope = workspace.scope();
    if (detail::gqa_attention_resolve_route(q.ne[1], q.ne[2], 1, envelope) ==
        detail::GqaAttentionRoute::ChunkedSmallT) {
        launch_cached_chunked_small_t(q, positions, scale, cache, envelope, workspace, out, stream);
        return;
    }
    if (detail::gqa_attention_uses_small_t(q.ne[2])) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], q.ne[2], cache.dtype, envelope);
        SmallTWorkspace partial = allocate_small_t_workspace(workspace, q.ne[1], q.ne[2], splits);
        detail::gqa_attention_cached_small_t_launch(q, positions, scale, cache, envelope,
                                                    partial.acc, partial.m, partial.l, out, stream);
        return;
    }
    detail::gqa_attention_prompt_attention_launch(q, positions, scale, cache, out, stream);
}

std::size_t gqa_attention_segmented_workspace_capacity_bytes(std::int32_t max_columns) {
    if (max_columns <= 0 ||
        static_cast<std::uint32_t>(max_columns) > kGqaAttentionMaximumVisibleKeys) {
        throw std::invalid_argument("gqa_attention_segmented workspace: invalid column interval");
    }
    std::size_t maximum = 0;
    for (std::int32_t columns = 1; columns <= max_columns; ++columns) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_segmented_workspace(layout, columns);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

std::size_t gqa_attention_segmented_workspace_capacity_bytes(std::int32_t q_heads,
                                                             DType cache_dtype,
                                                             std::int32_t max_columns) {
    if (q_heads == kSegmentedQHeads) {
        return gqa_attention_segmented_workspace_capacity_bytes(max_columns);
    }
    if (q_heads != kD128QHeads || (cache_dtype != DType::BF16 && cache_dtype != DType::I8) ||
        max_columns <= 0 ||
        static_cast<std::uint32_t>(max_columns) > kGqaAttentionMaximumVisibleKeys) {
        throw std::invalid_argument(
            "gqa_attention_segmented workspace: invalid profile or interval");
    }
    return d128_segmented_workspace_capacity(cache_dtype == DType::I8, max_columns);
}

void gqa_attention_segmented(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& segments, const Tensor& kv_table_rows,
                             std::int32_t prefix, float scale, PagedKVBatchLayerView cache,
                             WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention_segmented";
    if (q.ne[0] == kD128HeadDim) {
        gqa_attention_segmented_d128(q, k, v, segments, kv_table_rows, prefix, scale, cache,
                                     workspace, out, stream);
        return;
    }
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_attention_segmented: q/k/v/out must be BF16");
    }
    if (segments.dtype != DType::I32 || kv_table_rows.dtype != DType::I32) {
        throw std::invalid_argument("gqa_attention_segmented: segments/KV table rows must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument("gqa_attention_segmented: scale must be 1/sqrt(256)");
    }
    const std::int32_t columns        = q.ne[2];
    const std::int32_t segments_count = segments.ne[1];
    if (q.ne[1] != kSegmentedQHeads) {
        throw std::invalid_argument("gqa_attention_segmented: unsupported Q/KV head geometry");
    }
    if (columns <= 0 || segments_count <= 0 || segments_count > columns) {
        throw std::invalid_argument("gqa_attention_segmented: invalid N or segment count");
    }
    require_shape(q, kHeadDim, kSegmentedQHeads, columns, 1, op, "q");
    require_shape(k, kHeadDim, kSegmentedKVHeads, columns, 1, op, "k");
    require_shape(v, kHeadDim, kSegmentedKVHeads, columns, 1, op, "v");
    require_shape(segments, 2, segments_count, 1, 1, op, "segments");
    require_shape(kv_table_rows, 1, 1, 1, 1, op, "KV table rows");
    require_shape(out, kHeadDim, kSegmentedQHeads, columns, 1, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    require_contiguous_nonnull(segments, op, "segments");
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    require_contiguous_nonnull(out, op, "out");
    const std::uint32_t capacity = validate_batch_cache(cache, kSegmentedKVHeads, op);
    const std::int64_t end       = static_cast<std::int64_t>(prefix) + columns;
    if (prefix < 0 || static_cast<std::uint32_t>(prefix) > capacity ||
        end > kGqaAttentionMaximumVisibleKeys) {
        throw std::invalid_argument(
            "gqa_attention_segmented: prefix exceeds the KV row or prefix + N the visible keys");
    }

    auto scope                 = workspace.scope();
    SegmentedWorkspace partial = allocate_segmented_workspace(workspace, columns);
    detail::gqa_attention_segmented_launch(q, k, v, segments, kv_table_rows, prefix, scale, cache,
                                           partial.acc, partial.m, partial.l, out, stream);
}

} // namespace ninfer::ops
