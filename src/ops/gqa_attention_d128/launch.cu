#include "ops/gqa_attention_d128/launch.h"

#include "core/device.h"
#include "ops/gqa_attention_d128/append.cuh"
#include "ops/gqa_attention_d128/attention.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail::d128 {
namespace {

using ops::d128::AttentionParams;
using ops::d128::Source;
using ops::d128::SourceTraits;

constexpr std::int32_t kTargetCtas         = 256;
constexpr std::int32_t kMaxSplits          = 128;
constexpr std::int32_t kMaximumVerifyWidth = 16;

struct Layout {
    int warps;
    int columns;
};

Layout layout_for(std::int32_t batch, std::int32_t width) {
    if (width >= 5 || batch == 1 && width > 16) { return {8, 8}; }
    if (width >= 3) { return {4, 4}; }
    if (width == 2) { return {4, 2}; }
    return {4, 1};
}

// Split policy of a width: a column group with t live tiles splits them into runs of
// max(min_tiles, ceil(t / limit)) tiles. It depends on the width only, never on the batch, so a
// row's partition is the same in every batch. The kernel holds one CTA per SM, so the policy
// trades B=1 parallelism against extra waves and FP32 partial traffic at B=8 (RTX 4090):
//   paged, W <= 8:  runs of >= 4 tiles, at most 64 splits (2 CTAs per split: 128 at B=1);
//   paged, W <= 16: runs of >= 4 tiles, at most 32 splits (2 column groups: 128 CTAs at B=1);
//   ring:           a row spans at most 34 tiles; W=1 runs of 3 (11 splits), wider runs of 2.
// B=1 prefill chunks (W > 16) keep enough CTAs for the device until their column groups fill it.
struct SplitPolicy {
    std::int32_t min_tiles;
    std::int32_t limit;
};

SplitPolicy split_policy(KeySource source, std::int32_t width) {
    if (width <= kMaximumVerifyWidth) {
        if (source == KeySource::Ring) { return {width == 1 ? 3 : 2, 64}; }
        return {4, width <= 8 ? 64 : 32};
    }
    const std::int64_t ctas = static_cast<std::int64_t>(2) * ((width + 7) / 8);
    if (ctas >= kTargetCtas) { return {2, 1}; }
    return {2, static_cast<std::int32_t>(
                   std::min<std::int64_t>((kTargetCtas + ctas - 1) / ctas, kMaxSplits))};
}

template <Source Src, int Warps, int Columns, bool Segmented>
void launch_kernel(const AttentionParams& params, std::int32_t batch, cudaStream_t stream) {
    constexpr int Smem = SourceTraits<Src>::smem_bytes;
    static_assert(Warps / Columns == 1 || Warps * (16 * 128 + 32) * 4 <= Smem,
                  "merge buffer exceeds shared memory");
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(ops::d128::attention_kernel<Src, Warps, Columns, Segmented>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
        return true;
    }();
    (void)configured;
    const dim3 grid(static_cast<unsigned>(params.column_groups * params.split_capacity), 2,
                    static_cast<unsigned>(batch));
    ops::d128::attention_kernel<Src, Warps, Columns, Segmented>
        <<<grid, Warps * 32, Smem, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

template <Source Src, bool Segmented = false>
void dispatch(AttentionParams params, std::int32_t batch, const SplitWorkspace& workspace,
              Tensor& out, cudaStream_t stream) {
    const Layout layout  = layout_for(batch, params.width);
    params.columns       = layout.columns;
    params.column_groups = (params.width + layout.columns - 1) / layout.columns;
    const SplitPolicy policy =
        split_policy(Src == Source::Ring ? KeySource::Ring : KeySource::Paged, params.width);
    params.split_min_tiles = policy.min_tiles;
    params.split_limit     = policy.limit;
    if (params.split_capacity > 1) {
        params.partial_acc = static_cast<float*>(workspace.acc.data);
        params.partial_ml  = static_cast<float*>(workspace.ml.data);
    }
    if (layout.columns == 8) {
        launch_kernel<Src, 8, 8, Segmented>(params, batch, stream);
    } else if (layout.columns == 4) {
        launch_kernel<Src, 4, 4, Segmented>(params, batch, stream);
    } else if (layout.columns == 2) {
        launch_kernel<Src, 4, 2, Segmented>(params, batch, stream);
    } else {
        launch_kernel<Src, 4, 1, Segmented>(params, batch, stream);
    }
    if (params.split_capacity > 1) {
        const auto rows = static_cast<unsigned>(32 * params.width * batch);
        ops::d128::attention_split_reduce_kernel<Src, Segmented><<<rows, 128, 0, stream>>>(params);
        CUDA_CHECK(cudaGetLastError());
    }
}

AttentionParams common_params(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                              float scale, std::int32_t split_capacity, Tensor& out) {
    AttentionParams params{};
    params.q             = static_cast<const __nv_bfloat16*>(q.data);
    params.out           = static_cast<__nv_bfloat16*>(out.data);
    params.positions     = static_cast<const std::int32_t*>(positions.data);
    params.valid_columns = static_cast<const std::int32_t*>(valid_columns.data);
    params.width         = q.ne[2];
    params.split_capacity = split_capacity;
    params.scale_log2    = scale * 1.4426950408889634f;
    return params;
}

} // namespace

std::int32_t attention_columns(std::int32_t batch, std::int32_t width) {
    return layout_for(batch, width).columns;
}

std::int32_t split_capacity(KeySource source, std::int32_t width, std::uint32_t max_keys) {
    const SplitPolicy policy = split_policy(source, width);
    // Bounds every group's live tiles: ceil(max_keys / 64), plus one for a ring window that
    // straddles a tile boundary.
    const std::int64_t tiles = (static_cast<std::int64_t>(max_keys) + 63) / 64 + 1;
    return static_cast<std::int32_t>(
        std::min<std::int64_t>(policy.limit, (tiles + policy.min_tiles - 1) / policy.min_tiles));
}

void kv_append(const Tensor& k, const Tensor& v, const Tensor& positions,
               const Tensor& valid_columns, const std::int32_t* table_rows,
               const PagedPlanes& planes, cudaStream_t stream) {
    ops::d128::AppendParams params{};
    params.k              = static_cast<const __nv_bfloat16*>(k.data);
    params.v              = static_cast<const __nv_bfloat16*>(v.data);
    params.positions      = static_cast<const std::int32_t*>(positions.data);
    params.valid_columns  = static_cast<const std::int32_t*>(valid_columns.data);
    params.table_rows     = table_rows;
    params.block_tables   = planes.block_tables;
    params.table_stride   = planes.table_stride;
    params.width          = k.ne[2];
    params.units          = 2 * k.ne[2] * k.ne[3];
    params.k_pages        = planes.k_pages;
    params.v_pages        = planes.v_pages;
    params.k_meta         = static_cast<__half*>(planes.k_meta);
    params.v_meta         = static_cast<__half*>(planes.v_meta);
    const unsigned blocks = static_cast<unsigned>((params.units + 7) / 8);
    if (planes.fq4) {
        ops::d128::kv_append_kernel<true><<<blocks, 256, 0, stream>>>(params);
    } else {
        ops::d128::kv_append_kernel<false><<<blocks, 256, 0, stream>>>(params);
    }
    CUDA_CHECK(cudaGetLastError());
}

void paged_attention(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                     const std::int32_t* table_rows, const PagedPlanes& planes, float scale,
                     std::int32_t split_capacity, const SplitWorkspace& workspace, Tensor& out,
                     cudaStream_t stream) {
    AttentionParams params = common_params(q, positions, valid_columns, scale, split_capacity, out);
    params.k_pages         = planes.k_pages;
    params.v_pages         = planes.v_pages;
    params.k_meta          = static_cast<const __half*>(planes.k_meta);
    params.v_meta          = static_cast<const __half*>(planes.v_meta);
    params.block_tables    = planes.block_tables;
    params.table_stride    = planes.table_stride;
    params.table_rows      = table_rows;
    if (planes.fq4) {
        dispatch<Source::PagedFq4>(params, q.ne[3], workspace, out, stream);
    } else {
        dispatch<Source::PagedBf16>(params, q.ne[3], workspace, out, stream);
    }
}

void ring_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                    const Tensor& valid_columns, const Tensor& lanes,
                    const CyclicKVCacheLayerView& ring, float scale, std::int32_t split_capacity,
                    const SplitWorkspace& workspace, Tensor& out, cudaStream_t stream) {
    AttentionParams params = common_params(q, positions, valid_columns, scale, split_capacity, out);
    params.ring_k          = static_cast<const __nv_bfloat16*>(ring.k.data);
    params.ring_v          = static_cast<const __nv_bfloat16*>(ring.v.data);
    params.ring_padded     = static_cast<std::int32_t>(ring.padded_capacity);
    params.lanes           = static_cast<const std::int32_t*>(lanes.data);
    params.segment_k       = static_cast<const __nv_bfloat16*>(k.data);
    params.segment_v       = static_cast<const __nv_bfloat16*>(v.data);
    dispatch<Source::Ring>(params, q.ne[3], workspace, out, stream);
}

namespace {

void set_segments(AttentionParams& params, const Segments& segments) {
    params.segments      = segments.table;
    params.segment_count = segments.count;
    params.prefix        = segments.prefix;
}

} // namespace

void segmented_paged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const Segments& segments, const std::int32_t* table_row,
                               const PagedPlanes& planes, const OwnPages& own, float scale,
                               std::int32_t split_capacity, const SplitWorkspace& workspace,
                               Tensor& out, cudaStream_t stream) {
    AttentionParams params = common_params(q, Tensor(), Tensor(), scale, split_capacity, out);
    set_segments(params, segments);
    params.k_pages      = planes.k_pages;
    params.v_pages      = planes.v_pages;
    params.k_meta       = static_cast<const __half*>(planes.k_meta);
    params.v_meta       = static_cast<const __half*>(planes.v_meta);
    params.block_tables = planes.block_tables;
    params.table_stride = planes.table_stride;
    params.table_rows   = table_row;
    params.segment_k    = static_cast<const __nv_bfloat16*>(k.data);
    params.segment_v    = static_cast<const __nv_bfloat16*>(v.data);
    if (!planes.fq4) {
        dispatch<Source::PagedBf16, true>(params, 1, workspace, out, stream);
        return;
    }
    // The own columns' fq4g32 records, exactly as A2 would store them.
    PagedPlanes own_planes{.k_pages = own.k_codes.data,
                           .v_pages = own.v_codes.data,
                           .k_meta  = own.k_meta.data,
                           .v_meta  = own.v_meta.data,
                           .fq4     = true};
    kv_append(k, v, Tensor(), Tensor(), nullptr, own_planes, stream);
    params.own_k_codes = static_cast<const std::uint8_t*>(own.k_codes.data);
    params.own_v_codes = static_cast<const std::uint8_t*>(own.v_codes.data);
    params.own_k_meta  = static_cast<const __half*>(own.k_meta.data);
    params.own_v_meta  = static_cast<const __half*>(own.v_meta.data);
    dispatch<Source::PagedFq4, true>(params, 1, workspace, out, stream);
}

void segmented_ring_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Segments& segments, const Tensor& lane,
                              const CyclicKVCacheLayerView& ring, float scale,
                              std::int32_t split_capacity, const SplitWorkspace& workspace,
                              Tensor& out, cudaStream_t stream) {
    AttentionParams params = common_params(q, Tensor(), Tensor(), scale, split_capacity, out);
    set_segments(params, segments);
    params.ring_k      = static_cast<const __nv_bfloat16*>(ring.k.data);
    params.ring_v      = static_cast<const __nv_bfloat16*>(ring.v.data);
    params.ring_padded = static_cast<std::int32_t>(ring.padded_capacity);
    params.lanes       = static_cast<const std::int32_t*>(lane.data);
    params.segment_k   = static_cast<const __nv_bfloat16*>(k.data);
    params.segment_v   = static_cast<const __nv_bfloat16*>(v.data);
    dispatch<Source::Ring, true>(params, 1, workspace, out, stream);
}

} // namespace ninfer::ops::detail::d128
