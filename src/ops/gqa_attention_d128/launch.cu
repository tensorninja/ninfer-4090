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

constexpr std::int32_t kTargetCtas       = 256;
constexpr std::int32_t kMaxSplits        = 128;
constexpr std::int32_t kMinTilesPerSplit = 2;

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

template <Source Src, int Warps, int Columns>
void launch_kernel(const AttentionParams& params, std::int32_t batch, cudaStream_t stream) {
    constexpr int Smem = SourceTraits<Src>::smem_bytes;
    static_assert(Warps / Columns == 1 || Warps * (16 * 128 + 32) * 4 <= Smem,
                  "merge buffer exceeds shared memory");
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(ops::d128::attention_kernel<Src, Warps, Columns>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
        return true;
    }();
    (void)configured;
    const dim3 grid(static_cast<unsigned>(params.column_groups * params.splits), 2,
                    static_cast<unsigned>(batch));
    ops::d128::attention_kernel<Src, Warps, Columns><<<grid, Warps * 32, Smem, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

template <Source Src>
void dispatch(AttentionParams params, std::int32_t batch, const SplitWorkspace& workspace,
              Tensor& out, cudaStream_t stream) {
    const Layout layout  = layout_for(batch, params.width);
    params.column_groups = (params.width + layout.columns - 1) / layout.columns;
    if (params.splits > 1) {
        params.partial_acc = static_cast<float*>(workspace.acc.data);
        params.partial_ml  = static_cast<float*>(workspace.ml.data);
    }
    if (layout.columns == 8) {
        launch_kernel<Src, 8, 8>(params, batch, stream);
    } else if (layout.columns == 4) {
        launch_kernel<Src, 4, 4>(params, batch, stream);
    } else if (layout.columns == 2) {
        launch_kernel<Src, 4, 2>(params, batch, stream);
    } else {
        launch_kernel<Src, 4, 1>(params, batch, stream);
    }
    if (params.splits > 1) {
        const auto rows = static_cast<unsigned>(32 * params.width * batch);
        ops::d128::attention_split_reduce_kernel<<<rows, 128, 0, stream>>>(
            params.partial_acc, params.partial_ml, params.valid_columns, params.width,
            params.splits, static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
    }
}

AttentionParams common_params(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                              float scale, std::int32_t splits, Tensor& out) {
    AttentionParams params{};
    params.q             = static_cast<const __nv_bfloat16*>(q.data);
    params.out           = static_cast<__nv_bfloat16*>(out.data);
    params.positions     = static_cast<const std::int32_t*>(positions.data);
    params.valid_columns = static_cast<const std::int32_t*>(valid_columns.data);
    params.width         = q.ne[2];
    params.splits        = splits;
    params.scale_log2    = scale * 1.4426950408889634f;
    return params;
}

} // namespace

std::int32_t attention_columns(std::int32_t batch, std::int32_t width) {
    return layout_for(batch, width).columns;
}

std::int32_t attention_splits(std::int32_t batch, std::int32_t width, std::uint32_t max_keys) {
    const Layout layout = layout_for(batch, width);
    const std::int64_t ctas =
        static_cast<std::int64_t>(2) * batch * ((width + layout.columns - 1) / layout.columns);
    if (ctas >= kTargetCtas) { return 1; }
    const std::int64_t tiles    = (static_cast<std::int64_t>(max_keys) + 63) / 64 + 1;
    const std::int64_t by_tiles = std::max<std::int64_t>(1, tiles / kMinTilesPerSplit);
    const std::int64_t wanted   = (kTargetCtas + ctas - 1) / ctas;
    return static_cast<std::int32_t>(std::min<std::int64_t>({wanted, by_tiles, kMaxSplits}));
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
                     std::int32_t splits, const SplitWorkspace& workspace, Tensor& out,
                     cudaStream_t stream) {
    AttentionParams params = common_params(q, positions, valid_columns, scale, splits, out);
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
                    const CyclicKVCacheLayerView& ring, float scale, std::int32_t splits,
                    const SplitWorkspace& workspace, Tensor& out, cudaStream_t stream) {
    AttentionParams params = common_params(q, positions, valid_columns, scale, splits, out);
    params.ring_k          = static_cast<const __nv_bfloat16*>(ring.k.data);
    params.ring_v          = static_cast<const __nv_bfloat16*>(ring.v.data);
    params.ring_padded     = static_cast<std::int32_t>(ring.padded_capacity);
    params.lanes           = static_cast<const std::int32_t*>(lanes.data);
    params.segment_k       = static_cast<const __nv_bfloat16*>(k.data);
    params.segment_v       = static_cast<const __nv_bfloat16*>(v.data);
    dispatch<Source::Ring>(params, q.ne[3], workspace, out, stream);
}

} // namespace ninfer::ops::detail::d128
