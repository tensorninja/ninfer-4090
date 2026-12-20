#pragma once

// Private launch interface of the head-128, group-16 causal GQA routes shared by the paged
// gqa_attention entries and causal_swa. Wrappers validate; these functions only launch.

#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::d128 {

// Columns of one CTA for a (B, W) call; also fixes the warp layout.
[[nodiscard]] std::int32_t attention_columns(std::int32_t batch, std::int32_t width);

enum class KeySource { Paged, Ring };

// Grid split capacity of a launch whose rows each span at most `max_keys` keys (the causal
// visible keys, or the window plus W for the ring route). The split count of each column group is
// chosen on the device from that group's own tiles and the width's policy, never from this
// capacity, so the capacity only sizes the grid and the workspace.
[[nodiscard]] std::int32_t split_capacity(KeySource source, std::int32_t width,
                                          std::uint32_t max_keys);

struct SplitWorkspace {
    Tensor acc; // FP32 [128, split capacity, rows]
    Tensor ml;  // FP32 [2, split capacity, rows]
};

template <class Allocator>
SplitWorkspace allocate_split_workspace(Allocator& workspace, std::int32_t batch,
                                        std::int32_t width, std::int32_t split_capacity) {
    if (split_capacity <= 1) { return {}; }
    const std::int32_t rows = 32 * width * batch;
    return {workspace.alloc(DType::FP32, {128, split_capacity, rows}),
            workspace.alloc(DType::FP32, {2, split_capacity, rows})};
}

struct PagedPlanes {
    void* k_pages                    = nullptr;
    void* v_pages                    = nullptr;
    void* k_meta                     = nullptr;
    void* v_meta                     = nullptr;
    bool fq4                         = false;
    const std::int32_t* block_tables = nullptr;
    std::int32_t table_stride        = 0;
};

// Writes the valid columns of k/v [128,2,W,B] into the pages (BF16 copy or fq4g32 encode).
void kv_append(const Tensor& k, const Tensor& v, const Tensor& positions,
               const Tensor& valid_columns, const std::int32_t* table_rows,
               const PagedPlanes& planes, cudaStream_t stream);

// Causal attention of q [128,32,W,B] over the paged history [0, p] of each column.
void paged_attention(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                     const std::int32_t* table_rows, const PagedPlanes& planes, float scale,
                     std::int32_t split_capacity, const SplitWorkspace& workspace, Tensor& out,
                     cudaStream_t stream);

// Causal sliding-window attention over a cyclic ring plus the call's own K/V segment.
void ring_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                    const Tensor& valid_columns, const Tensor& lanes,
                    const CyclicKVCacheLayerView& ring, float scale, std::int32_t split_capacity,
                    const SplitWorkspace& workspace, Tensor& out, cudaStream_t stream);

// Segmented calls: N columns of one lane split into segments (device I32 [2,S] of (c_s, T_s)),
// each continuing the lane's `prefix` committed keys on its own.
struct Segments {
    const std::int32_t* table = nullptr;
    std::int32_t count        = 0;
    std::int32_t prefix       = 0;
};

// Private fq4g32 pages of the own columns: column c at page c/64, slot c%64.
struct OwnPages {
    Tensor k_codes, v_codes; // U8 [64,64,2,pages]
    Tensor k_meta, v_meta;   // FP16 [8,64,2,pages]
};

template <class Allocator>
OwnPages allocate_own_pages(Allocator& workspace, std::int32_t columns) {
    const std::int32_t pages = (columns + 63) / 64;
    return {workspace.alloc(DType::U8, {64, 64, 2, pages}),
            workspace.alloc(DType::U8, {64, 64, 2, pages}),
            workspace.alloc(DType::FP16, {8, 64, 2, pages}),
            workspace.alloc(DType::FP16, {8, 64, 2, pages})};
}

// Attention of q [128,32,N] over the paged history [0, prefix) and the own BF16 k/v [128,2,N]
// columns of its segment. An fq4 cache first encodes k/v into `own` (ignored for BF16).
void segmented_paged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const Segments& segments, const std::int32_t* table_row,
                               const PagedPlanes& planes, const OwnPages& own, float scale,
                               std::int32_t split_capacity, const SplitWorkspace& workspace,
                               Tensor& out, cudaStream_t stream);

// Sliding-window attention of q [128,32,N] over the ring of lane[0] and the own columns.
void segmented_ring_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Segments& segments, const Tensor& lane,
                              const CyclicKVCacheLayerView& ring, float scale,
                              std::int32_t split_capacity, const SplitWorkspace& workspace,
                              Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail::d128
