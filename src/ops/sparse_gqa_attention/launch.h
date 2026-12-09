#pragma once

// ninfer::ops::detail - private plan and launch prototypes of sparse_gqa_attention.

#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

enum class SparseGqaCodec : std::uint8_t { Bf16, Int8, Rk8v4, Rk4v4, Rk2v4E8 };

// Host plan of one call. queries_per_tile adjacent columns of one row share a CTA and stage the
// union of their selections; a single-query tile reads its selection directly. Each (tile, KV
// head) walks its entry list in `splits` contiguous parts, merged afterwards when splits > 1.
struct SparseGqaPlan {
    std::int32_t queries_per_tile = 1;
    std::int32_t tiles_per_row    = 1;
    std::int32_t splits           = 1;
    std::int32_t entry_capacity   = 0; // union entries one tile may hold
    bool direct                   = true;
};

SparseGqaPlan sparse_gqa_plan(std::int32_t batch_size, std::int32_t width);

struct SparseGqaArguments {
    const void* q             = nullptr; // BF16 [256,16,T,B]
    const void* gate          = nullptr; // BF16 [256,16,T,B]
    const std::int32_t* positions     = nullptr; // [T,B]
    const std::int32_t* valid_columns = nullptr; // [B] or null
    const std::int32_t* table_rows    = nullptr; // [B]
    const std::int32_t* group_ids     = nullptr; // [512,T,B]
    const std::int32_t* group_counts  = nullptr; // [T,B]
    const std::int32_t* block_tables  = nullptr; // [logical_pages, rows]
    std::int32_t table_stride         = 0;       // logical pages per row
    const void* k_pages       = nullptr;
    const void* v_pages       = nullptr;
    const void* k_scales      = nullptr;
    const void* v_scales      = nullptr;
    std::int32_t width        = 0; // T
    std::int32_t batch        = 0; // B
    float scale               = 0.0f;
    // Workspace.
    std::int32_t* union_counts = nullptr; // [tiles]
    // [entry_capacity, tiles] (page * 16 + group % 16, membership bit 8 * cell + query)
    int2* union_entries        = nullptr;
    float* partial_acc         = nullptr; // [256, splits, 16*T*B]: row (h + 16*column) major
    float* partial_ml          = nullptr; // [2, splits, 16*T*B]: (max, sum) in log2 units
    void* out                  = nullptr; // BF16 [256,16,T,B]
};

struct SparseGqaBranch : SparseGqaArguments {
    const int* segments;
    int segment_count, prefix;
    const void *local_k, *local_v; // packed BF16, or FP16 in the cache operand basis
};

void sparse_gqa_branch_launch(SparseGqaCodec codec, SparseGqaBranch args, const Tensor& k,
                              const Tensor& v, cudaStream_t stream);

void sparse_gqa_append_launch(const Tensor& k, const Tensor& v, const SparseGqaArguments& args,
                              PagedKVBatchLayerView cache, SparseGqaCodec codec,
                              cudaStream_t stream);

void sparse_gqa_union_launch(const SparseGqaPlan& plan, const SparseGqaArguments& args,
                             std::int32_t group_capacity, cudaStream_t stream);

template <SparseGqaCodec Codec>
void sparse_gqa_attention_launch(const SparseGqaPlan& plan, const SparseGqaArguments& args,
                                 cudaStream_t stream);

void sparse_gqa_merge_launch(const SparseGqaPlan& plan, const SparseGqaArguments& args, bool rotate_v,
                             cudaStream_t stream);

} // namespace ninfer::ops::detail
