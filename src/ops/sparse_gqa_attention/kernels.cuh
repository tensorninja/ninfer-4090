#pragma once

// ninfer::ops - sparse grouped-query attention kernels (16 query heads over 2 KV heads, d=256).
//
// One CTA owns (query tile, KV head, split). A query tile is one column, which reads its
// selection list directly, or 2/4/8 adjacent columns of one row, which walk the ascending union
// of their selections built by sgqa_union_kernel. Every union entry is a four-position group
// with one membership bit per (cell, query), so each staged K/V group is shared by every query
// of the tile and the per-query position sets are applied as score masks (the design of the
// query-tile block union in Neroued-ninfer src/ops/softmax_attention/qsa/sparse_gqa and basalt
// src/models/qwen4exp/kernels/qsa_prompt_union.cu, re-derived for sm_89 mma.sync/cp.async).
//
// Entries are staged 8 groups (32 keys) at a time through a cp.async ring (see Pipeline). Each
// union entry carries its resolved page address and a direct tile resolves its list up front,
// so staging never waits on the block table. Quantized caches stage their codes and scales and
// decode them on chip into an FP16 tile with the shared codec device code; BF16 caches stage
// BF16 directly. Four warps split the CTA rows into 16-row
// MMA tiles and, when there are fewer than four row tiles, the staged keys into slices; the
// slices merge in shared memory. A split writes an FP32 partial that sgqa_merge_kernel folds.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/e8_root_codec.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_kv_encode.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/sparse_gqa_attention/launch.h"
#include "ops/common/packed_segments.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sparse_gqa {

using detail::SparseGqaArguments;
using detail::SparseGqaCodec;

inline constexpr int kHeadDim      = 256;
inline constexpr int kQHeads       = 16;
inline constexpr int kKVHeads      = 2;
inline constexpr int kGroupHeads   = 8;
inline constexpr int kMaxGroups    = 512;
inline constexpr int kStageEntries = 8;
inline constexpr int kStageKeys    = 32;
inline constexpr int kThreads      = 128;
inline constexpr int kWarps        = 4;
// A direct list (512 groups plus the tail group) rounded up to whole stages.
inline constexpr int kDirectMetaEntries =
    ((kMaxGroups + 1 + kStageEntries - 1) / kStageEntries) * kStageEntries;
inline constexpr float kLog2E      = 1.4426950408889634074f;

// Shared memory of the epilogue: per-warp unnormalized output rows plus their max and sum.
inline constexpr int kEpilogueBytes = kWarps * 16 * kHeadDim * 4 + 2 * kWarps * 16 * 4;

template <SparseGqaCodec C>
struct CodecTraits {
    static constexpr bool kQuantized = C != SparseGqaCodec::Bf16;
    static constexpr bool kRotated   = C == SparseGqaCodec::Rk8v4 || C == SparseGqaCodec::Rk4v4 ||
                                     C == SparseGqaCodec::Rk2v4E8;
    static constexpr bool kPackedK = C == SparseGqaCodec::Rk4v4;
    static constexpr bool kE8K     = C == SparseGqaCodec::Rk2v4E8;
    static constexpr bool kPackedV = kRotated;
    static constexpr int kKRowBytes =
        !kQuantized ? 2 * kHeadDim : (kE8K ? kHeadDim / 4 : (kPackedK ? kHeadDim / 2 : kHeadDim));
    static constexpr int kVRowBytes = !kQuantized ? 2 * kHeadDim : (kPackedV ? kHeadDim / 2 : kHeadDim);
    // Raw staging of one stage: codes then the four FP16 group scales of K and of V per key.
    static constexpr int kRawStageBytes = kStageKeys * (kKRowBytes + kVRowBytes + 16);
    static constexpr int kTileBytes     = kStageKeys * kHeadDim * 2;
};

template <int Qt>
struct TileShape {
    static constexpr int kRows        = Qt * kGroupHeads;
    static constexpr int kRowsPad     = kRows < 16 ? 16 : kRows;
    static constexpr int kRowTiles    = kRowsPad / 16;
    static constexpr int kKeySlices   = kWarps / kRowTiles;
    static constexpr int kSliceKeys   = kStageKeys / kKeySlices;
    static constexpr int kQueryBytes  = kRowsPad * kHeadDim * 2;
    static_assert(kWarps % kRowTiles == 0);
};

// Staging pipeline. BF16 stages land in a double-buffered K/V tile, so loads run one stage
// ahead. Quantized stages land as compact codes and decode into one FP16 tile; for the short
// query tiles of decode and verify, where staging latency dominates, the codes run two stages
// ahead in a three-buffer ring (wider query tiles keep one stage to fit shared memory).
template <SparseGqaCodec C, int Qt>
struct Pipeline {
    using Traits                     = CodecTraits<C>;
    static constexpr int kAhead      = Traits::kQuantized && Qt <= 2 ? 2 : 1;
    static constexpr int kBuffers    = kAhead + 1;
    static constexpr int kMetaRing   = kAhead + 2; // union metadata: prefetched kAhead + 1 ahead
    static constexpr int kStagingBytes =
        Traits::kQuantized ? 2 * Traits::kTileBytes + kBuffers * Traits::kRawStageBytes
                           : kBuffers * 2 * Traits::kTileBytes;
    static constexpr int kRegionBytes =
        kStagingBytes > kEpilogueBytes ? kStagingBytes : kEpilogueBytes;
};

template <SparseGqaCodec C, int Qt>
constexpr int attention_smem_bytes() {
    return TileShape<Qt>::kQueryBytes + Pipeline<C, Qt>::kRegionBytes;
}

__device__ __forceinline__ int swz(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ float sigmoid_fp32(float x) { return 1.0f / (1.0f + expf(-x)); }

template <bool Half>
__device__ __forceinline__ unsigned pack2(float lo, float hi) {
    if constexpr (Half) {
        const __half2 h = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const unsigned*>(&h);
    } else {
        return pack_bf16x2(lo, hi);
    }
}

template <bool Half>
__device__ __forceinline__ void mma_k16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    if constexpr (Half) {
        mma_f16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
    } else {
        mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
    }
}

template <bool Half>
__device__ __forceinline__ void mma_k8(float* c, unsigned a0, unsigned a1, unsigned b0) {
    if constexpr (Half) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(b0));
    } else {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(b0));
    }
}

// Eight codes of one 8-dimension chunk times its group scale, rounded once to FP16.
__device__ __forceinline__ int4 codes_to_half8(const std::int8_t* codes, float scale) {
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h = __floats2half2_rn(static_cast<float>(codes[2 * i]) * scale,
                                            static_cast<float>(codes[2 * i + 1]) * scale);
        packed[i] = *reinterpret_cast<const unsigned*>(&h);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

// Number of valid columns of row b.
__device__ __forceinline__ int valid_limit(const SparseGqaArguments& a, int b) {
    if (a.valid_columns == nullptr) { return a.width; }
    const int n = a.valid_columns[b];
    return n < a.width ? (n > 0 ? n : 0) : a.width;
}

// A staged group is addressed by its physical page and its group slot within the page (16
// four-position groups per 64-position page): page * 16 + g % 16.
__device__ __forceinline__ int entry_address(int page, int g) { return page * 16 + (g & 15); }

// Membership bits of the tail cells 4C + c, c < p + 1 - 4C, for query bit 0.
__device__ __forceinline__ unsigned tail_cells(int p, int c_groups) {
    const int cells = p + 1 - 4 * c_groups;
    return (cells > 0 ? 0x1u : 0u) | (cells > 1 ? 0x100u : 0u) | (cells > 2 ? 0x10000u : 0u);
}

// ---------------------------------------------------------------------------------------------
// Union of the selections of Qt adjacent columns: ascending groups with membership bit
// 8 * cell + query. Smem: bitmap[words], word offsets[words], masks[entry_capacity].
template <int Qt>
__global__ __launch_bounds__(256) void sgqa_union_kernel(SparseGqaArguments a, int tiles_per_row,
                                                         int entry_capacity, int word_capacity) {
    extern __shared__ __align__(16) unsigned char union_smem[];
    unsigned* bitmap = reinterpret_cast<unsigned*>(union_smem);
    int* offsets     = reinterpret_cast<int*>(bitmap + word_capacity);
    unsigned* masks  = reinterpret_cast<unsigned*>(offsets + word_capacity);
    __shared__ int q_pos[Qt], q_groups[Qt], q_count[Qt];
    __shared__ int warp_total[8];
    __shared__ int s_total;

    const int tid   = static_cast<int>(threadIdx.x);
    const int tile  = static_cast<int>(blockIdx.x);
    const int b     = tile / tiles_per_row;
    const int t0    = (tile - b * tiles_per_row) * Qt;
    const int limit = valid_limit(a, b);
    if (tid < Qt) {
        const int t = t0 + tid;
        int p = -1, c = 0, n = 0;
        if (t < limit) {
            const int column = t + a.width * b;
            p                = a.positions[column];
            c                = (p + 1) >> 2;
            n                = a.group_counts[column];
            n                = n < 0 ? 0 : (n > kMaxGroups ? kMaxGroups : n);
        }
        q_pos[tid]    = p;
        q_groups[tid] = c;
        q_count[tid]  = n;
    }
    __syncthreads();
    int max_group = -1;
#pragma unroll
    for (int q = 0; q < Qt; ++q) {
        if (q_pos[q] >= 0) { max_group = max(max_group, q_groups[q]); }
    }
    int2* entries = a.union_entries + static_cast<std::int64_t>(tile) * entry_capacity;
    if (max_group < 0) {
        if (tid == 0) { a.union_counts[tile] = 0; }
        return;
    }
    const int words = (max_group >> 5) + 1;
    for (int w = tid; w < words; w += 256) { bitmap[w] = 0u; }
    __syncthreads();

    for (int idx = tid; idx < Qt * kMaxGroups; idx += 256) {
        const int q = idx / kMaxGroups;
        const int i = idx - q * kMaxGroups;
        if (i < q_count[q]) {
            const int g = a.group_ids[i + static_cast<std::int64_t>(kMaxGroups) *
                                              (t0 + q + static_cast<std::int64_t>(a.width) * b)];
            if (g >= 0 && g < q_groups[q]) { atomicOr(&bitmap[g >> 5], 1u << (g & 31)); }
        }
    }
    if (tid < Qt && q_pos[tid] >= 0 && tail_cells(q_pos[tid], q_groups[tid]) != 0u) {
        const int g = q_groups[tid];
        atomicOr(&bitmap[g >> 5], 1u << (g & 31));
    }
    __syncthreads();

    // Exclusive prefix popcount over the words, one contiguous chunk per thread.
    const int per   = (words + 255) / 256;
    const int begin = tid * per;
    const int end   = min(words, begin + per);
    int local       = 0;
    for (int w = begin; w < end; ++w) { local += __popc(bitmap[w]); }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inclusive  = local;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) { inclusive += other; }
    }
    if (lane == 31) { warp_total[warp] = inclusive; }
    __syncthreads();
    int warp_base = 0;
    for (int w = 0; w < warp; ++w) { warp_base += warp_total[w]; }
    if (tid == 255) { s_total = warp_base + inclusive; }
    int running = warp_base + inclusive - local;
    for (int w = begin; w < end; ++w) {
        offsets[w] = running;
        running += __popc(bitmap[w]);
    }
    __syncthreads();
    const int total = s_total;
    for (int e = tid; e < total; e += 256) { masks[e] = 0u; }
    for (int w = begin; w < end; ++w) {
        unsigned bits = bitmap[w];
        int out       = offsets[w];
        while (bits != 0u) {
            entries[out].x = w * 32 + __ffs(bits) - 1;
            ++out;
            bits &= bits - 1u;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < Qt * kMaxGroups; idx += 256) {
        const int q = idx / kMaxGroups;
        const int i = idx - q * kMaxGroups;
        if (i < q_count[q]) {
            const int g = a.group_ids[i + static_cast<std::int64_t>(kMaxGroups) *
                                              (t0 + q + static_cast<std::int64_t>(a.width) * b)];
            if (g >= 0 && g < q_groups[q]) {
                const int rank =
                    offsets[g >> 5] + __popc(bitmap[g >> 5] & ((1u << (g & 31)) - 1u));
                atomicOr(&masks[rank], 0x01010101u << q);
            }
        }
    }
    if (tid < Qt && q_pos[tid] >= 0) {
        const unsigned cells = tail_cells(q_pos[tid], q_groups[tid]);
        if (cells != 0u) {
            const int g    = q_groups[tid];
            const int rank = offsets[g >> 5] + __popc(bitmap[g >> 5] & ((1u << (g & 31)) - 1u));
            atomicOr(&masks[rank], cells << tid);
        }
    }
    __syncthreads();
    // Resolve each group to its staged address; the block's own global writes are visible here.
    const std::int32_t* block_table =
        a.block_tables + static_cast<std::int64_t>(a.table_rows[b]) * a.table_stride;
    for (int e = tid; e < total; e += 256) {
        const int g = entries[e].x;
        entries[e]  = make_int2(entry_address(block_table[g >> 4], g), static_cast<int>(masks[e]));
    }
    if (tid == 0) { a.union_counts[tile] = total; }
}

// ---------------------------------------------------------------------------------------------
template <SparseGqaCodec C, int Qt, class Args = SparseGqaArguments>
__global__ __launch_bounds__(kThreads) void sgqa_attention_kernel(Args a, int tiles_per_row,
                                                                  int splits, int entry_capacity) {
    constexpr bool branch        = std::is_same_v<Args, detail::SparseGqaBranch>;
    using Traits                 = CodecTraits<C>;
    using Shape                  = TileShape<Qt>;
    using Pipe                   = Pipeline<C, Qt>;
    constexpr int kAhead         = Pipe::kAhead;
    constexpr bool kHalf         = Traits::kQuantized;
    constexpr bool kDirect       = Qt == 1;
    constexpr int kRowTiles      = Shape::kRowTiles;
    constexpr int kKeySlices     = Shape::kKeySlices;
    constexpr int kSliceKeys     = Shape::kSliceKeys;
    constexpr int kSliceTiles    = kSliceKeys / 8;
    constexpr int kTileElems     = kStageKeys * kHeadDim;
    constexpr unsigned kFullMask = 0xffffffffu;
    using Elem                   = std::conditional_t<kHalf, __half, __nv_bfloat16>;

    extern __shared__ __align__(16) unsigned char smem[];
    Elem* q_s              = reinterpret_cast<Elem*>(smem);
    unsigned char* region  = smem + Shape::kQueryBytes;
    // Staged-entry metadata (address, membership). A direct tile resolves its whole split range
    // up front; a union tile keeps a ring of kAhead + 2 stages, prefetched kAhead + 1 ahead.
    constexpr int kMetaEntries = kDirect ? kDirectMetaEntries : Pipe::kMetaRing * kStageEntries;
    __shared__ int meta_addr[kMetaEntries];
    __shared__ unsigned meta_mask[kMetaEntries];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const int tile  = static_cast<int>(blockIdx.x);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    const int b     = tile / tiles_per_row;
    const int t0    = (tile - b * tiles_per_row) * Qt;
    const int T     = a.width;
    const int limit = valid_limit(a, b);

    // Entry list of this tile and this split's part of it.
    int first = 0;
    if constexpr (branch)
        first = a.segments[2 * detail::packed_segment(a.segments, a.segment_count, t0)];
    int list_length = 0;
    int d_pos = 0, d_groups = 0, d_count = 0;
    const std::int32_t* d_ids = nullptr;
    if constexpr (kDirect) {
        if (t0 < limit) {
            const int column = t0 + T * b;
            if constexpr (branch)
                d_pos = a.prefix + t0 - first;
            else
                d_pos = a.positions[column];
            d_groups         = (d_pos + 1) >> 2;
            d_count          = a.group_counts[column];
            d_count          = d_count < 0 ? 0 : (d_count > kMaxGroups ? kMaxGroups : d_count);
            d_ids            = a.group_ids + static_cast<std::int64_t>(kMaxGroups) * column;
            list_length      = d_count + 1;
        }
    } else {
        list_length = a.union_counts[tile];
    }
    const int share       = (list_length + splits - 1) / splits;
    const int per_split   = ((share + kStageEntries - 1) / kStageEntries) * kStageEntries;
    const int entry_begin = split * per_split;
    const int entry_end   = min(list_length, entry_begin + per_split);
    const int stages =
        entry_begin < entry_end ? (entry_end - entry_begin + kStageEntries - 1) / kStageEntries : 0;
    const std::int32_t* block_table =
        kDirect && stages > 0
            ? a.block_tables + static_cast<std::int64_t>(a.table_rows[b]) * a.table_stride
            : nullptr;
    const int2* union_entries =
        kDirect ? nullptr : a.union_entries + static_cast<std::int64_t>(tile) * entry_capacity;

    const int rt        = warp % kRowTiles;
    const int ks        = warp / kRowTiles;
    const int key0      = ks * kSliceKeys;
    const int row0      = rt * 16 + gid;
    const int row1      = row0 + 8;
    const int query0    = row0 >> 3;
    const int query1    = row1 >> 3;
    const float scale2  = a.scale * kLog2E;

    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f; }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    if (stages > 0) {
        // Q tile: row r is query r / 8, head kvh * 8 + r % 8; invalid and padding rows are zero.
        const auto* q = static_cast<const __nv_bfloat16*>(a.q);
        if constexpr (Traits::kRotated) {
            for (int unit = warp; unit < Shape::kRowsPad * 4; unit += kWarps) {
                const int r     = unit >> 2;
                const int group = unit & 3;
                const int t     = t0 + (r >> 3);
                float x0 = 0.0f, x1 = 0.0f;
                if (r < Shape::kRows && t < limit) {
                    const std::int64_t base =
                        kHeadDim * (kvh * kGroupHeads + (r & 7) +
                                    kQHeads * (t + static_cast<std::int64_t>(T) * b));
                    x0 = __bfloat162float(q[base + group * 64 + lane]);
                    x1 = __bfloat162float(q[base + group * 64 + lane + 32]);
                }
                gqa_kv_hadamard64(x0, x1, kFullMask);
                q_s[r * kHeadDim + swz(r, group * 64 + lane)]      = __float2half_rn(x0);
                q_s[r * kHeadDim + swz(r, group * 64 + lane + 32)] = __float2half_rn(x1);
            }
        } else {
            for (int chunk = tid; chunk < Shape::kRowsPad * 32; chunk += kThreads) {
                const int r = chunk >> 5;
                const int c = (chunk & 31) * 8;
                const int t = t0 + (r >> 3);
                int4 value  = make_int4(0, 0, 0, 0);
                if (r < Shape::kRows && t < limit) {
                    const std::int64_t base =
                        kHeadDim * (kvh * kGroupHeads + (r & 7) +
                                    kQHeads * (t + static_cast<std::int64_t>(T) * b));
                    value = load_vec<int4>(&q[base + c]);
                    if constexpr (kHalf) {
                        const auto* bf = reinterpret_cast<const __nv_bfloat162*>(&value);
                        unsigned h[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = __bfloat1622float2(bf[i]);
                            const __half2 hh = __floats2half2_rn(f.x, f.y);
                            h[i] = *reinterpret_cast<const unsigned*>(&hh);
                        }
                        value = make_int4(static_cast<int>(h[0]), static_cast<int>(h[1]),
                                          static_cast<int>(h[2]), static_cast<int>(h[3]));
                    }
                }
                store_vec(&q_s[r * kHeadDim + swz(r, c)], value);
            }
        }

        // First metadata entry of a stage.
        const auto meta_base = [](int stage) {
            return (kDirect ? stage : stage % Pipe::kMetaRing) * kStageEntries;
        };
        // Union entry i of this split, or an empty entry past its end.
        const auto union_entry = [&](int i) {
            const int e = entry_begin + i;
            return e < entry_end ? union_entries[e] : make_int2(0, 0);
        };
        if constexpr (kDirect) {
            for (int i = tid; i < stages * kStageEntries; i += kThreads) {
                const int e   = entry_begin + i;
                int address   = 0;
                unsigned mask = 0u;
                if (e < entry_end) {
                    int g = d_groups;
                    if (e < d_count) {
                        g             = d_ids[e];
                        const bool ok = g >= 0 && g < d_groups && (e == 0 || d_ids[e - 1] != g);
                        mask          = ok ? 0x01010101u : 0u;
                    } else {
                        mask = tail_cells(d_pos, d_groups);
                    }
                    if (mask != 0u) {
                        if constexpr (branch)
                            address = g;
                        else
                            address = entry_address(block_table[g >> 4], g);
                    }
                }
                meta_addr[i] = address;
                meta_mask[i] = mask;
            }
        } else {
            if (tid < (kAhead + 1) * kStageEntries) {
                const int2 entry = union_entry(tid);
                meta_addr[tid]   = entry.x;
                meta_mask[tid]   = static_cast<unsigned>(entry.y);
            }
        }

        const auto* k_bytes = static_cast<const unsigned char*>(a.k_pages);
        const auto* v_bytes = static_cast<const unsigned char*>(a.v_pages);
        // A selected group may straddle the state boundary. Resolve each live cell,
        // never the group as a whole; negative addresses denote ~packed_column.
        const auto group_address = [&](int entry, int cell) {
            int addr = meta_addr[entry];
            if constexpr (branch) {
                const int pos = addr * 4 + cell;
                if (pos >= a.prefix) return ~(first + (pos - a.prefix));
                return entry_address(block_table[addr >> 4], addr);
            } else
                return addr;
        };
        const auto issue    = [&](int stage) {
            const int base = meta_base(stage);
            const int buf  = stage % Pipe::kBuffers;
            if constexpr (!Traits::kQuantized) {
                Elem* kt = reinterpret_cast<Elem*>(region) + buf * 2 * kTileElems;
                Elem* vt = kt + kTileElems;
                for (int c = tid; c < 2 * kStageKeys * 32; c += kThreads) {
                    const int kv     = c >> 10;
                    const int key    = (c >> 5) & 31;
                    const int ch     = c & 31;
                    const int entry  = base + (key >> 2);
                    const int cell   = key & 3;
                    Elem* dst        = (kv != 0 ? vt : kt) + key * kHeadDim + swz(key, ch * 8);
                    const unsigned member = (meta_mask[entry] >> (cell * 8)) & 0xffu;
                    if (member != 0u) {
                        const int addr = group_address(entry, cell);
                        if constexpr (branch) {
                            if (addr < 0) {
                                const auto* local =
                                    static_cast<const Elem*>(kv ? a.local_v : a.local_k);
                                cp_async<16, Cache::cg>(
                                    dst, local + (int64_t(~addr) * 2 + kvh) * 256 + ch * 8);
                                continue;
                            }
                        }
                        const auto offset = 2 * paged_kv_element_offset<kHeadDim, kKVHeads>(
                                                    addr >> 4, kvh, (addr & 15) * 4 + cell, ch * 8);
                        cp_async<16, Cache::cg>(dst, (kv ? v_bytes : k_bytes) + offset);
                    } else {
                        store_vec(dst, make_int4(0, 0, 0, 0));
                    }
                }
            } else {
                constexpr int kKChunks = Traits::kKRowBytes / 16;
                constexpr int kVChunks = Traits::kVRowBytes / 16;
                constexpr int kUnits   = kKChunks + kVChunks + 2;
                unsigned char* raw = region + 2 * Traits::kTileBytes + buf * Traits::kRawStageBytes;
                unsigned char* raw_k  = raw;
                unsigned char* raw_v  = raw_k + kStageKeys * Traits::kKRowBytes;
                unsigned char* raw_ks = raw_v + kStageKeys * Traits::kVRowBytes;
                unsigned char* raw_vs = raw_ks + kStageKeys * 8;
                const auto* k_scales  = static_cast<const unsigned char*>(a.k_scales);
                const auto* v_scales  = static_cast<const unsigned char*>(a.v_scales);
                for (int u = tid; u < kStageKeys * kUnits; u += kThreads) {
                    const int key   = u / kUnits;
                    const int w     = u - key * kUnits;
                    const int entry = base + (key >> 2);
                    const int cell  = key & 3;
                    const unsigned member = (meta_mask[entry] >> (cell * 8)) & 0xffu;
                    int addr              = meta_addr[entry];
                    if constexpr (branch) {
                        if (member) addr = group_address(entry, cell);
                        if (addr < 0) continue;
                    } // staged directly in decode
                    const int page = addr >> 4, off = ((addr & 15) << 2) + cell;
                    if (w < kKChunks) {
                        unsigned char* dst = raw_k + key * Traits::kKRowBytes + w * 16;
                        if (member != 0u) {
                            cp_async<16, Cache::cg>(
                                dst, k_bytes + paged_kv_element_offset<Traits::kKRowBytes, kKVHeads>(
                                                   page, kvh, off, w * 16));
                        } else {
                            store_vec(dst, make_int4(0, 0, 0, 0));
                        }
                    } else if (w < kKChunks + kVChunks) {
                        const int wv       = w - kKChunks;
                        unsigned char* dst = raw_v + key * Traits::kVRowBytes + wv * 16;
                        if (member != 0u) {
                            cp_async<16, Cache::cg>(
                                dst, v_bytes + paged_kv_element_offset<Traits::kVRowBytes, kKVHeads>(
                                                   page, kvh, off, wv * 16));
                        } else {
                            store_vec(dst, make_int4(0, 0, 0, 0));
                        }
                    } else {
                        const bool value   = w == kKChunks + kVChunks + 1;
                        unsigned char* dst = (value ? raw_vs : raw_ks) + key * 8;
                        if (member != 0u) {
                            cp_async<8>(dst, (value ? v_scales : k_scales) +
                                                 2 * paged_kv_element_offset<4, kKVHeads>(
                                                         page, kvh, off, 0));
                        } else {
                            store_vec(dst, make_int2(0, 0));
                        }
                    }
                }
            }
            cp_commit();
        };

        const auto decode = [&](int stage) {
            if constexpr (Traits::kQuantized) {
                const int buf               = stage % Pipe::kBuffers;
                const unsigned char* raw    = region + 2 * Traits::kTileBytes + buf * Traits::kRawStageBytes;
                const unsigned char* raw_k  = raw;
                const unsigned char* raw_v  = raw_k + kStageKeys * Traits::kKRowBytes;
                const __half* raw_ks        = reinterpret_cast<const __half*>(raw_v + kStageKeys * Traits::kVRowBytes);
                const __half* raw_vs        = raw_ks + kStageKeys * 4;
                Elem* kt                    = reinterpret_cast<Elem*>(region);
                Elem* vt                    = kt + kTileElems;
                for (int c = tid; c < 2 * kStageKeys * 32; c += kThreads) {
                    const int kv  = c >> 10;
                    const int key = (c >> 5) & 31;
                    const int ch  = c & 31;
                    if constexpr (branch) {
                        const int entry = meta_base(stage) + (key >> 2), cell = key & 3;
                        if ((meta_mask[entry] >> (8 * cell)) & 1u) {
                            int pos = meta_addr[entry] * 4 + cell;
                            if (pos >= a.prefix) {
                                const auto* local =
                                    static_cast<const Elem*>(kv ? a.local_v : a.local_k);
                                store_vec((kv ? vt : kt) + key * kHeadDim + swz(key, ch * 8),
                                          load_vec<int4>(
                                              local +
                                              (int64_t(first + pos - a.prefix) * 2 + kvh) * 256 +
                                              ch * 8));
                                continue;
                            }
                        }
                    }
                    std::int8_t codes[8];
                    float s = 0.0f;
                    if (kv == 0) {
                        s = __half2float(raw_ks[key * 4 + (ch >> 3)]);
                        const unsigned char* row = raw_k + key * Traits::kKRowBytes;
                        if constexpr (Traits::kE8K) {
                            e8_root_decode_8d_int8(row[2 * ch], row[2 * ch + 1], codes);
                        } else if constexpr (Traits::kPackedK) {
                            const uint2 u = gqa_kv_unpack_mr4x8(load_vec<unsigned>(row + 4 * ch));
                            store_vec(codes, u);
                        } else {
                            store_vec(codes, load_vec<int2>(row + 8 * ch));
                        }
                    } else {
                        s = __half2float(raw_vs[key * 4 + (ch >> 3)]);
                        const unsigned char* row = raw_v + key * Traits::kVRowBytes;
                        if constexpr (Traits::kPackedV) {
                            const uint2 u = gqa_kv_unpack_mr4x8(load_vec<unsigned>(row + 4 * ch));
                            store_vec(codes, u);
                        } else {
                            store_vec(codes, load_vec<int2>(row + 8 * ch));
                        }
                    }
                    store_vec((kv != 0 ? vt : kt) + key * kHeadDim + swz(key, ch * 8),
                              codes_to_half8(codes, s));
                }
            }
        };

        const int a_rowoff = (lane & 7) + (((lane >> 3) & 1) << 3);
        const int a_coloff = (lane >> 4) << 3;
        const int b_koff   = ((lane >> 3) & 1) << 3;

        const auto compute = [&](int stage) {
            const unsigned* masks = meta_mask + meta_base(stage);
            const int buf         = stage % Pipe::kBuffers;
            const Elem* kt = Traits::kQuantized ? reinterpret_cast<const Elem*>(region)
                                                : reinterpret_cast<const Elem*>(region) + buf * 2 * kTileElems;
            const Elem* vt = kt + kTileElems;

            // Skip a slice no query of this warp's rows attends.
            const int probe_key   = key0 + (lane % kSliceKeys);
            const unsigned probe  = masks[probe_key >> 2] >> ((probe_key & 3) * 8);
            const int warp_query0 = (rt * 16) >> 3;
            bool any              = ((probe >> warp_query0) & 1u) != 0u;
            if (warp_query0 + 1 < Qt) { any = any || ((probe >> (warp_query0 + 1)) & 1u) != 0u; }
            if (!__any_sync(kFullMask, any)) { return; }

            float s[kSliceTiles][4];
#pragma unroll
            for (int nt = 0; nt < kSliceTiles; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f; }
#pragma unroll
            for (int kk = 0; kk < kHeadDim / 16; ++kk) {
                unsigned a0, a1, a2, a3;
                const int arow = rt * 16 + a_rowoff;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&q_s[arow * kHeadDim + swz(arow, kk * 16 + a_coloff)]));
#pragma unroll
                for (int nt = 0; nt < kSliceTiles; ++nt) {
                    const int brow = key0 + nt * 8 + (lane & 7);
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(&kt[brow * kHeadDim + swz(brow, kk * 16 + b_koff)]));
                    mma_k16<kHalf>(s[nt], a0, a1, a2, a3, b0, b1);
                }
            }

            float max0 = -CUDART_INF_F, max1 = -CUDART_INF_F;
#pragma unroll
            for (int nt = 0; nt < kSliceTiles; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key        = key0 + nt * 8 + 2 * lid + e;
                    const unsigned cells = masks[key >> 2] >> ((key & 3) * 8);
                    const bool v0 = query0 < Qt && ((cells >> query0) & 1u) != 0u;
                    const bool v1 = query1 < Qt && ((cells >> query1) & 1u) != 0u;
                    s[nt][e]     = v0 ? s[nt][e] * scale2 : -CUDART_INF_F;
                    s[nt][2 + e] = v1 ? s[nt][2 + e] * scale2 : -CUDART_INF_F;
                    max0         = fmaxf(max0, s[nt][e]);
                    max1         = fmaxf(max1, s[nt][2 + e]);
                }
            }
            max0 = fmaxf(max0, __shfl_xor_sync(kFullMask, max0, 1));
            max0 = fmaxf(max0, __shfl_xor_sync(kFullMask, max0, 2));
            max1 = fmaxf(max1, __shfl_xor_sync(kFullMask, max1, 1));
            max1 = fmaxf(max1, __shfl_xor_sync(kFullMask, max1, 2));
            const float new0   = fmaxf(m0, max0);
            const float new1   = fmaxf(m1, max1);
            const float alpha0 = new0 == -CUDART_INF_F ? 1.0f : exp2_approx(m0 - new0);
            const float alpha1 = new1 == -CUDART_INF_F ? 1.0f : exp2_approx(m1 - new1);
            m0                 = new0;
            m1                 = new1;
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < kSliceTiles; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    s[nt][e]     = s[nt][e] == -CUDART_INF_F ? 0.0f : exp2_approx(s[nt][e] - new0);
                    s[nt][2 + e] = s[nt][2 + e] == -CUDART_INF_F ? 0.0f : exp2_approx(s[nt][2 + e] - new1);
                    sum0 += s[nt][e];
                    sum1 += s[nt][2 + e];
                }
            }
            l0 = l0 * alpha0 + sum0;
            l1 = l1 * alpha1 + sum1;
#pragma unroll
            for (int n = 0; n < 32; ++n) {
                o[n][0] *= alpha0;
                o[n][1] *= alpha0;
                o[n][2] *= alpha1;
                o[n][3] *= alpha1;
            }

            if constexpr (kSliceKeys == 8) {
                const unsigned pa0 = pack2<kHalf>(s[0][0], s[0][1]);
                const unsigned pa1 = pack2<kHalf>(s[0][2], s[0][3]);
                const int vrow     = key0 + (lane & 7);
#pragma unroll
                for (int n = 0; n < 32; ++n) {
                    unsigned b0, b1;
                    ldmatrix_x2_t(b0, b1, smem_addr(&vt[vrow * kHeadDim + swz(vrow, n * 8)]));
                    mma_k8<kHalf>(o[n], pa0, pa1, b0);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kSliceKeys / 16; ++j) {
                    const unsigned pa0 = pack2<kHalf>(s[2 * j][0], s[2 * j][1]);
                    const unsigned pa1 = pack2<kHalf>(s[2 * j][2], s[2 * j][3]);
                    const unsigned pa2 = pack2<kHalf>(s[2 * j + 1][0], s[2 * j + 1][1]);
                    const unsigned pa3 = pack2<kHalf>(s[2 * j + 1][2], s[2 * j + 1][3]);
                    const int vrow     = key0 + j * 16 + b_koff + (lane & 7);
#pragma unroll
                    for (int n = 0; n < 32; ++n) {
                        unsigned b0, b1;
                        ldmatrix_x2_t(b0, b1, smem_addr(&vt[vrow * kHeadDim + swz(vrow, n * 8)]));
                        mma_k16<kHalf>(o[n], pa0, pa1, pa2, pa3, b0, b1);
                    }
                }
            }
        };

        // Stages [0, kAhead) are in flight before the loop; iteration s issues stage s + kAhead
        // (an empty commit group past the end keeps the wait count uniform) and waits for s.
        __syncthreads();
#pragma unroll
        for (int stage = 0; stage < kAhead; ++stage) {
            if (stage < stages) {
                issue(stage);
            } else {
                cp_commit();
            }
        }
        for (int stage = 0; stage < stages; ++stage) {
            // Union metadata kAhead + 1 stages ahead: loaded now, published after this stage's
            // compute into the ring slot whose last reader (stage - 1) has passed a barrier.
            const int prefetched = stage + kAhead + 1;
            const bool prefetch  = !kDirect && tid < kStageEntries && prefetched < stages;
            int2 ahead           = make_int2(0, 0);
            if (prefetch) { ahead = union_entry(prefetched * kStageEntries + tid); }
            __syncthreads();
            if (stage + kAhead < stages) {
                issue(stage + kAhead);
            } else {
                cp_commit();
            }
            cp_wait<kAhead>();
            __syncthreads();
            if constexpr (Traits::kQuantized) {
                decode(stage);
                __syncthreads();
            }
            compute(stage);
            if (prefetch) {
                meta_addr[meta_base(prefetched) + tid] = ahead.x;
                meta_mask[meta_base(prefetched) + tid] = static_cast<unsigned>(ahead.y);
            }
        }
    }

    // Epilogue: fold the key slices of each row tile, then normalize, rotate back and gate, or
    // publish this split's partial.
    l0 += __shfl_xor_sync(kFullMask, l0, 1);
    l0 += __shfl_xor_sync(kFullMask, l0, 2);
    l1 += __shfl_xor_sync(kFullMask, l1, 1);
    l1 += __shfl_xor_sync(kFullMask, l1, 2);
    __syncthreads();
    float* obuf = reinterpret_cast<float*>(region);
    float* mbuf = obuf + kWarps * 16 * kHeadDim;
    float* lbuf = mbuf + kWarps * 16;
    if (stages > 0) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            const int d = n * 8 + 2 * lid;
            store_vec(&obuf[(warp * 16 + gid) * kHeadDim + d], make_float2(o[n][0], o[n][1]));
            store_vec(&obuf[(warp * 16 + gid + 8) * kHeadDim + d], make_float2(o[n][2], o[n][3]));
        }
    }
    if (lid == 0) {
        mbuf[warp * 16 + gid]     = m0;
        mbuf[warp * 16 + gid + 8] = m1;
        lbuf[warp * 16 + gid]     = l0;
        lbuf[warp * 16 + gid + 8] = l1;
    }
    __syncthreads();

    const auto* gate = static_cast<const __nv_bfloat16*>(a.gate);
    auto* out        = static_cast<__nv_bfloat16*>(a.out);
    const int d0     = warp * 64 + lane;
    const int d1     = d0 + 32;
    for (int r = 0; r < Shape::kRows; ++r) {
        const int t = t0 + (r >> 3);
        if (t >= T) { break; }
        const bool valid  = t < limit;
        const int rtile   = r >> 4;
        const int rr      = r & 15;
        float maximum     = -CUDART_INF_F;
#pragma unroll
        for (int s = 0; s < kKeySlices; ++s) {
            maximum = fmaxf(maximum, mbuf[(s * kRowTiles + rtile) * 16 + rr]);
        }
        float sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
        if (maximum > -CUDART_INF_F) {
#pragma unroll
            for (int s = 0; s < kKeySlices; ++s) {
                const int w_row = (s * kRowTiles + rtile) * 16 + rr;
                const float ms  = mbuf[w_row];
                if (ms == -CUDART_INF_F) { continue; }
                const float w = exp2f(ms - maximum);
                sum += w * lbuf[w_row];
                acc0 += w * obuf[w_row * kHeadDim + d0];
                acc1 += w * obuf[w_row * kHeadDim + d1];
            }
        }
        const std::int64_t row =
            kvh * kGroupHeads + (r & 7) + kQHeads * (t + static_cast<std::int64_t>(T) * b);
        if (splits == 1) {
            const bool live = valid && sum > 0.0f;
            float x0        = live ? acc0 / sum : 0.0f;
            float x1        = live ? acc1 / sum : 0.0f;
            if constexpr (Traits::kRotated) { gqa_kv_hadamard64(x0, x1, kFullMask); }
            if (live) {
                x0 *= sigmoid_fp32(__bfloat162float(gate[row * kHeadDim + d0]));
                x1 *= sigmoid_fp32(__bfloat162float(gate[row * kHeadDim + d1]));
            }
            out[row * kHeadDim + d0] = __float2bfloat16(x0);
            out[row * kHeadDim + d1] = __float2bfloat16(x1);
        } else if (valid) {
            const std::int64_t part = row * splits + split;
            a.partial_acc[part * kHeadDim + d0] = acc0;
            a.partial_acc[part * kHeadDim + d1] = acc1;
            if (tid == 0) {
                a.partial_ml[2 * part]     = maximum;
                a.partial_ml[2 * part + 1] = sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Folds the split partials of one (query head, column); 4 warps cover the 4 groups of 64.
template <bool RotateV>
__global__ __launch_bounds__(kThreads) void sgqa_merge_kernel(SparseGqaArguments a, int splits) {
    const int column = static_cast<int>(blockIdx.x);
    const int h      = static_cast<int>(blockIdx.y);
    const int b      = column / a.width;
    const int t      = column - b * a.width;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int d0     = warp * 64 + lane;
    const int d1     = d0 + 32;
    const std::int64_t row = h + static_cast<std::int64_t>(kQHeads) * column;
    auto* out              = static_cast<__nv_bfloat16*>(a.out);
    const auto* gate       = static_cast<const __nv_bfloat16*>(a.gate);
    if (t >= valid_limit(a, b)) {
        out[row * kHeadDim + d0] = __float2bfloat16(0.0f);
        out[row * kHeadDim + d1] = __float2bfloat16(0.0f);
        return;
    }
    const float* ml = a.partial_ml + 2 * row * splits;
    float maximum   = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) { maximum = fmaxf(maximum, ml[2 * s]); }
    float sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    if (maximum > -CUDART_INF_F) {
        const float* acc = a.partial_acc + row * splits * kHeadDim;
        for (int s = 0; s < splits; ++s) {
            const float ms = ml[2 * s];
            if (ms == -CUDART_INF_F) { continue; }
            const float w = exp2f(ms - maximum);
            sum += w * ml[2 * s + 1];
            acc0 += w * acc[s * kHeadDim + d0];
            acc1 += w * acc[s * kHeadDim + d1];
        }
    }
    const bool live = sum > 0.0f;
    float x0        = live ? acc0 / sum : 0.0f;
    float x1        = live ? acc1 / sum : 0.0f;
    if constexpr (RotateV) { gqa_kv_hadamard64(x0, x1); }
    if (live) {
        x0 *= sigmoid_fp32(__bfloat162float(gate[row * kHeadDim + d0]));
        x1 *= sigmoid_fp32(__bfloat162float(gate[row * kHeadDim + d1]));
    }
    out[row * kHeadDim + d0] = __float2bfloat16(x0);
    out[row * kHeadDim + d1] = __float2bfloat16(x1);
}

// ---------------------------------------------------------------------------------------------
// Fused append: one warp encodes one (column, KV head, 64-dimension group) with the shared codec.
template <SparseGqaCodec C>
__global__ __launch_bounds__(kThreads) void sgqa_append_kernel(const __nv_bfloat16* k,
                                                               const __nv_bfloat16* v,
                                                               SparseGqaArguments a, void* k_pages,
                                                               void* v_pages, void* k_scales,
                                                               void* v_scales) {
    using Traits = CodecTraits<C>;
    const int unit = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int units = a.width * a.batch * kKVHeads * 4;
    if (unit >= units) { return; }
    const int group  = unit & 3;
    const int kvh    = (unit >> 2) & 1;
    const int column = unit >> 3;
    const int b      = column / a.width;
    const int t      = column - b * a.width;
    if (t >= valid_limit(a, b)) { return; }
    const int pos = a.positions[column];
    const std::int32_t* table =
        a.block_tables + static_cast<std::int64_t>(a.table_rows[b]) * a.table_stride;
    const int page = table[pos >> kPagedKVPageShift];
    const std::int64_t src =
        kHeadDim * (kvh + static_cast<std::int64_t>(kKVHeads) * column) + group * 64 + lane;
    if constexpr (!Traits::kQuantized) {
        const std::int64_t dst = paged_kv_element_offset<kHeadDim, kKVHeads>(
            page, kvh, pos & kPagedKVPageMask, group * 64 + lane);
        auto* kc = static_cast<__nv_bfloat16*>(k_pages);
        auto* vc = static_cast<__nv_bfloat16*>(v_pages);
        kc[dst]      = k[src];
        kc[dst + 32] = k[src + 32];
        vc[dst]      = v[src];
        vc[dst + 32] = v[src + 32];
    } else {
        gqa_kv_encode_group<Gqa35Geometry, Traits::kPackedV, Traits::kRotated, Traits::kRotated,
                            Traits::kPackedK, Traits::kE8K>(
            __bfloat162float(k[src]), __bfloat162float(k[src + 32]), __bfloat162float(v[src]),
            __bfloat162float(v[src + 32]), page, kvh, group, pos & kPagedKVPageMask, lane,
            static_cast<std::int8_t*>(k_pages), static_cast<std::uint8_t*>(v_pages),
            static_cast<__half*>(k_scales), static_cast<__half*>(v_scales));
    }
}

} // namespace ninfer::ops::sparse_gqa

namespace ninfer::ops::detail {

template <SparseGqaCodec Codec>
void sparse_gqa_attention_launch(const SparseGqaPlan& plan, const SparseGqaArguments& args,
                                 cudaStream_t stream) {
    const auto launch = [&]<int Qt>() {
        constexpr int bytes = sparse_gqa::attention_smem_bytes<Codec, Qt>();
        auto* kernel        = sparse_gqa::sgqa_attention_kernel<Codec, Qt>;
        static const cudaError_t attribute =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        CUDA_CHECK(attribute);
        const dim3 grid(static_cast<unsigned>(plan.tiles_per_row * args.batch),
                        sparse_gqa::kKVHeads, static_cast<unsigned>(plan.splits));
        kernel<<<grid, sparse_gqa::kThreads, bytes, stream>>>(args, plan.tiles_per_row, plan.splits,
                                                              plan.entry_capacity);
        CUDA_CHECK(cudaGetLastError());
    };
    switch (plan.queries_per_tile) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 4: launch.template operator()<4>(); break;
    default: launch.template operator()<8>(); break;
    }
}

} // namespace ninfer::ops::detail
