#pragma once

// Causal grouped-query attention kernel body for head dimension 128, 16 query heads per KV head
// and 64-key tiles. One warp owns one query column: its 16 query heads are exactly one m16 MMA
// tile, so every row of a warp shares one causal key interval and the K/V tile in shared memory
// serves all heads of the KV head. Warps beyond the column count split each tile's keys and are
// merged in shared memory. The key range of a column group is optionally split across CTAs;
// split partials are merged by attention_split_reduce_kernel.
//
// Split partition: a column group's split count and tile ranges are a function of its own live
// tile range and the call width only (group_splits), never of the batch, the other rows or the
// launch envelope. The grid covers the envelope's split capacity; CTAs past a group's own count
// exit. So a row's output is bit for bit the same alone, in any batch, and under any captured
// envelope that covers it.
//
// Sources:
//   PagedBf16 - paged BF16 K/V, page-major [128,64,2,N]
//   PagedFq4  - paged fq4g32 codes [64,64,2,N] U8 and (scale, offset) [8,64,2,N] FP16, dequantized
//               once per tile into an FP16 shared tile
//   Ring      - BF16 cyclic ring [128,padded,2,lanes] of committed keys below the row's first
//               query position, followed by the row's own BF16 segment [128,2,W,B]; window 2048
//
// Segmented form (decision branches): one lane, and the W columns are segments (c_s, T_s) that
// each continue the lane's `prefix` committed keys on their own, column c of segment s at position
// prefix + c - c_s. A column group indexes its keys in a virtual space: v < prefix is committed
// position v (paged history or ring), v >= prefix is own column origin + v - prefix, where origin
// is the first column of the segment holding the group's first column. Column c sees the committed
// keys of its causal (or sliding) interval and its own segment's columns [c_s, c] only: the own
// columns of an earlier segment in the group form a masked gap [prefix, prefix + c_s - origin).
// Own keys are the call's BF16 k/v (BF16 cache, ring) or private fq4g32 pages that hold the
// encoding A2 would store (fq4 cache), so every key carries exactly its cached value. With one
// segment the virtual space is the absolute positions, and the arithmetic is that of the ordinary
// call of width T over the same history.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/gqa_attention_d128/fq4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::d128 {

inline constexpr int kHeadDim      = 128;
inline constexpr int kQHeads       = 32;
inline constexpr int kKVHeads      = 2;
inline constexpr int kGroup        = 16;
inline constexpr int kTile         = 64;
inline constexpr int kTileRowBytes = kHeadDim * 2;
inline constexpr int kTileBytes    = kTile * kTileRowBytes;
inline constexpr int kWindow       = 2048;
// Raw fq4 page of one KV head: codes then (scale, offset) records, for K and for V.
inline constexpr int kFq4CodeBytes = kTile * kHeadDim / 2;
inline constexpr int kFq4MetaBytes = kTile * (kHeadDim / kFq4Group) * 4;
inline constexpr int kFq4RawBytes  = 2 * (kFq4CodeBytes + kFq4MetaBytes);

enum class Source { PagedBf16, PagedFq4, Ring };

struct AttentionParams {
    const __nv_bfloat16* q;
    __nv_bfloat16* out;
    const std::int32_t* positions;
    const std::int32_t* valid_columns; // nullptr: every row has `width` columns
    std::int32_t width;
    std::int32_t columns; // per CTA
    std::int32_t column_groups;
    std::int32_t split_capacity;  // grid splits per column group and partial stride
    std::int32_t split_min_tiles; // group_splits policy of the call width
    std::int32_t split_limit;
    float scale_log2;
    float* partial_acc;
    float* partial_ml;
    // Paged sources.
    const void* k_pages;
    const void* v_pages;
    const __half* k_meta;
    const __half* v_meta;
    const std::int32_t* block_tables;
    std::int32_t table_stride;
    const std::int32_t* table_rows; // nullptr: table row 0
    // Ring source.
    const __nv_bfloat16* ring_k;
    const __nv_bfloat16* ring_v;
    std::int32_t ring_padded;
    const std::int32_t* lanes;
    const __nv_bfloat16* segment_k;
    const __nv_bfloat16* segment_v;
    // Segmented form: I32 [2, segment_count] (c_s, T_s) tiling [0, width) in order.
    const std::int32_t* segments;
    std::int32_t segment_count;
    std::int32_t prefix;
    // Private fq4g32 pages of the own columns (fq4 cache): column c at page c/64, slot c%64.
    const std::uint8_t* own_k_codes;
    const std::uint8_t* own_v_codes;
    const __half* own_k_meta;
    const __half* own_v_meta;
};

template <Source S>
struct SourceTraits {
    static constexpr bool fp16       = S == Source::PagedFq4;
    static constexpr int stage_bytes = fp16 ? kFq4RawBytes : 2 * kTileBytes;
    static constexpr int smem_bytes  = fp16 ? 2 * stage_bytes + 2 * kTileBytes : 2 * stage_bytes;
};

__device__ __forceinline__ int row_valid_columns(const AttentionParams& p, int b) {
    if (p.valid_columns == nullptr) { return p.width; }
    const int valid = p.valid_columns[b];
    return valid < 0 ? 0 : (valid > p.width ? p.width : valid);
}

// First column of the segment that holds `column`.
__device__ __forceinline__ int segment_first(const AttentionParams& p, int column) {
    int lo = 0, hi = p.segment_count - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (p.segments[2 * mid] <= column) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return p.segments[2 * lo];
}

// Live key interval [lo, hi] of one column group (columns [begin, end) of row b, end > begin),
// the first key of its own columns (first) and, in segmented form, the group's origin column.
struct GroupKeys {
    int lo;
    int hi;
    int first;
    int origin;
};

template <Source Src, bool Segmented>
__device__ __forceinline__ GroupKeys group_keys(const AttentionParams& p, int b, int column_begin,
                                                int column_end) {
    if constexpr (Segmented) {
        const int origin = segment_first(p, column_begin);
        // Smallest position in the group: a later segment's first column sits at the prefix.
        const int local = segment_first(p, column_end - 1) == origin ? column_begin - origin : 0;
        return {Src == Source::Ring ? max(0, p.prefix + local - (kWindow - 1)) : 0,
                p.prefix + column_end - 1 - origin, p.prefix, origin};
    } else {
        const std::int32_t* row_positions = p.positions + static_cast<std::int64_t>(p.width) * b;
        return {Src == Source::Ring ? max(0, row_positions[column_begin] - (kWindow - 1)) : 0,
                row_positions[column_end - 1], row_positions[0], b * p.width};
    }
}

// Split partition of a group's live tiles: tiles [first + s * per_split, min(first + count,
// first + (s + 1) * per_split)) for s < splits. It reads only the group's keys and the call's
// policy; the capacity clamp never binds for an envelope that covers the row.
struct GroupSplit {
    int tile_first;
    int tile_count;
    int per_split;
    int splits;
};

__device__ __forceinline__ GroupSplit group_split(const AttentionParams& p, const GroupKeys& keys) {
    GroupSplit split;
    split.tile_first = keys.lo / kTile;
    split.tile_count = keys.hi / kTile - split.tile_first + 1;
    const int limit  = min(p.split_limit, p.split_capacity);
    split.per_split  = max(p.split_min_tiles, (split.tile_count + limit - 1) / limit);
    split.splits     = (split.tile_count + split.per_split - 1) / split.per_split;
    return split;
}

template <bool Fp16>
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    if constexpr (Fp16) {
        mma_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    } else {
        mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
}

template <bool Fp16>
__device__ __forceinline__ unsigned pack2(float lo, float hi) {
    if constexpr (Fp16) {
        const __half2 h = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const unsigned*>(&h);
    } else {
        const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<const unsigned*>(&h);
    }
}

__device__ __forceinline__ int swizzle(int row, int chunk) {
    return row * kTileRowBytes + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ void store_zero16(char* dst) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
}

// Copies 64 BF16 rows of one tile (K and V) into a swizzled stage. row_source(r, &k, &v) returns
// false for rows outside the CTA's live interval, which are zero-filled.
template <int Threads, class RowSource>
__device__ __forceinline__ void load_bf16_tile(char* stage, RowSource&& row_source) {
    constexpr int Chunks = 2 * kTile * 16;
    static_assert(Chunks % Threads == 0);
#pragma unroll
    for (int i = 0; i < Chunks / Threads; ++i) {
        const int index  = static_cast<int>(threadIdx.x) + i * Threads;
        const int tensor = index / (kTile * 16);
        const int row    = (index / 16) % kTile;
        const int chunk  = index % 16;
        char* dst        = stage + tensor * kTileBytes + swizzle(row, chunk);
        const __nv_bfloat16* k_row;
        const __nv_bfloat16* v_row;
        if (row_source(row, k_row, v_row)) {
            cp_async<16, Cache::cg>(dst, (tensor == 0 ? k_row : v_row) + chunk * 8);
        } else {
            store_zero16(dst);
        }
    }
}

// Copies one raw fq4 page of one KV head (codes and metadata of K and V) into a stage.
template <int Threads>
__device__ __forceinline__ void load_fq4_raw(char* stage, const std::uint8_t* k_codes,
                                             const std::uint8_t* v_codes, const __half* k_meta,
                                             const __half* v_meta) {
    constexpr int CodeChunks = kFq4CodeBytes / 16;
    constexpr int MetaChunks = kFq4MetaBytes / 16;
    constexpr int Chunks     = 2 * (CodeChunks + MetaChunks);
    for (int index = static_cast<int>(threadIdx.x); index < Chunks; index += Threads) {
        const int tensor = index / (CodeChunks + MetaChunks);
        const int local  = index % (CodeChunks + MetaChunks);
        char* dst        = stage + tensor * (kFq4CodeBytes + kFq4MetaBytes) + local * 16;
        const void* src =
            local < CodeChunks
                ? static_cast<const void*>((tensor == 0 ? k_codes : v_codes) + local * 16)
                : static_cast<const void*>(
                      reinterpret_cast<const char*>(tensor == 0 ? k_meta : v_meta) +
                      (local - CodeChunks) * 16);
        cp_async<16, Cache::cg>(dst, src);
    }
}

// Copies a raw fq4 stage record by record. record(row, value, codes, meta) points at the code and
// metadata records of K (value false) or V of one tile row, or returns false for a row outside the
// live interval (left unloaded; dequant_fq4_tile zeroes it).
template <int Threads, class RecordSource>
__device__ __forceinline__ void load_fq4_rows(char* stage, RecordSource&& record) {
    constexpr int CodeChunks = kFq4CodeBytes / 16;
    constexpr int MetaChunks = kFq4MetaBytes / 16;
    constexpr int RowChunks  = kHeadDim / 2 / 16;
    constexpr int Chunks     = 2 * (CodeChunks + MetaChunks);
    for (int index = static_cast<int>(threadIdx.x); index < Chunks; index += Threads) {
        const int tensor = index / (CodeChunks + MetaChunks);
        const int local  = index % (CodeChunks + MetaChunks);
        const bool meta  = local >= CodeChunks;
        const int row    = meta ? local - CodeChunks : local / RowChunks;
        const std::uint8_t* codes;
        const __half* metadata;
        if (!record(row, tensor != 0, codes, metadata)) { continue; }
        const void* src = meta ? static_cast<const void*>(metadata)
                               : static_cast<const void*>(codes + (local % RowChunks) * 16);
        cp_async<16, Cache::cg>(stage + tensor * (kFq4CodeBytes + kFq4MetaBytes) + local * 16, src);
    }
}

// Decodes a raw stage into the swizzled FP16 K and V tiles. Rows outside [live_lo, live_hi]
// (relative to the tile) are zero.
template <int Threads>
__device__ __forceinline__ void dequant_fq4_tile(const char* raw, char* tile, int live_lo,
                                                 int live_hi) {
    constexpr int Units = 2 * kTile * (kHeadDim / kFq4Group);
    for (int unit = static_cast<int>(threadIdx.x); unit < Units; unit += Threads) {
        const int tensor   = unit / (kTile * 4);
        const int row      = (unit / 4) % kTile;
        const int group    = unit % 4;
        char* dst_tile     = tile + tensor * kTileBytes;
        const char* source = raw + tensor * (kFq4CodeBytes + kFq4MetaBytes);
        if (row < live_lo || row > live_hi) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { store_zero16(dst_tile + swizzle(row, group * 4 + j)); }
            continue;
        }
        const uint4 codes =
            *reinterpret_cast<const uint4*>(source + row * (kHeadDim / 2) + group * 16);
        const __half2 meta =
            *reinterpret_cast<const __half2*>(source + kFq4CodeBytes + row * 16 + group * 4);
        const float scale       = __low2float(meta);
        const float offset      = __high2float(meta);
        const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Word j holds d = group*32 + 8j .. +7, low nibble first.
            unsigned packed[4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned byte = (words[j] >> (8 * pair)) & 0xffu;
                const float lo      = fq4_decode(byte & 15u, scale, offset);
                const float hi      = fq4_decode(byte >> 4, scale, offset);
                const __half2 h     = __floats2half2_rn(lo, hi);
                packed[pair]        = *reinterpret_cast<const unsigned*>(&h);
            }
            *reinterpret_cast<uint4*>(dst_tile + swizzle(row, group * 4 + j)) =
                make_uint4(packed[0], packed[1], packed[2], packed[3]);
        }
    }
}

template <Source Src, int Warps, int Columns, bool Segmented>
__global__ void __launch_bounds__(Warps * 32, 1) attention_kernel(const AttentionParams p) {
    constexpr bool Fp16       = SourceTraits<Src>::fp16;
    constexpr int Threads     = Warps * 32;
    constexpr int KeySlices   = Warps / Columns;
    constexpr int KeysPerWarp = kTile / KeySlices;
    constexpr int KeyTiles8   = KeysPerWarp / 8;
    constexpr int StageBytes  = SourceTraits<Src>::stage_bytes;
    static_assert(Warps % Columns == 0 && KeysPerWarp >= 16 && KeysPerWarp % 16 == 0);

    extern __shared__ __align__(128) char smem[];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int g4    = lane >> 2;
    const int t4    = lane & 3;
    const int split = static_cast<int>(blockIdx.x) % p.split_capacity;
    // Column groups run from the last (longest causal history) to the first.
    const int group_index = p.column_groups - 1 - static_cast<int>(blockIdx.x) / p.split_capacity;
    const int kv_head     = static_cast<int>(blockIdx.y);
    const int b           = static_cast<int>(blockIdx.z);
    const int width       = p.width;

    const int valid        = row_valid_columns(p, b);
    const int column_begin = group_index * Columns;
    const int column_end   = min(column_begin + Columns, valid);

    // Exact zero for the invalid columns of the group; the split reduction skips them.
    if (split == 0) {
        const int zero_begin = max(column_begin, valid);
        const int zero_end   = min(column_begin + Columns, width);
        for (int index = static_cast<int>(threadIdx.x);
             index < (zero_end - zero_begin) * kGroup * kHeadDim / 8; index += Threads) {
            const int column = zero_begin + index / (kGroup * kHeadDim / 8);
            const int rest   = index % (kGroup * kHeadDim / 8);
            const std::int64_t offset =
                (static_cast<std::int64_t>(b * width + column) * kQHeads + kv_head * kGroup) *
                    kHeadDim +
                rest * 8;
            *reinterpret_cast<uint4*>(p.out + offset) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (column_begin >= column_end) { return; }

    // Live key interval of the CTA and its split's tile range.
    const GroupKeys keys       = group_keys<Src, Segmented>(p, b, column_begin, column_end);
    const GroupSplit partition = group_split(p, keys);
    if (split >= partition.splits) { return; }
    const bool direct     = partition.splits == 1;
    const int row_first   = keys.first;
    const int live_hi     = keys.hi;
    const int live_lo     = keys.lo;
    const int split_first = partition.tile_first + split * partition.per_split;
    const int split_end =
        min(partition.tile_first + partition.tile_count, split_first + partition.per_split);

    // Warp column, key slice and visible keys [query_lo, query_hi] minus [gap_lo, gap_hi].
    const int local_column = warp % Columns;
    const int key_slice    = warp / Columns;
    const int column       = column_begin + local_column;
    const bool column_live = column < column_end;
    int query_hi, query_lo;
    [[maybe_unused]] int gap_lo = 0, gap_hi = -1;
    if constexpr (Segmented) {
        query_hi = -1;
        query_lo = 0;
        if (column_live) {
            const int first    = segment_first(p, column);
            const int position = p.prefix + column - first;
            query_hi           = p.prefix + column - keys.origin;
            if constexpr (Src == Source::Ring) {
                // A window that starts inside the own columns starts at a virtual key too.
                query_lo = position - (kWindow - 1) < p.prefix ? max(0, position - (kWindow - 1))
                                                               : query_hi - (kWindow - 1);
            }
            gap_lo = p.prefix;
            gap_hi = p.prefix + first - keys.origin - 1;
        }
    } else {
        query_hi = column_live ? p.positions[static_cast<std::int64_t>(width) * b + column] : -1;
        query_lo = Src == Source::Ring ? max(0, query_hi - (kWindow - 1)) : 0;
    }

    // Query fragments of the warp's 16 heads.
    unsigned qa[8][4];
    {
        const std::int64_t q_base =
            (static_cast<std::int64_t>(b * width + (column_live ? column : column_begin)) *
                 kQHeads +
             kv_head * kGroup) *
            kHeadDim;
        const unsigned* q32 = reinterpret_cast<const unsigned*>(p.q + q_base);
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int head = g4 + ((r & 1) ? 8 : 0);
                const int d    = kb * 16 + 2 * t4 + ((r & 2) ? 8 : 0);
                unsigned bits  = q32[(head * kHeadDim + d) / 2];
                if constexpr (Fp16) {
                    const float2 f  = bf16x2_bits_to_float2(bits);
                    const __half2 h = __floats2half2_rn(f.x, f.y);
                    bits            = *reinterpret_cast<const unsigned*>(&h);
                }
                qa[kb][r] = bits;
            }
        }
    }

    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { o[n][e] = 0.0f; }
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const std::int32_t* block_table = nullptr;
    if constexpr (Src != Source::Ring) {
        block_table = p.block_tables +
                      static_cast<std::int64_t>(p.table_rows != nullptr ? p.table_rows[b] : 0) *
                          p.table_stride;
    }
    const int ring_lane = Src == Source::Ring ? p.lanes[b] : 0;

    // Own column of a virtual key at or above row_first (segment columns, ordinary ring route).
    const auto own_column = [&](int x) {
        return static_cast<std::int64_t>(keys.origin) + (x - row_first);
    };

    auto issue = [&](int tile, char* stage) {
        const int x0 = tile * kTile;
        if constexpr (Segmented && Src == Source::PagedFq4) {
            if (x0 + kTile <= row_first) {
                const std::int64_t page =
                    static_cast<std::int64_t>(block_table[tile]) * kKVHeads + kv_head;
                load_fq4_raw<Threads>(
                    stage, static_cast<const std::uint8_t*>(p.k_pages) + page * kFq4CodeBytes,
                    static_cast<const std::uint8_t*>(p.v_pages) + page * kFq4CodeBytes,
                    p.k_meta + page * (kFq4MetaBytes / 2), p.v_meta + page * (kFq4MetaBytes / 2));
            } else {
                const std::int64_t page =
                    x0 < row_first ? static_cast<std::int64_t>(block_table[tile]) : 0;
                load_fq4_rows<Threads>(stage, [&](int row, bool value, const std::uint8_t*& codes,
                                                  const __half*& meta) {
                    const int x = x0 + row;
                    if (x > live_hi) { return false; }
                    std::int64_t record;
                    if (x < row_first) {
                        record = (page * kKVHeads + kv_head) * kTile + row;
                        codes  = static_cast<const std::uint8_t*>(value ? p.v_pages : p.k_pages);
                        meta   = value ? p.v_meta : p.k_meta;
                    } else {
                        const std::int64_t c = own_column(x);
                        record = ((c / kTile) * kKVHeads + kv_head) * kTile + c % kTile;
                        codes  = value ? p.own_v_codes : p.own_k_codes;
                        meta   = value ? p.own_v_meta : p.own_k_meta;
                    }
                    codes += record * (kHeadDim / 2);
                    meta += record * (kHeadDim / kFq4Group) * 2;
                    return true;
                });
            }
        } else if constexpr (Src == Source::PagedFq4) {
            const std::int64_t page =
                static_cast<std::int64_t>(block_table[tile]) * kKVHeads + kv_head;
            load_fq4_raw<Threads>(
                stage, static_cast<const std::uint8_t*>(p.k_pages) + page * kFq4CodeBytes,
                static_cast<const std::uint8_t*>(p.v_pages) + page * kFq4CodeBytes,
                p.k_meta + page * (kFq4MetaBytes / 2), p.v_meta + page * (kFq4MetaBytes / 2));
        } else if constexpr (Src == Source::PagedBf16) {
            const bool committed = !Segmented || x0 + kTile <= row_first;
            const std::int64_t page =
                committed || x0 < row_first
                    ? static_cast<std::int64_t>(block_table[tile]) * kKVHeads + kv_head
                    : 0;
            const auto* k_page =
                static_cast<const __nv_bfloat16*>(p.k_pages) + page * kTile * kHeadDim;
            const auto* v_page =
                static_cast<const __nv_bfloat16*>(p.v_pages) + page * kTile * kHeadDim;
            if (committed) {
                load_bf16_tile<Threads>(
                    stage, [&](int row, const __nv_bfloat16*& k_row, const __nv_bfloat16*& v_row) {
                        if (x0 + row > live_hi) { return false; }
                        k_row = k_page + row * kHeadDim;
                        v_row = v_page + row * kHeadDim;
                        return true;
                    });
            } else {
                // Segmented tile reaching the own columns.
                load_bf16_tile<Threads>(stage, [&](int row, const __nv_bfloat16*& k_row,
                                                   const __nv_bfloat16*& v_row) {
                    const int x = x0 + row;
                    if (x > live_hi) { return false; }
                    if (x < row_first) {
                        k_row = k_page + row * kHeadDim;
                        v_row = v_page + row * kHeadDim;
                    } else {
                        const std::int64_t offset = (own_column(x) * kKVHeads + kv_head) * kHeadDim;
                        k_row                     = p.segment_k + offset;
                        v_row                     = p.segment_v + offset;
                    }
                    return true;
                });
            }
        } else {
            load_bf16_tile<Threads>(
                stage, [&](int row, const __nv_bfloat16*& k_row, const __nv_bfloat16*& v_row) {
                    const int x = x0 + row;
                    if (x < live_lo || x > live_hi) { return false; }
                    if (x < row_first) {
                        const std::int64_t slot =
                            (static_cast<std::int64_t>(ring_lane) * kKVHeads + kv_head) *
                                p.ring_padded +
                            (x & (kWindow - 1));
                        k_row = p.ring_k + slot * kHeadDim;
                        v_row = p.ring_v + slot * kHeadDim;
                    } else {
                        const std::int64_t offset = (own_column(x) * kKVHeads + kv_head) * kHeadDim;
                        k_row                     = p.segment_k + offset;
                        v_row                     = p.segment_v + offset;
                    }
                    return true;
                });
        }
        cp_commit();
    };

    char* tile_base = Fp16 ? smem + 2 * StageBytes : nullptr;
    if (split_first < split_end) { issue(split_first, smem); }
    for (int tile = split_first, step = 0; tile < split_end; ++tile, ++step) {
        char* stage = smem + (step & 1) * StageBytes;
        if (tile + 1 < split_end) {
            issue(tile + 1, smem + ((step + 1) & 1) * StageBytes);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        char* k_tile;
        if constexpr (Fp16) {
            const int x0 = tile * kTile;
            dequant_fq4_tile<Threads>(stage, tile_base, live_lo - x0, live_hi - x0);
            __syncthreads();
            k_tile = tile_base;
        } else {
            k_tile = stage;
        }
        const char* v_tile = k_tile + kTileBytes;

        const int slice_lo = tile * kTile + key_slice * KeysPerWarp;
        const int slice_hi = slice_lo + KeysPerWarp - 1;
        bool visible       = column_live && slice_hi >= query_lo && slice_lo <= query_hi;
        bool full          = slice_lo >= query_lo && slice_hi <= query_hi;
        if constexpr (Segmented) {
            visible = visible && !(slice_lo >= gap_lo && slice_hi <= gap_hi);
            full    = full && (slice_hi < gap_lo || slice_lo > gap_hi);
        }
        if (visible) {
            float s[KeyTiles8][4];
#pragma unroll
            for (int n = 0; n < KeyTiles8; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { s[n][e] = 0.0f; }
            }
            const unsigned k_smem = smem_addr(k_tile);
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
                for (int np = 0; np < KeyTiles8 / 2; ++np) {
                    const int row =
                        key_slice * KeysPerWarp + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int chunk = kb * 2 + ((lane >> 3) & 1);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, k_smem + swizzle(row, chunk));
                    mma16816<Fp16>(s[2 * np], qa[kb], b0, b1);
                    mma16816<Fp16>(s[2 * np + 1], qa[kb], b2, b3);
                }
            }

            float row_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int n = 0; n < KeyTiles8; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float value = s[n][e] * p.scale_log2;
                    if (!full) {
                        const int x = slice_lo + n * 8 + 2 * t4 + (e & 1);
                        bool masked = x < query_lo || x > query_hi;
                        if constexpr (Segmented) {
                            masked = masked || (x >= gap_lo && x <= gap_hi);
                        }
                        if (masked) { value = -INFINITY; }
                    }
                    s[n][e]         = value;
                    row_max[e >> 1] = fmaxf(row_max[e >> 1], value);
                }
            }
            float alpha[2], m_use[2], row_sum[2] = {0.0f, 0.0f};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                row_max[r]        = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 1));
                row_max[r]        = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 2));
                const float m_new = fmaxf(m_run[r], row_max[r]);
                m_use[r]          = m_new == -INFINITY ? 0.0f : m_new;
                alpha[r]          = exp2_approx(m_run[r] - m_use[r]);
                m_run[r]          = m_new;
            }
#pragma unroll
            for (int n = 0; n < KeyTiles8; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    s[n][e] = exp2_approx(s[n][e] - m_use[e >> 1]);
                    row_sum[e >> 1] += s[n][e];
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) { l_run[r] = l_run[r] * alpha[r] + row_sum[r]; }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= alpha[0];
                o[n][1] *= alpha[0];
                o[n][2] *= alpha[1];
                o[n][3] *= alpha[1];
            }

            // P.V of the FP16 route accumulates the tile's keys in FP16 (full-rate tensor cores)
            // and adds that tile partial to the FP32 accumulator; the BF16 route accumulates in
            // FP32 directly.
            [[maybe_unused]] unsigned o16[16][2];
            if constexpr (Fp16) {
#pragma unroll
                for (int n = 0; n < 16; ++n) { o16[n][0] = o16[n][1] = 0u; }
            }
            const unsigned v_smem = smem_addr(v_tile);
#pragma unroll
            for (int j = 0; j < KeyTiles8 / 2; ++j) {
                const unsigned a[4] = {
                    pack2<Fp16>(s[2 * j][0], s[2 * j][1]),
                    pack2<Fp16>(s[2 * j][2], s[2 * j][3]),
                    pack2<Fp16>(s[2 * j + 1][0], s[2 * j + 1][1]),
                    pack2<Fp16>(s[2 * j + 1][2], s[2 * j + 1][3]),
                };
                const int row =
                    key_slice * KeysPerWarp + j * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int chunk = dp * 2 + (lane >> 4);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3, v_smem + swizzle(row, chunk));
                    if constexpr (Fp16) {
                        mma_f16_f16acc(o16[2 * dp][0], o16[2 * dp][1], a[0], a[1], a[2], a[3], b0,
                                       b1);
                        mma_f16_f16acc(o16[2 * dp + 1][0], o16[2 * dp + 1][1], a[0], a[1], a[2],
                                       a[3], b2, b3);
                    } else {
                        mma16816<Fp16>(o[2 * dp], a, b0, b1);
                        mma16816<Fp16>(o[2 * dp + 1], a, b2, b3);
                    }
                }
            }
            if constexpr (Fp16) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&o16[n][0]));
                    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&o16[n][1]));
                    o[n][0] += lo.x;
                    o[n][1] += lo.y;
                    o[n][2] += hi.x;
                    o[n][3] += hi.y;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l_run[r] += __shfl_xor_sync(0xffffffffu, l_run[r], 1);
        l_run[r] += __shfl_xor_sync(0xffffffffu, l_run[r], 2);
    }

    const auto row_index = [&](int c, int head) {
        return (static_cast<std::int64_t>(b) * width + c) * kQHeads + kv_head * kGroup + head;
    };

    if constexpr (KeySlices == 1) {
        if (!column_live) { return; }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int head           = g4 + 8 * r;
            const std::int64_t index = row_index(column, head);
            if (direct) {
                const float inverse = l_run[r] > 0.0f ? 1.0f / l_run[r] : 0.0f;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<unsigned*>(p.out + index * kHeadDim + n * 8 + 2 * t4) =
                        pack2<false>(o[n][2 * r] * inverse, o[n][2 * r + 1] * inverse);
                }
            } else {
                const std::int64_t base = index * p.split_capacity + split;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(p.partial_acc + base * kHeadDim + n * 8 + 2 * t4) =
                        make_float2(o[n][2 * r], o[n][2 * r + 1]);
                }
                if (t4 == 0) {
                    *reinterpret_cast<float2*>(p.partial_ml + base * 2) =
                        make_float2(m_run[r], l_run[r]);
                }
            }
        }
    } else {
        // Merge the key slices of each column through shared memory.
        float* merge_o  = reinterpret_cast<float*>(smem);
        float* merge_ml = merge_o + Warps * kGroup * kHeadDim;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int head = g4 + 8 * r;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(merge_o + (warp * kGroup + head) * kHeadDim + n * 8 +
                                           2 * t4) = make_float2(o[n][2 * r], o[n][2 * r + 1]);
            }
            if (t4 == 0) {
                merge_ml[(warp * kGroup + head) * 2]     = m_run[r];
                merge_ml[(warp * kGroup + head) * 2 + 1] = l_run[r];
            }
        }
        __syncthreads();
        for (int index = static_cast<int>(threadIdx.x); index < Columns * kGroup * kHeadDim;
             index += Threads) {
            const int local = index / (kGroup * kHeadDim);
            const int head  = (index / kHeadDim) % kGroup;
            const int d     = index % kHeadDim;
            const int c     = column_begin + local;
            if (c >= column_end) { continue; }
            float m_max = -INFINITY;
#pragma unroll
            for (int ks = 0; ks < KeySlices; ++ks) {
                m_max = fmaxf(m_max, merge_ml[((ks * Columns + local) * kGroup + head) * 2]);
            }
            const float m_use = m_max == -INFINITY ? 0.0f : m_max;
            float l_sum = 0.0f, acc = 0.0f;
#pragma unroll
            for (int ks = 0; ks < KeySlices; ++ks) {
                const int w       = ks * Columns + local;
                const float scale = exp2_approx(merge_ml[(w * kGroup + head) * 2] - m_use);
                l_sum += scale * merge_ml[(w * kGroup + head) * 2 + 1];
                acc += scale * merge_o[(w * kGroup + head) * kHeadDim + d];
            }
            const std::int64_t row = row_index(c, head);
            if (direct) {
                p.out[row * kHeadDim + d] = __float2bfloat16_rn(l_sum > 0.0f ? acc / l_sum : 0.0f);
            } else {
                const std::int64_t base            = row * p.split_capacity + split;
                p.partial_acc[base * kHeadDim + d] = acc;
                if (d == 0) {
                    p.partial_ml[base * 2]     = m_max;
                    p.partial_ml[base * 2 + 1] = l_sum;
                }
            }
        }
    }
}

// Merges the split partials of every valid column whose group split into BF16 output, in split
// order. Invalid columns (zeroed by the attention kernel) and unsplit groups (written directly)
// are left alone.
template <Source Src, bool Segmented>
__global__ void __launch_bounds__(kHeadDim) attention_split_reduce_kernel(const AttentionParams p) {
    const std::int64_t row = blockIdx.x;
    const int d            = static_cast<int>(threadIdx.x);
    const int column       = static_cast<int>((row / kQHeads) % p.width);
    const int b            = static_cast<int>(row / (static_cast<std::int64_t>(kQHeads) * p.width));
    const int valid        = row_valid_columns(p, b);
    if (column >= valid) { return; }
    const int column_begin = column / p.columns * p.columns;
    const int splits       = group_split(p, group_keys<Src, Segmented>(
                                          p, b, column_begin, min(column_begin + p.columns, valid)))
                           .splits;
    if (splits == 1) { return; }
    const float* ml = p.partial_ml + row * p.split_capacity * 2;
    float m_max     = -INFINITY;
    for (int s = 0; s < splits; ++s) { m_max = fmaxf(m_max, ml[2 * s]); }
    const float m_use = m_max == -INFINITY ? 0.0f : m_max;
    float l_sum = 0.0f, acc = 0.0f;
    const float* part = p.partial_acc + row * p.split_capacity * kHeadDim + d;
    for (int s = 0; s < splits; ++s) {
        const float scale = exp2_approx(ml[2 * s] - m_use);
        l_sum += scale * ml[2 * s + 1];
        acc += scale * part[s * kHeadDim];
    }
    p.out[row * kHeadDim + d] = __float2bfloat16_rn(l_sum > 0.0f ? acc / l_sum : 0.0f);
}

} // namespace ninfer::ops::d128
