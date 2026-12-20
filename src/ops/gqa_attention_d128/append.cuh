#pragma once

// Paged K/V append for head dimension 128 and two KV heads. One warp writes one (token, KV head)
// record of K and of V; lane l owns d = 4l..4l+3, so the eight lanes of a 32-element fq4 group
// reduce its range with three shuffles.

#include "ops/gqa_attention_d128/fq4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::d128 {

struct AppendParams {
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const std::int32_t* positions;     // nullptr: column index (private pages)
    const std::int32_t* valid_columns; // nullptr: all `width` columns
    const std::int32_t* table_rows;    // nullptr: table row 0
    const std::int32_t* block_tables;  // nullptr: private pages in column order
    std::int32_t table_stride;
    std::int32_t width;
    std::int32_t units; // width * batch * 2
    void* k_pages;
    void* v_pages;
    __half* k_meta;
    __half* v_meta;
};

__device__ __forceinline__ void fq4_encode_record(const __nv_bfloat16* src, std::uint8_t* codes,
                                                  __half* meta, int lane) {
    const uint2 raw          = *reinterpret_cast<const uint2*>(src + 4 * lane);
    const __nv_bfloat162 lo2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float x[4] = {__low2float(lo2), __high2float(lo2), __low2float(hi2), __high2float(hi2)};
    float high       = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
    float low        = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
#pragma unroll
    for (int mask = 1; mask < 8; mask <<= 1) {
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, mask));
        low  = fminf(low, __shfl_xor_sync(0xffffffffu, low, mask));
    }
    const Fq4GroupMeta group = fq4_group_meta(high, low);
    const float scale        = __half2float(group.scale);
    const float offset       = __half2float(group.offset);
    unsigned code[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { code[i] = fq4_code(x[i], scale, offset); }
    const unsigned short packed =
        static_cast<unsigned short>(code[0] | (code[1] << 4) | (code[2] << 8) | (code[3] << 12));
    *reinterpret_cast<unsigned short*>(codes + 2 * lane) = packed;
    if ((lane & 7) == 0) {
        *reinterpret_cast<__half2*>(meta + 2 * (lane >> 3)) =
            __halves2half2(group.scale, group.offset);
    }
}

template <bool Fq4>
__global__ void __launch_bounds__(256) kv_append_kernel(const AppendParams p) {
    const int unit = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (unit >= p.units) { return; }
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int kv_head = unit & 1;
    const int token   = (unit >> 1) % p.width;
    const int b       = (unit >> 1) / p.width;
    if (p.valid_columns != nullptr && token >= p.valid_columns[b]) { return; }
    // Private pages (no block table): column `token` at page token/64, slot token%64.
    const int position = p.positions != nullptr ? p.positions[b * p.width + token] : token;
    std::int64_t page  = position >> 6;
    if (p.block_tables != nullptr) {
        const std::int32_t* table =
            p.block_tables +
            static_cast<std::int64_t>(p.table_rows != nullptr ? p.table_rows[b] : 0) *
                p.table_stride;
        page = table[position >> 6];
    }
    const std::int64_t record = (page * 2 + kv_head) * 64 + (position & 63);
    const std::int64_t source =
        (static_cast<std::int64_t>(b * p.width + token) * 2 + kv_head) * 128;
    if constexpr (Fq4) {
        fq4_encode_record(p.k + source, static_cast<std::uint8_t*>(p.k_pages) + record * 64,
                          p.k_meta + record * 8, lane);
        fq4_encode_record(p.v + source, static_cast<std::uint8_t*>(p.v_pages) + record * 64,
                          p.v_meta + record * 8, lane);
    } else {
        *(reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p.k_pages) + record * 128) + lane) =
            *(reinterpret_cast<const uint2*>(p.k + source) + lane);
        *(reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p.v_pages) + record * 128) + lane) =
            *(reinterpret_cast<const uint2*>(p.v + source) + lane);
    }
}

} // namespace ninfer::ops::d128
