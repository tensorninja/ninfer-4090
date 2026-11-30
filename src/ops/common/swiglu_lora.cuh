#pragma once

// Device half of SwiGluLora: the expand B[a][row, :rank] . shrink[t] that each route's SwiGLU adds
// to one output row's FP32 gate and up pre-activation.
//
// The decode GEMV adds one scalar dot per row (swiglu_lora_add). The tensor-core routes evaluate a
// warp's whole tile of m16n8 accumulator fragments with BF16 MMAs (swiglu_lora_mma_rows_m/
// _tokens_m): B is BF16 as stored, and the FP32 shrink enters as a BF16 hi + lo pair, so the
// expansion keeps about 16 significand bits of A x and accumulates in FP32. A tile's columns may
// route to different adapters; the helpers loop over the distinct adapters the warp holds (once
// when they share one), masking the others' shrink operands to zero, so an unselected column only
// ever receives exact zeros. That relies on finite factors (0 * Inf is NaN), which adapter
// admission guarantees. Each pass issues every fragment's loads of a rank-16 step together.

#include "ops/common/mma.cuh"
#include "ops/common/swiglu_lora.h"

#include <cuda_bf16.h>

#include <climits>
#include <cstdint>

namespace ninfer::ops::detail {

enum class SwiGluLoraSite : int { Gate = 0, Up = 1 };

__device__ __forceinline__ int swiglu_lora_adapter(const SwiGluLora& p, int column) {
    const int token = p.token_offset + column;
    return __ldg(p.adapters + (p.adapter_span == 0 ? 0 : token / p.adapter_span));
}

template <SwiGluLoraSite Site>
__device__ __forceinline__ const __nv_bfloat16* swiglu_lora_plane(const SwiGluLora& p) {
    return Site == SwiGluLoraSite::Gate ? p.gate_b : p.up_b;
}

template <SwiGluLoraSite Site>
__device__ __forceinline__ std::int64_t swiglu_lora_stride(const SwiGluLora& p) {
    return Site == SwiGluLoraSite::Gate ? p.gate_b_stride : p.up_b_stride;
}

// Shrink row of launch column `column` for site `Site`: rank FP32 values.
template <SwiGluLoraSite Site>
__device__ __forceinline__ const float* swiglu_lora_shrink(const SwiGluLora& p, int column) {
    return p.shrink +
           (static_cast<std::int64_t>(p.token_offset + column) * 2 + static_cast<int>(Site)) *
               p.rank;
}

__device__ __forceinline__ float swiglu_lora_dot(const __nv_bfloat16* __restrict__ b,
                                                 const float* __restrict__ u, int rank) {
    float sum = 0.0f;
    for (int j = 0; j < rank; j += 8) {
        const uint4 packed  = __ldg(reinterpret_cast<const uint4*>(b + j));
        const float4 low    = __ldg(reinterpret_cast<const float4*>(u + j));
        const float4 high   = __ldg(reinterpret_cast<const float4*>(u + j + 4));
        const auto* weights = reinterpret_cast<const __nv_bfloat162*>(&packed);
        const float2 w0     = __bfloat1622float2(weights[0]);
        const float2 w1     = __bfloat1622float2(weights[1]);
        const float2 w2     = __bfloat1622float2(weights[2]);
        const float2 w3     = __bfloat1622float2(weights[3]);
        sum                 = fmaf(w0.x, low.x, sum);
        sum                 = fmaf(w0.y, low.y, sum);
        sum                 = fmaf(w1.x, low.z, sum);
        sum                 = fmaf(w1.y, low.w, sum);
        sum                 = fmaf(w2.x, high.x, sum);
        sum                 = fmaf(w2.y, high.y, sum);
        sum                 = fmaf(w3.x, high.z, sum);
        sum                 = fmaf(w3.y, high.w, sum);
    }
    return sum;
}

// Adds site `Site`'s correction of output row `row` at launch column `column` to `value`. A token
// whose selector is negative, or an inactive site, leaves `value` untouched; so does an exactly
// zero correction, which keeps a negative-zero pre-activation's bits.
template <SwiGluLoraSite Site>
__device__ __forceinline__ void swiglu_lora_add(const SwiGluLora& p, int row, int column,
                                                float& value) {
    const __nv_bfloat16* plane = swiglu_lora_plane<Site>(p);
    if (plane == nullptr) { return; }
    const int adapter = swiglu_lora_adapter(p, column);
    if (adapter < 0) { return; }
    const float delta = swiglu_lora_dot(plane + adapter * swiglu_lora_stride<Site>(p) +
                                            static_cast<std::int64_t>(row) * p.b_pitch,
                                        swiglu_lora_shrink<Site>(p, column), p.rank);
    if (delta != 0.0f) { value += delta; }
}

__device__ __forceinline__ void swiglu_lora_add_both(const SwiGluLora& p, int row, int column,
                                                     float& gate, float& up) {
    swiglu_lora_add<SwiGluLoraSite::Gate>(p, row, column, gate);
    swiglu_lora_add<SwiGluLoraSite::Up>(p, row, column, up);
}

namespace swiglu_lora_mma {

__device__ __forceinline__ unsigned load_pair(const __nv_bfloat16* pointer) {
    return __ldg(reinterpret_cast<const unsigned*>(pointer));
}

__device__ __forceinline__ unsigned bf16_pair_bits(__nv_bfloat162 value) {
    return *reinterpret_cast<unsigned*>(&value);
}

// The FP32 pair at u as BF16 hi and lo pairs with hi + lo ~= u.
__device__ __forceinline__ void split_pair(const float* u, unsigned& hi, unsigned& lo) {
    const float2 v         = __ldg(reinterpret_cast<const float2*>(u));
    const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
    const float2 rounded   = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(v.x - rounded.x, v.y - rounded.y);
    hi                     = bf16_pair_bits(h);
    lo                     = bf16_pair_bits(l);
}

// The warp's adapter loop over a lane's N columns, adapter(j) giving column j's selected adapter
// (negative: none): every iteration takes the smallest adapter some lane still holds and hands
// `body` the mask of this lane's columns routed to it. A warp whose columns share one adapter runs
// `body` once. Adapters are re-read rather than held, which keeps the loop's register footprint
// at two words.
template <int N, class Adapter, class Body>
__device__ __forceinline__ void for_each_adapter(Adapter&& adapter_of, Body&& body) {
    unsigned pending = 0u;
#pragma unroll
    for (int j = 0; j < N; ++j) { pending |= adapter_of(j) >= 0 ? 1u << j : 0u; }
    for (;;) {
        int key = INT_MAX;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if ((pending >> j) & 1u) { key = min(key, adapter_of(j)); }
        }
        const int adapter = __reduce_min_sync(0xffffffffu, key);
        if (adapter == INT_MAX) { return; }
        unsigned mine = 0u;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            mine |= ((pending >> j) & 1u) && adapter_of(j) == adapter ? 1u << j : 0u;
        }
        pending &= ~mine;
        body(adapter, mine);
    }
}

} // namespace swiglu_lora_mma

// Adds the gate (site 0) and up (site 1) corrections to a warp tile of m16n8 accumulator fragments
// whose M axis is intermediate rows and whose N axis is launch columns. Fragment frag(s, i, j)
// covers rows row0 + 16 i + g (c[0], c[1]) and + 8 (c[2], c[3]) at columns col0 + 8 j + 2 q, + 1,
// with g = lane / 4 and q = lane % 4. `sites` masks the sites the call evaluates (bit s). Rows at
// or past `rows`, columns at or past `cols` and columns whose adapter is negative receive exact
// zeros. Warp-collective; every argument but the fragments must be warp-uniform.
template <int RowTiles, int ColTiles, class Frag>
__device__ __forceinline__ void swiglu_lora_mma_rows_m(const SwiGluLora& p, unsigned sites,
                                                       int row0, int rows, int col0, int cols,
                                                       Frag&& frag) {
    using namespace swiglu_lora_mma;
    if (p.gate_b == nullptr) { sites &= ~1u; }
    if (p.up_b == nullptr) { sites &= ~2u; }
    if (sites == 0u) { return; }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    // This lane's B-operand column of column tile j is col0 + 8 j + g.
    const auto adapter_of = [&](int j) {
        const int column = col0 + 8 * j + g;
        return column < cols ? swiglu_lora_adapter(p, column) : -1;
    };
    for_each_adapter<ColTiles>(adapter_of, [&](int adapter, unsigned mine) {
        for (int k = 0; k < p.rank; k += 16) {
            const bool upper = k + 8 < p.rank;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (((sites >> s) & 1u) == 0u) { continue; }
                const __nv_bfloat16* plane = s == 0 ? p.gate_b : p.up_b;
                const std::int64_t stride  = s == 0 ? p.gate_b_stride : p.up_b_stride;
                unsigned hi[ColTiles][2], lo[ColTiles][2];
#pragma unroll
                for (int j = 0; j < ColTiles; ++j) {
                    hi[j][0] = lo[j][0] = hi[j][1] = lo[j][1] = 0u;
                    if ((mine >> j) & 1u) {
                        const float* u =
                            p.shrink +
                            (static_cast<std::int64_t>(p.token_offset + col0 + 8 * j + g) * 2 + s) *
                                p.rank +
                            k + 2 * q;
                        split_pair(u, hi[j][0], lo[j][0]);
                        if (upper) { split_pair(u + 8, hi[j][1], lo[j][1]); }
                    }
                }
#pragma unroll
                for (int i = 0; i < RowTiles; ++i) {
                    const int row_a         = row0 + 16 * i + g;
                    const int row_b         = row_a + 8;
                    const __nv_bfloat16* b  = plane + adapter * stride + k + 2 * q;
                    const __nv_bfloat16* ba = b + static_cast<std::int64_t>(row_a) * p.b_pitch;
                    const __nv_bfloat16* bb = b + static_cast<std::int64_t>(row_b) * p.b_pitch;
                    const unsigned a0       = row_a < rows ? load_pair(ba) : 0u;
                    const unsigned a1       = row_b < rows ? load_pair(bb) : 0u;
                    const unsigned a2       = row_a < rows && upper ? load_pair(ba + 8) : 0u;
                    const unsigned a3       = row_b < rows && upper ? load_pair(bb + 8) : 0u;
#pragma unroll
                    for (int j = 0; j < ColTiles; ++j) {
                        float(&c)[4] = frag(s, i, j);
                        mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, hi[j][0], hi[j][1]);
                        mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, lo[j][0], lo[j][1]);
                    }
                }
            }
        }
    });
}

// As swiglu_lora_mma_rows_m for a warp tile whose M axis is launch columns and whose N axis is
// intermediate rows: frag(s, i, j) covers columns col0 + 16 i + g (c[0], c[1]) and + 8 (c[2], c[3])
// at rows row0 + 8 j + 2 q, + 1.
template <int ColTiles, int RowTiles, class Frag>
__device__ __forceinline__ void swiglu_lora_mma_tokens_m(const SwiGluLora& p, int col0, int cols,
                                                         int row0, int rows, Frag&& frag) {
    using namespace swiglu_lora_mma;
    const unsigned sites = (p.gate_b != nullptr ? 1u : 0u) | (p.up_b != nullptr ? 2u : 0u);
    if (sites == 0u) { return; }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    // This lane's A-operand columns of column tile i are col0 + 16 i + g + 8 h, entry 2 i + h.
    const auto adapter_of = [&](int e) {
        const int column = col0 + 16 * (e >> 1) + 8 * (e & 1) + g;
        return column < cols ? swiglu_lora_adapter(p, column) : -1;
    };
    for_each_adapter<2 * ColTiles>(adapter_of, [&](int adapter, unsigned mine) {
        for (int k = 0; k < p.rank; k += 16) {
            const bool upper = k + 8 < p.rank;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (((sites >> s) & 1u) == 0u) { continue; }
                const __nv_bfloat16* plane = s == 0 ? p.gate_b : p.up_b;
                const std::int64_t stride  = s == 0 ? p.gate_b_stride : p.up_b_stride;
                unsigned b[RowTiles][2];
#pragma unroll
                for (int j = 0; j < RowTiles; ++j) {
                    const int row           = row0 + 8 * j + g;
                    const __nv_bfloat16* br = plane + adapter * stride +
                                              static_cast<std::int64_t>(row) * p.b_pitch + k +
                                              2 * q;
                    b[j][0] = row < rows ? load_pair(br) : 0u;
                    b[j][1] = row < rows && upper ? load_pair(br + 8) : 0u;
                }
#pragma unroll
                for (int i = 0; i < ColTiles; ++i) {
                    unsigned hi[4] = {0u, 0u, 0u, 0u}, lo[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if ((mine >> (2 * i + h)) & 1u) {
                            const float* u = p.shrink +
                                             (static_cast<std::int64_t>(p.token_offset + col0 +
                                                                        16 * i + 8 * h + g) *
                                                  2 +
                                              s) *
                                                 p.rank +
                                             k + 2 * q;
                            split_pair(u, hi[h], lo[h]);
                            if (upper) { split_pair(u + 8, hi[2 + h], lo[2 + h]); }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < RowTiles; ++j) {
                        float(&c)[4] = frag(s, i, j);
                        mma_bf16(c[0], c[1], c[2], c[3], hi[0], hi[1], hi[2], hi[3], b[j][0],
                                 b[j][1]);
                        mma_bf16(c[0], c[1], c[2], c[3], lo[0], lo[1], lo[2], lo[3], b[j][0],
                                 b[j][1]);
                    }
                }
            }
        }
    });
}

// An accumulator seeded with a correction starts from +0 where the correction is zero, as the
// uncorrected accumulator does.
__device__ __forceinline__ float swiglu_lora_seed(float correction) {
    return correction == 0.0f ? 0.0f : correction;
}

} // namespace ninfer::ops::detail
