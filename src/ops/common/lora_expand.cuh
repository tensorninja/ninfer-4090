#pragma once

// Device half of LoraExpand: the expand B[a][row, :rank] . shrink[t] that a projection epilogue
// adds to one output element's FP32 accumulator.
//
// The decode GEMVs add one scalar dot per element (lora_expand_add). The tensor-core routes
// evaluate a warp's whole tile of m16n8 accumulator fragments with BF16 MMAs
// (lora_expand_mma_rows_m/_tokens_m): B is BF16 as stored, and the FP32 shrink enters as a BF16
// hi + lo pair, so the expansion keeps about 16 significand bits of A x and accumulates in FP32. A
// tile's columns may route to different adapters; the helpers loop over the distinct adapters the
// warp holds (once when they share one), masking the others' shrink operands to zero, so an
// unselected column only ever receives exact zeros. That relies on finite factors (0 * Inf is NaN),
// which adapter admission guarantees. Each pass issues every fragment's loads of a rank-16 step
// together.

#include "ops/common/lora_expand.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

#include <climits>
#include <cstdint>
#include <utility>

namespace ninfer::ops::detail {

__device__ __forceinline__ int lora_expand_adapter(const LoraExpand& p, int column) {
    const int token = p.token_offset + column;
    return __ldg(p.adapters + (p.adapter_span == 0 ? 0 : token / p.adapter_span));
}

// Shrink row of launch column `column` for shrink slot `slot`: rank FP32 values.
__device__ __forceinline__ const float* lora_expand_shrink_slot(const LoraExpand& p, int slot,
                                                                int column) {
    return p.shrink +
           (static_cast<std::int64_t>(p.token_offset + column) * p.shrink_slots + slot) * p.rank;
}

// Shrink row of launch column `column` for site `site`: rank FP32 values.
__device__ __forceinline__ const float* lora_expand_shrink(const LoraExpand& p, int site,
                                                           int column) {
    return lora_expand_shrink_slot(p, p.sites[site].shrink_slot, column);
}

__device__ __forceinline__ float lora_expand_dot(const __nv_bfloat16* __restrict__ b,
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

// Adds site `Site`'s correction of its row `row` at launch column `column` to `value`. A token
// whose selector is negative, or an inactive site, leaves `value` untouched; so does an exactly
// zero correction, which keeps a negative-zero accumulator's bits.
template <int Site>
__device__ __forceinline__ void lora_expand_add(const LoraExpand& p, int row, int column,
                                                float& value) {
    const __nv_bfloat16* plane = p.sites[Site].b;
    if (plane == nullptr) { return; }
    const int adapter = lora_expand_adapter(p, column);
    if (adapter < 0) { return; }
    const float delta = lora_expand_dot(plane + adapter * p.sites[Site].b_stride +
                                            static_cast<std::int64_t>(row) * p.b_pitch,
                                        lora_expand_shrink(p, Site, column), p.rank);
    if (delta != 0.0f) { value += delta; }
}

namespace lora_expand_mma {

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

// `sites` with the inactive sites of p cleared.
template <int Sites>
__device__ __forceinline__ unsigned active_sites(const LoraExpand& p, unsigned sites) {
#pragma unroll
    for (int s = 0; s < Sites; ++s) {
        if (p.sites[s].b == nullptr) { sites &= ~(1u << s); }
    }
    return sites;
}

// One site's fields, selected from a warp-uniform runtime index without indexing the parameter
// array dynamically (which would copy it to local memory).
struct SiteFields {
    const __nv_bfloat16* plane;
    std::int64_t stride;
    int slot;
};

__device__ __forceinline__ SiteFields select_site(const LoraExpand& p, int site) {
    SiteFields fields{nullptr, 0, 0};
#pragma unroll
    for (int s = 0; s < kLoraExpandMaxSites; ++s) {
        if (s == site) { fields = {p.sites[s].b, p.sites[s].b_stride, p.sites[s].shrink_slot}; }
    }
    return fields;
}

// One rank-16 step of lora_expand_mma_rows_m for one site.
template <int RowTiles, int ColTiles, class Frag>
__device__ __forceinline__ void rows_step(const LoraExpand& p, SiteFields site, int adapter,
                                          unsigned mine, int k, int row0, int rows, int col0, int g,
                                          int q, Frag&& frag) {
    const bool upper = k + 8 < p.rank;
    unsigned hi[ColTiles][2], lo[ColTiles][2];
#pragma unroll
    for (int j = 0; j < ColTiles; ++j) {
        hi[j][0] = lo[j][0] = hi[j][1] = lo[j][1] = 0u;
        if ((mine >> j) & 1u) {
            const float* u = lora_expand_shrink_slot(p, site.slot, col0 + 8 * j + g) + k + 2 * q;
            split_pair(u, hi[j][0], lo[j][0]);
            if (upper) { split_pair(u + 8, hi[j][1], lo[j][1]); }
        }
    }
#pragma unroll
    for (int i = 0; i < RowTiles; ++i) {
        const int row_a         = row0 + 16 * i + g;
        const int row_b         = row_a + 8;
        const __nv_bfloat16* b  = site.plane + adapter * site.stride + k + 2 * q;
        const __nv_bfloat16* ba = b + static_cast<std::int64_t>(row_a) * p.b_pitch;
        const __nv_bfloat16* bb = b + static_cast<std::int64_t>(row_b) * p.b_pitch;
        const unsigned a0       = row_a < rows ? load_pair(ba) : 0u;
        const unsigned a1       = row_b < rows ? load_pair(bb) : 0u;
        const unsigned a2       = row_a < rows && upper ? load_pair(ba + 8) : 0u;
        const unsigned a3       = row_b < rows && upper ? load_pair(bb + 8) : 0u;
#pragma unroll
        for (int j = 0; j < ColTiles; ++j) {
            float(&c)[4] = frag(i, j);
            mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, hi[j][0], hi[j][1]);
            mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, lo[j][0], lo[j][1]);
        }
    }
}

// One rank-16 step of lora_expand_mma_tokens_m for one site.
template <int ColTiles, int RowTiles, class Frag>
__device__ __forceinline__ void tokens_step(const LoraExpand& p, SiteFields site, int adapter,
                                            unsigned mine, int k, int col0, int row0, int rows,
                                            int g, int q, Frag&& frag) {
    const bool upper = k + 8 < p.rank;
    unsigned b[RowTiles][2];
#pragma unroll
    for (int j = 0; j < RowTiles; ++j) {
        const int row           = row0 + 8 * j + g;
        const __nv_bfloat16* br = site.plane + adapter * site.stride +
                                  static_cast<std::int64_t>(row) * p.b_pitch + k + 2 * q;
        b[j][0] = row < rows ? load_pair(br) : 0u;
        b[j][1] = row < rows && upper ? load_pair(br + 8) : 0u;
    }
#pragma unroll
    for (int i = 0; i < ColTiles; ++i) {
        unsigned hi[4] = {0u, 0u, 0u, 0u}, lo[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if ((mine >> (2 * i + h)) & 1u) {
                const float* u =
                    lora_expand_shrink_slot(p, site.slot, col0 + 16 * i + 8 * h + g) + k + 2 * q;
                split_pair(u, hi[h], lo[h]);
                if (upper) { split_pair(u + 8, hi[2 + h], lo[2 + h]); }
            }
        }
#pragma unroll
        for (int j = 0; j < RowTiles; ++j) {
            float(&c)[4] = frag(i, j);
            mma_bf16(c[0], c[1], c[2], c[3], hi[0], hi[1], hi[2], hi[3], b[j][0], b[j][1]);
            mma_bf16(c[0], c[1], c[2], c[3], lo[0], lo[1], lo[2], lo[3], b[j][0], b[j][1]);
        }
    }
}

} // namespace lora_expand_mma

// Adds the corrections of the sites in `sites` (bit s, s < Sites) to a warp tile of m16n8
// accumulator fragments whose M axis is the sites' output rows and whose N axis is launch columns.
// Fragment frag(s, i, j) covers rows row0 + 16 i + g (c[0], c[1]) and + 8 (c[2], c[3]) of site s's
// B plane at columns col0 + 8 j + 2 q, + 1, with g = lane / 4 and q = lane % 4. Rows at or past
// `rows`, columns at or past `cols` and columns whose adapter is negative receive exact zeros.
// Warp-collective; every argument but the fragments must be warp-uniform.
template <int Sites, int RowTiles, int ColTiles, class Frag>
__device__ __forceinline__ void lora_expand_mma_rows_m(const LoraExpand& p, unsigned sites,
                                                       int row0, int rows, int col0, int cols,
                                                       Frag&& frag) {
    using namespace lora_expand_mma;
    sites = active_sites<Sites>(p, sites);
    if (sites == 0u) { return; }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    // This lane's B-operand column of column tile j is col0 + 8 j + g.
    const auto adapter_of = [&](int j) {
        const int column = col0 + 8 * j + g;
        return column < cols ? lora_expand_adapter(p, column) : -1;
    };
    for_each_adapter<ColTiles>(adapter_of, [&](int adapter, unsigned mine) {
        for (int k = 0; k < p.rank; k += 16) {
#pragma unroll
            for (int s = 0; s < Sites; ++s) {
                if (((sites >> s) & 1u) == 0u) { continue; }
                rows_step<RowTiles, ColTiles>(
                    p, {p.sites[s].b, p.sites[s].b_stride, p.sites[s].shrink_slot}, adapter, mine,
                    k, row0, rows, col0, g, q,
                    [&](int i, int j) -> float(&)[4] { return frag(s, i, j); });
            }
        }
    });
}

// As lora_expand_mma_rows_m for a warp tile whose M axis is launch columns and whose N axis is the
// sites' output rows: frag(s, i, j) covers columns col0 + 16 i + g (c[0], c[1]) and + 8 (c[2],
// c[3]) at rows row0 + 8 j + 2 q, + 1 of site s's B plane.
template <int Sites, int ColTiles, int RowTiles, class Frag>
__device__ __forceinline__ void lora_expand_mma_tokens_m(const LoraExpand& p, unsigned sites,
                                                         int col0, int cols, int row0, int rows,
                                                         Frag&& frag) {
    using namespace lora_expand_mma;
    sites = active_sites<Sites>(p, sites);
    if (sites == 0u) { return; }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    // This lane's A-operand columns of column tile i are col0 + 16 i + g + 8 h, entry 2 i + h.
    const auto adapter_of = [&](int e) {
        const int column = col0 + 16 * (e >> 1) + 8 * (e & 1) + g;
        return column < cols ? lora_expand_adapter(p, column) : -1;
    };
    for_each_adapter<2 * ColTiles>(adapter_of, [&](int adapter, unsigned mine) {
        for (int k = 0; k < p.rank; k += 16) {
#pragma unroll
            for (int s = 0; s < Sites; ++s) {
                if (((sites >> s) & 1u) == 0u) { continue; }
                tokens_step<ColTiles, RowTiles>(
                    p, {p.sites[s].b, p.sites[s].b_stride, p.sites[s].shrink_slot}, adapter, mine,
                    k, col0, row0, rows, g, q,
                    [&](int i, int j) -> float(&)[4] { return frag(s, i, j); });
            }
        }
    });
}

// lora_expand_mma_rows_m and _tokens_m for one site chosen at run time (warp-uniform; an
// inactive site adds nothing). One expansion body serves every site, which keeps the register
// footprint of a route whose tiles each correct a single site at that of a one-site Op.
template <int RowTiles, int ColTiles, class Frag>
__device__ __forceinline__ void lora_expand_mma_rows_site(const LoraExpand& p, int site, int row0,
                                                          int rows, int col0, int cols,
                                                          Frag&& frag) {
    using namespace lora_expand_mma;
    const SiteFields fields = select_site(p, site);
    if (fields.plane == nullptr) { return; }
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int g           = lane >> 2;
    const int q           = lane & 3;
    const auto adapter_of = [&](int j) {
        const int column = col0 + 8 * j + g;
        return column < cols ? lora_expand_adapter(p, column) : -1;
    };
    for_each_adapter<ColTiles>(adapter_of, [&](int adapter, unsigned mine) {
        for (int k = 0; k < p.rank; k += 16) {
            rows_step<RowTiles, ColTiles>(p, fields, adapter, mine, k, row0, rows, col0, g, q,
                                          frag);
        }
    });
}

template <int ColTiles, int RowTiles, class Frag>
__device__ __forceinline__ void lora_expand_mma_tokens_site(const LoraExpand& p, int site, int col0,
                                                            int cols, int row0, int rows,
                                                            Frag&& frag) {
    using namespace lora_expand_mma;
    const SiteFields fields = select_site(p, site);
    if (fields.plane == nullptr) { return; }
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int g           = lane >> 2;
    const int q           = lane & 3;
    const auto adapter_of = [&](int e) {
        const int column = col0 + 16 * (e >> 1) + 8 * (e & 1) + g;
        return column < cols ? lora_expand_adapter(p, column) : -1;
    };
    for_each_adapter<2 * ColTiles>(adapter_of, [&](int adapter, unsigned mine) {
        for (int k = 0; k < p.rank; k += 16) {
            tokens_step<ColTiles, RowTiles>(p, fields, adapter, mine, k, col0, row0, rows, g, q,
                                            frag);
        }
    });
}

// Calls body.template operator()<C0, N>() for consecutive chunks [C0, C0 + N) of Total tiles with
// N <= Chunk, so a caller can expand a wide warp tile a few fragments at a time and keep the
// expansion's operands out of the registers its accumulators need.
template <int Total, int Chunk, class Body>
__device__ __forceinline__ void lora_expand_chunks(Body&& body) {
    [&]<int... C>(std::integer_sequence<int, C...>) {
        (body.template
         operator()<C * Chunk, (Total - C * Chunk < Chunk ? Total - C * Chunk : Chunk)>(),
         ...);
    }(std::make_integer_sequence<int, (Total + Chunk - 1) / Chunk>{});
}

// An accumulator seeded with a correction starts from +0 where the correction is zero, as the
// uncorrected accumulator does.
__device__ __forceinline__ float lora_expand_seed(float correction) {
    return correction == 0.0f ? 0.0f : correction;
}

} // namespace ninfer::ops::detail
