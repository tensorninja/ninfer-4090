#pragma once

#include "ninfer/ops/lora.h"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

namespace ninfer::ops::detail {

struct LoraSiteParams {
    const __nv_bfloat16* x;
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    __nv_bfloat16* dest;
    std::int64_t a_stride, b_stride;
    int n, k;
};

struct LoraLaunchParams {
    LoraSiteParams sites[kMaximumLoraSites];
    const int* adapters;
    float* temp; // [token, site, rank], complete FP32 A*x
    int site_count, adapter_stride;
    int b_row; // stored rank: the row pitch of every B plane
};

__device__ __forceinline__ int adapter_of(const LoraLaunchParams& p, int token) {
    return p.adapters[p.adapter_stride == 0 ? 0 : token / p.adapter_stride];
}

inline constexpr int kShrinkThreads = 256;
inline constexpr int kExpandThreads = 128;

// Each CTA owns a full dot product. In particular neither its K partition nor its
// reduction tree depends on how many other tokens/sites are in the call.
template <int Rank, bool Packed>
__global__ void lora_shrink(const __grid_constant__ LoraLaunchParams p, int first) {
    const int site = blockIdx.z, token = first + blockIdx.y, rank_row = blockIdx.x;
    const auto& s = p.sites[site];
    if (!s.a || !s.b) return;
    const int slot = adapter_of(p, token);
    if (slot < 0) return;
    const auto* a = s.a + slot * s.a_stride + static_cast<std::int64_t>(rank_row) * s.k;
    const auto* x = s.x + static_cast<std::int64_t>(token) * s.k;
    float sum     = 0.0F;
    for (std::int64_t col = 8 * threadIdx.x; col < s.k; col += 8 * kShrinkThreads) {
        if constexpr (Packed) {
            const auto av = load_vec<Bf16x8Pack>(a + col);
            const auto xv = load_vec<Bf16x8Pack>(x + col);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 w = __bfloat1622float2(av.pair[j]), v = __bfloat1622float2(xv.pair[j]);
                sum = fmaf(w.x, v.x, sum);
                sum = fmaf(w.y, v.y, sum);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (col + j < s.k) sum = fmaf(float(a[col + j]), float(x[col + j]), sum);
            }
        }
    }
    __shared__ float warps[kShrinkThreads / 32];
    sum = block_reduce_sum<kShrinkThreads>(sum, warps);
    if (threadIdx.x == 0) {
        p.temp[(static_cast<std::int64_t>(token) * p.site_count + site) * Rank + rank_row] = sum;
    }
}

// lora_shrink_block evaluates lora_shrink's reduction tree bit for bit. Thread l of lora_shrink's
// warp g is K lane L = 32 g + l. It accumulates the products of columns 8 L + 2048 i + j, j = 0..7
// within i and i ascending, with fmaf from +0. Each warp then adds its 32 lanes pairwise at lane
// offsets 16, 8, 4, 2, 1, and the eight warp sums are added at warp offsets 4, 2, 1. Floating-point
// addition is commutative, so any evaluation that adds the same pairs at the same levels gives the
// same bits, whatever the tiling.
inline constexpr int kShrinkGroups = kShrinkThreads / 32; // K-lane groups of 32
inline constexpr int kShrinkTokens = 4;                   // columns per warp tile
inline constexpr int kShrinkRanks  = 8;                   // rank rows per warp tile
inline constexpr int kShrinkTile   = kShrinkTokens * kShrinkRanks;
static_assert(kShrinkTile == 32);

// Folds one partial sum per tile output, held by every lane, across the warp's 32 lanes in
// warp_reduce_sum's order. Each level sends the partner the half of the outputs it keeps, so the
// warp folds its 32 outputs with 31 shuffles. Lane l ends holding output l in v[0].
template <int Offset = 16>
__device__ __forceinline__ void shrink_fold_lanes(float (&v)[kShrinkTile], int lane) {
    const bool upper = (lane & Offset) != 0;
#pragma unroll
    for (int k = 0; k < Offset; ++k) {
        const float send = upper ? v[k] : v[k + Offset];
        const float keep = upper ? v[k + Offset] : v[k];
        v[k]             = keep + __shfl_xor_sync(kFullWarpMask, send, Offset);
    }
    if constexpr (Offset > 1) shrink_fold_lanes<Offset / 2>(v, lane);
}

// A CTA of Warps warps covers `tiles` warp tiles, token_tiles by rank_tiles. Each tile is
// evaluated by kShrinkGroups / Groups warps that each take Groups of the eight K-lane groups.
// gridDim.x walks the columns and gridDim.y the bank's remaining rank tiles.
template <int Rank, int Groups, int Warps>
struct ShrinkBlockShape {
    static_assert(kShrinkGroups % Groups == 0);
    static constexpr int tiles       = Warps * Groups / kShrinkGroups;
    static constexpr int rank_tiles  = tiles < Rank / kShrinkRanks ? tiles : Rank / kShrinkRanks;
    static constexpr int token_tiles = tiles / rank_tiles;
    static constexpr int grid_ranks  = Rank / kShrinkRanks / rank_tiles;
    static constexpr int columns     = token_tiles * kShrinkTokens;
    static constexpr int threads     = Warps * 32;
    static_assert(tiles > 0 && tiles % rank_tiles == 0 && (Rank / kShrinkRanks) % rank_tiles == 0);
};

// The blocked shrink for 16-byte-aligned planes whose K is a multiple of eight. A lane of a warp is
// one K lane of the warp's tile and holds its 4 x 8 accumulators, so every A slice it loads serves
// four columns and every activation slice eight rank rows. Warps whose tiles share columns or rank
// rows read the same rows, so most of their loads hit L1. A tile whose columns select several
// adapters takes one pass per adapter and keeps each column's sums from its own pass.
template <int Rank, int Groups, int Warps>
__global__ __launch_bounds__(ShrinkBlockShape<Rank, Groups, Warps>::threads) void lora_shrink_block(
    const __grid_constant__ LoraLaunchParams p, int first, int end) {
    using Shape          = ShrinkBlockShape<Rank, Groups, Warps>;
    constexpr int stride = kShrinkGroups / Groups; // warps per tile
    const int site       = blockIdx.z;
    const auto& s        = p.sites[site];
    if (!s.a || !s.b) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile = warp / stride, part = warp % stride;
    const int rank_tile = blockIdx.y * Shape::rank_tiles + tile % Shape::rank_tiles;
    const int token0 =
        first + (blockIdx.x * Shape::token_tiles + tile / Shape::rank_tiles) * kShrinkTokens;
    __shared__ float sums[Shape::tiles][kShrinkGroups][kShrinkTile];

    int adapter[kShrinkTokens];
    const __nv_bfloat16* x[kShrinkTokens];
    unsigned pending = 0;
#pragma unroll
    for (int t = 0; t < kShrinkTokens; ++t) {
        const int token = token0 + t;
        adapter[t]      = token < end ? adapter_of(p, token) : -1;
        pending |= adapter[t] >= 0 ? 1u << t : 0u;
        x[t] = s.x + static_cast<std::int64_t>(token < end ? token : first) * s.k;
    }
    while (pending != 0) {
        int selected = -1;
#pragma unroll
        for (int t = kShrinkTokens - 1; t >= 0; --t) {
            if ((pending >> t) & 1u) selected = adapter[t];
        }
        unsigned mine = 0;
#pragma unroll
        for (int t = 0; t < kShrinkTokens; ++t) {
            mine |= ((pending >> t) & 1u) && adapter[t] == selected ? 1u << t : 0u;
        }
        pending &= ~mine;
        const auto* a =
            s.a + selected * s.a_stride + static_cast<std::int64_t>(rank_tile * kShrinkRanks) * s.k;
#pragma unroll
        for (int n = 0; n < Groups; ++n) {
            const int group = part + n * stride;
            float acc[kShrinkTile]{};
            for (std::int64_t col = 8 * (32 * group + lane); col < s.k; col += 8 * kShrinkThreads) {
                Bf16x8Pack xv[kShrinkTokens], av[kShrinkRanks];
#pragma unroll
                for (int t = 0; t < kShrinkTokens; ++t) xv[t] = load_vec<Bf16x8Pack>(x[t] + col);
#pragma unroll
                for (int r = 0; r < kShrinkRanks; ++r) {
                    av[r] = load_vec<Bf16x8Pack>(a + static_cast<std::int64_t>(r) * s.k + col);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 v[kShrinkTokens];
#pragma unroll
                    for (int t = 0; t < kShrinkTokens; ++t)
                        v[t] = __bfloat1622float2(xv[t].pair[j]);
#pragma unroll
                    for (int r = 0; r < kShrinkRanks; ++r) {
                        const float2 w = __bfloat1622float2(av[r].pair[j]);
#pragma unroll
                        for (int t = 0; t < kShrinkTokens; ++t) {
                            float& sum = acc[t * kShrinkRanks + r];
                            sum        = fmaf(w.x, v[t].x, sum);
                            sum        = fmaf(w.y, v[t].y, sum);
                        }
                    }
                }
            }
            shrink_fold_lanes(acc, lane);
            if ((mine >> (lane / kShrinkRanks)) & 1u) sums[tile][group][lane] = acc[0];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Shape::tiles * kShrinkTile; i += Shape::threads) {
        const int o = i % kShrinkTile, tl = i / kShrinkTile;
        const int token =
            first + (blockIdx.x * Shape::token_tiles + tl / Shape::rank_tiles) * kShrinkTokens +
            o / kShrinkRanks;
        if (token >= end || adapter_of(p, token) < 0) continue;
        const auto& g = sums[tl];
        // The warp-offset level: ((g0 + g4) + (g2 + g6)) + ((g1 + g5) + (g3 + g7)).
        const float sum = ((g[0][o] + g[4][o]) + (g[2][o] + g[6][o])) +
                          ((g[1][o] + g[5][o]) + (g[3][o] + g[7][o]));
        const int rank = (blockIdx.y * Shape::rank_tiles + tl % Shape::rank_tiles) * kShrinkRanks +
                         o % kShrinkRanks;
        p.temp[(static_cast<std::int64_t>(token) * p.site_count + site) * Rank + rank] = sum;
    }
}

// Four adjacent coefficients per lane. A subgroup owns one output, with no
// shared-memory staging or inter-warp barrier. Rank and T do not affect routing.
template <int Rank, bool Packed>
__global__ void lora_expand(const __grid_constant__ LoraLaunchParams p, int first) {
    constexpr int lanes = Rank / 4;
    const int site = blockIdx.z, token = first + blockIdx.y;
    const auto& s = p.sites[site];
    const int row = blockIdx.x * (kExpandThreads / lanes) + threadIdx.x / lanes;
    if (!s.a || !s.b || row >= s.n) return;
    const int slot = adapter_of(p, token);
    if (slot < 0) return;
    const int j   = (threadIdx.x % lanes) * 4;
    const auto* b = s.b + slot * s.b_stride + static_cast<std::int64_t>(row) * p.b_row + j;
    const auto t  = load_vec<float4>(
        p.temp + (static_cast<std::int64_t>(token) * p.site_count + site) * Rank + j);
    float v[4];
    if constexpr (Packed) {
        const auto pack = load_vec<Bf16x4Pack>(b);
        const auto lo = __bfloat1622float2(pack.pair[0]), hi = __bfloat1622float2(pack.pair[1]);
        v[0] = lo.x;
        v[1] = lo.y;
        v[2] = hi.x;
        v[3] = hi.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = float(b[i]);
    }
    float sum = fmaf(v[3], t.w, fmaf(v[2], t.z, fmaf(v[1], t.y, v[0] * t.x)));
    sum       = warp_reduce_sum<lanes>(sum, __activemask());
    // An exactly zero correction leaves y's bits alone. Rewriting bf16(y + 0) would turn -0 into
    // +0, so a site evaluated against zero factors would differ from one that was skipped.
    if (j == 0 && sum != 0.0F) {
        auto& y = s.dest[static_cast<std::int64_t>(token) * s.n + row];
        y       = __float2bfloat16_rn(float(y) + sum);
    }
}

} // namespace ninfer::ops::detail
