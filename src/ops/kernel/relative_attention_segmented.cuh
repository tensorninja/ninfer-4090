#pragma once

// Implements: relative_attention_segmented (include/ninfer/ops/relative_attention.h).
// A CTA owns 20 consecutive pass columns of one KV head, whatever branches they belong to, and
// one partition element at a time. State elements stage the shared committed keys once for every
// row; suffix elements walk each branch of the group separately with the other rows masked, so a
// row's tiles, masks and partials depend only on the frontier and its own branch.

#include "ops/kernel/relative_attention.cuh"

namespace ninfer::ops::detail {

__host__ __device__ constexpr int relative_first(int pos, bool ring) {
    return ring ? (pos > 1023 ? pos - 1023 : 0) : 0;
}

// Stage keys [tile, tile+16) of one plane set: key j is live for lo <= j < hi and lives at row(j);
// other keys stage as zero without touching storage.
template <Codec C, bool Compensated, class Row>
__device__ __forceinline__ void stage_tile(const RelativeParams& src, Row row, int tile, int lo,
                                           int hi, Stage<C> (*sk)[136], Stage<C> (*sv)[136],
                                           BF (*kr)[136]) {
    const int warp = threadIdx.x / 32, l = threadIdx.x % 32;
    if constexpr (C == Codec::Ring || C == Codec::Bf16) {
#pragma unroll
        for (int u = threadIdx.x; u < 256; u += 128) {
            int n = u / 16, j = tile + n, d = 8 * (u % 16);
            uint4 a{}, v{};
            if (j >= lo && j < hi) {
                long long x = row(j);
                a           = load_vec<uint4>(static_cast<const BF*>(src.k) + x * 128 + d);
                v           = load_vec<uint4>(static_cast<const BF*>(src.v) + x * 128 + d);
            }
            *reinterpret_cast<uint4*>(&sk[n][d]) = a;
            *reinterpret_cast<uint4*>(&sv[n][d]) = v;
        }
    } else if constexpr (C == Codec::R4) {
        for (int u = threadIdx.x; u < 256; u += 128) {
            int n = u / 16, j = tile + n;
            bool live = j >= lo && j < hi;
            stage_r4(src, live ? row(j) : 0, live, 8 * (u % 16), sk[n], sv[n]);
        }
    } else
        for (int unit = warp; unit < 32; unit += 4) {
            int n = unit / 2, g = unit % 2, j = tile + n;
            if (j >= lo && j < hi) {
                long long x = row(j);
                stage_group<C, true>(src, x, g, sk[n], kr[n]);
                stage_group<C, false>(src, x, g, sv[n]);
            } else {
                sk[n][64 * g + l] = sk[n][64 * g + l + 32] = __float2bfloat16(0);
                sv[n][64 * g + l] = sv[n][64 * g + l + 32] = __float2bfloat16(0);
                if constexpr (Compensated)
                    kr[n][64 * g + l] = kr[n][64 * g + l + 32] = __float2bfloat16(0);
            }
        }
}

// Grid (20-column groups of the chunk, element stride, KV head). Element offsets past the stride
// loop, so a group whose rows span several windows still covers every element it needs.
template <Codec C>
__global__ void __launch_bounds__(128)
    relative_segmented_partial_kernel(const BF* q, const BF* r, const BF* proj,
                                      RelativeSegmentedParams p, int begin, int count,
                                      float* scratch) {
    constexpr bool ring        = C == Codec::Ring;
    constexpr bool compensated = C != Codec::Bf16 && C != Codec::Ring && C != Codec::R4;
    __shared__ __align__(16) Stage<C> sk[16][136], sv[16][136];
    __shared__ BF kr[compensated ? 16 : 1][136];
    __shared__ __half rotated[C == Codec::R4 ? 60 : 1][128];
    __shared__ int segment[20], local[20];
    const int warp = threadIdx.x / 32, l = threadIdx.x % 32, gr = l / 4, sub = l % 4;
    const int kv = blockIdx.z, start = begin + 20 * blockIdx.x;
    const int live = min(20, begin + count - start), F = p.frontier, cut = p.cut;
    if (threadIdx.x < 20) {
        int s = -1, j = 0;
        if (static_cast<int>(threadIdx.x) < live) {
            s = segment_containing(p.segments, p.count, start + threadIdx.x);
            j = start + threadIdx.x - __ldg(p.segments + 2 * s);
        }
        segment[threadIdx.x] = s;
        local[threadIdx.x]   = j;
    }
    if constexpr (C == Codec::R4) rotate_queries(q, rotated[0], 3 * live, start, kv);
    __syncthreads();
    const auto element = [&](int key) { return relative_element(key, ring, F, cut); };
    int jmin = local[0], jmax = local[0];
    for (int o = 1; o < live; ++o) {
        jmin = min(jmin, local[o]);
        jmax = max(jmax, local[o]);
    }
    const int lane = p.state.select[0], state_last = element(F - 1);
    int cols[2], heads[2], pos[2], first[2], last[2];
    unsigned qa[8][4];
    float rel[2][16];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int m = 8 * i + gr, o = 5 * warp + m / 3;
        bool valid    = m < 15 && o < live;
        cols[i]       = valid ? start + o : -1;
        heads[i]      = 3 * kv + m % 3;
        pos[i]        = valid ? F + local[o] : -1;
        first[i]      = valid ? element(relative_first(pos[i], ring)) : 1;
        last[i]       = valid ? element(pos[i]) : 0;
        long long row = static_cast<long long>(start + o) * 24 + heads[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (C == Codec::R4) {
                int ix = warp * 15 + m, d = 16 * j + 2 * sub;
                qa[j][i]     = valid ? pair(rotated[ix] + d) : 0;
                qa[j][2 + i] = valid ? pair(rotated[ix] + d + 8) : 0;
            } else {
                qa[j][i]     = valid ? pair(q + 128 * row + 16 * j + 2 * sub) : 0;
                qa[j][2 + i] = valid ? pair(q + 128 * row + 16 * j + 8 + 2 * sub) : 0;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) rel[i][j] = valid ? float(r[16 * row + j]) : 0.f;
    }
    const int floor_key = relative_first(F + jmin, ring);
    for (int e = element(floor_key) + blockIdx.y; e <= element(F + jmax); e += gridDim.y) {
        bool needed = false;
        for (int o = 0; o < live && !needed; ++o) {
            int at = F + local[o];
            needed = element(relative_first(at, ring)) <= e && e <= element(at);
        }
        if (!needed) continue;
        float acc[16][4] = {}, mx[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};
        if (e <= state_last) {
            const int lo = relative_split_start(e, ring),
                      hi = min(relative_split_start(e + 1, ring), F), from = max(lo, floor_key);
            const int visible[2] = {pos[0] >= 0 ? F - 1 : -1, pos[1] >= 0 ? F - 1 : -1};
            const auto row       = [&](int j) {
                return ring ? ring_row(p.state, lane, kv, j) : page_row(p.state, lane, kv, j);
            };
            for (int tile = lo + ((from - lo) & ~15); tile < hi; tile += 16) {
                stage_tile<C, compensated>(p.state, row, tile, from, hi, sk, sv, kr);
                __syncthreads();
                relative_tile<C, compensated>(sk, sv, kr, qa, rel, pos, visible, tile, proj, acc,
                                              mx, sum);
                __syncthreads();
            }
        } else {
            const int split = e - cut, lo = max(relative_split_start(split, ring), F) - F,
                      end = relative_split_start(split + 1, ring) - F;
            for (int o = 0; o < live;) {
                const int s = segment[o], jlo = local[o], origin = start + o - jlo;
                while (o + 1 < live && segment[o + 1] == s) ++o;
                const int hi = min(end, local[o] + 1), from = ring ? max(lo, jlo - 1023) : lo;
                ++o;
                if (from >= hi) continue;
                // Tiles start at the element, not at a multiple of 16 from it, so the last one
                // may cross the element end; keys past it belong to the next element.
                int visible[2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    visible[i] = cols[i] >= 0 && segment[cols[i] - start] == s
                                     ? min(pos[i], F + end - 1)
                                     : -1;
                const auto row = [&](int j) {
                    long long c = origin + j;
                    return ring ? c * 8 + kv : ((c >> 6) * 8 + kv) * 64 + (c & 63);
                };
                for (int tile = lo + ((from - lo) & ~15); tile < hi; tile += 16) {
                    stage_tile<C, compensated>(p.own, row, tile, from, hi, sk, sv, kr);
                    __syncthreads();
                    relative_tile<C, compensated>(sk, sv, kr, qa, rel, pos, visible, F + tile, proj,
                                                  acc, mx, sum);
                    __syncthreads();
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (cols[i] >= 0 && first[i] <= e && e <= last[i]) {
                float* ptr =
                    scratch + ((static_cast<long long>(cols[i] - begin) * 24 + heads[i]) * p.slots +
                               e - first[i]) *
                                  130;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    ptr[8 * n + 2 * sub]     = acc[n][2 * i];
                    ptr[8 * n + 2 * sub + 1] = acc[n][2 * i + 1];
                }
                if (!sub) {
                    ptr[128] = mx[i];
                    ptr[129] = sum[i];
                }
            }
    }
}

// Grid (columns of the chunk, query heads).
static __global__ void relative_segmented_merge_kernel(const BF* sinks, const BF* gate,
                                                       RelativeSegmentedParams p, int begin,
                                                       const float* scratch, BF* out) {
    const bool ring = p.state.codec == Codec::Ring;
    const int x = blockIdx.x, c = begin + x, h = blockIdx.y;
    const int pos =
        p.frontier + c - __ldg(p.segments + 2 * segment_containing(p.segments, p.count, c));
    const int first     = relative_element(relative_first(pos, ring), ring, p.frontier, p.cut);
    const int n         = relative_element(pos, ring, p.frontier, p.cut) - first + 1;
    const long long row = static_cast<long long>(c) * 24 + h;
    extern __shared__ float factors[];
    relative_merge_row(scratch + (static_cast<long long>(x) * 24 + h) * p.slots * 130, n,
                       sinks[row], gate + row * 128, out + row * 128, p.state.codec == Codec::R4,
                       factors);
}
} // namespace ninfer::ops::detail
