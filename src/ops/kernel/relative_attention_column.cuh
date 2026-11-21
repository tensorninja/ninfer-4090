#pragma once

#include "ops/kernel/relative_attention.cuh"

namespace ninfer::ops::detail {
// A single-column CTA stages 32 keys concurrently. Four warps first partition QK
// along keys, then partition PV along value dimensions. The score, probability
// and PV fragments use precisely the same 16-key arithmetic as the prompt tile.
template <Codec C>
__global__ void relative_column_kernel(const BF* q, const BF* r, const BF* proj, RelativeParams p,
                                       RelativePlan plan, float* scratch) {
    constexpr bool quant = C != Codec::Bf16 && C != Codec::Ring;
    __shared__ __align__(16) Stage<C> sk[32][136], sv[32][136];
    __shared__ BF kr[quant && C != Codec::R4 ? 32 : 1][136];
    __shared__ __half rotated[C == Codec::R4 ? 3 : 1][128];
    __shared__ float scores[3][32];
    int b = blockIdx.z, head = blockIdx.x, split = blockIdx.y, warp = threadIdx.x / 32,
        l = threadIdx.x % 32, g = l / 4, s = l % 4;
    if (p.valid && !p.valid[b]) return;
    int pos = p.pos[b], lane = p.select[b], first = C == Codec::Ring ? max(0, pos - 1023) : 0;
    int origin = relative_split(first, C == Codec::Ring) + split,
        lo     = relative_split_start(origin, C == Codec::Ring),
        hi     = min(pos + 1, relative_split_start(origin + 1, C == Codec::Ring));
    if (lo >= hi) return; // merge reads only the active splits of this query
    unsigned qa[8][4] = {};
    int h = 3 * head + g;
    if constexpr (C == Codec::R4) {
        rotate_queries(q, rotated[0], 3, b, head);
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (g < 3) {
            int d = 16 * k + 2 * s;
            if constexpr (C == Codec::R4) {
                qa[k][0] = pair(rotated[g] + d);
                qa[k][2] = pair(rotated[g] + d + 8);
            } else {
                const BF* v = q + (b * 24 + h) * 128 + d;
                qa[k][0]    = pair(v);
                qa[k][2]    = pair(v + 8);
            }
        }
    float acc[4][4] = {}, m = -CUDART_INF_F, sum = 0;
    for (int base = lo; base < hi; base += 32) {
        if constexpr (!quant) {
#pragma unroll
            for (int u = threadIdx.x; u < 512; u += 128) {
                int n = u / 16, d = (u % 16) * 8, j = base + n;
                long long row = C == Codec::Ring ? ring_row(p, lane, head, j)
                                                 : page_row(p, lane, head, base) + n;
                int bytes     = j >= first && j < hi ? 16 : 0;
                cp_async_zfill<16, Cache::cg>(sk[n] + d,
                                              static_cast<const BF*>(p.k) + 128 * row + d, bytes);
                cp_async_zfill<16, Cache::cg>(sv[n] + d,
                                              static_cast<const BF*>(p.v) + 128 * row + d, bytes);
            }
            cp_commit();
            cp_wait<0>();
        } else if constexpr (C == Codec::R4) {
            for (int u = threadIdx.x; u < 512; u += 128) {
                int n = u / 16;
                stage_r4(p, page_row(p, lane, head, base) + n, base + n < hi, 8 * (u % 16), sk[n],
                         sv[n]);
            }
        } else {
            for (int unit = warp; unit < 64; unit += 4) {
                int n = unit / 2, group = unit % 2, j = base + n;
                if (j < hi) {
                    auto row = page_row(p, lane, head, j);
                    stage_group<C, true>(p, row, group, sk[n], kr[n]);
                    stage_group<C, false>(p, row, group, sv[n]);
                } else {
                    int d    = 64 * group + l;
                    sk[n][d] = sk[n][d + 32] = sv[n][d] = sv[n][d + 32] = kr[n][d] = kr[n][d + 32] =
                        __float2bfloat16(0);
                }
            }
        }
        __syncthreads();
        float sc[4] = {}, corr[4] = {};
        {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int d = 16 * k + 2 * s, n = 8 * warp + g;
                relative_mma<C>(sc[0], sc[1], sc[2], sc[3], qa[k][0], 0, qa[k][2], 0,
                                pair(sk[n] + d), pair(sk[n] + d + 8));
                if constexpr (quant && C != Codec::R4)
                    mma_bf16(corr[0], corr[1], corr[2], corr[3], qa[k][0], 0, qa[k][2], 0,
                             pair(kr[n] + d), pair(kr[n] + d + 8));
            }
        }
        if (g < 3) {
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                int n = warp * 8 + 2 * s + z, dist = pos - base - n;
                float bias = 0;
                if (unsigned(dist) < 1024u) {
#pragma unroll
                    for (int f = 0; f < 16; ++f)
                        bias = fmaf(float(r[(b * 24 + h) * 16 + f]), float(proj[1024 * f + dist]),
                                    bias);
                }
                if constexpr (quant && C != Codec::R4) sc[z] += corr[z];
                scores[g][n] = dist >= 0 && (C != Codec::Ring || dist < 1024)
                                   ? fmaf(sc[z], .08838834764831844f, bias)
                                   : -CUDART_INF_F;
            }
        }
        __syncthreads();
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            unsigned w[2] = {};
            float alpha   = 1;
            if (g < 3) {
                float score[4], ma = m;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    score[j] = scores[g][tile * 16 + 2 * s + j % 2 + 8 * (j / 2)];
                    ma       = fmaxf(ma, score[j]);
                }
                ma    = fmaxf(ma, __shfl_xor_sync(0xfff, ma, 1));
                ma    = fmaxf(ma, __shfl_xor_sync(0xfff, ma, 2));
                alpha = ma == m ? 1.f : expf(m - ma);
                m     = ma;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    score[j] = score[j] == -CUDART_INF_F ? 0 : expf(score[j] - ma);
                float den = (score[0] + score[1]) + (score[2] + score[3]);
                den += __shfl_xor_sync(0xfff, den, 1);
                den += __shfl_xor_sync(0xfff, den, 2);
                sum  = fmaf(alpha, sum, den);
                w[0] = probability_pair<C>(score[0], score[1]);
                w[1] = probability_pair<C>(score[2], score[3]);
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                int d   = (warp * 4 + n) * 8;
                auto* v = sv + 16 * tile;
                acc[n][0] *= alpha;
                acc[n][1] *= alpha;
                unsigned v0, v1;
                ldmatrix_x2_t(v0, v1, smem_addr(&v[l % 16][d]));
                relative_mma<C>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], w[0], 0, w[1], 0, v0,
                                v1);
            }
        }
        __syncthreads();
        if constexpr (C == Codec::Ring) break; // absolute ring splits span at most 32 keys
    }
    if (g < 3) {
        float* out = partial_ptr(scratch, plan, b, 0, h, split);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d      = warp * 32 + j * 8 + 2 * s;
            out[d]     = acc[j][0];
            out[d + 1] = acc[j][1];
        }
        if (warp == 0 && s == 0) {
            out[128] = m;
            out[129] = sum;
        }
    }
}
} // namespace ninfer::ops::detail
