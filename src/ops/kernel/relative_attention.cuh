#pragma once
#include "ops/common/mma.cuh"
#include "ops/kernel/relative_prologue.cuh"
#include <math_constants.h>

namespace ninfer::ops::detail {
// RK4 scores stay in the stored orthonormal basis. The query is rotated once per
// query tile, not the keys and values once per key. Retain its BF16 residual so
// this remains an A16 attention route; odd midrise codes are exact MMA operands.
__device__ inline void rotate_queries(const BF* q, BF* high, BF* low, int rows, int base,
                                      int head) {
    int l = threadIdx.x % 32;
    for (int row = threadIdx.x / 32; row < rows; row += 4) {
        const BF* src = q + ((base + row / 3) * 24 + 3 * head + row % 3) * 128;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float x = src[g * 64 + l], y = src[g * 64 + l + 32];
            gqa_kv_hadamard64(x, y);
            int d = row * 128 + g * 64 + l;
            BF a = __float2bfloat16(x), b = __float2bfloat16(y);
            high[d]      = a;
            high[d + 32] = b;
            low[d]       = __float2bfloat16(x - float(a));
            low[d + 32]  = __float2bfloat16(y - float(b));
        }
    }
}

__device__ inline void stage_r4(RelativeParams p, int lane, int head, int j, int hi, int d, BF* k,
                                BF* v, float* ks) {
    uint2 ck{}, cv{};
    float kscale = 0, vscale = 0;
    if (j < hi) {
        auto row = page_row(p, lane, head, j);
        ck       = gqa_kv_unpack_mr4x8(static_cast<const unsigned*>(p.k)[16 * row + d / 8]);
        cv       = gqa_kv_unpack_mr4x8(static_cast<const unsigned*>(p.v)[16 * row + d / 8]);
        kscale   = static_cast<const __half*>(p.ks)[2 * row + d / 64];
        vscale   = static_cast<const __half*>(p.vs)[2 * row + d / 64];
    }
    if (d % 64 == 0) ks[d / 64] = kscale;
    uint4 keys, vals;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto* kc                              = reinterpret_cast<int8_t*>(&ck) + 2 * i;
        auto* vc                              = reinterpret_cast<int8_t*>(&cv) + 2 * i;
        reinterpret_cast<unsigned*>(&keys)[i] = pack_bf16x2(kc[0], kc[1]);
        reinterpret_cast<unsigned*>(&vals)[i] = pack_bf16x2(vc[0] * vscale, vc[1] * vscale);
    }
    *reinterpret_cast<uint4*>(k + d) = keys;
    *reinterpret_cast<uint4*>(v + d) = vals;
}

// Eight keys x a 64-dimension block. The FP16 scale varies by key, so apply
// it only after contracting the complete group. Shared between narrow/prompt.
__device__ inline void r4_scores(float sc[4], const unsigned qa[8][4], const unsigned qlo[8][4],
                                 BF (*k)[136], const float (*ks)[2], int lane) {
    int g = lane / 4, s = lane % 4;
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        float hi[4] = {}, lo[4] = {};
#pragma unroll
        for (int tile = group * 4; tile < group * 4 + 4; ++tile) {
            int d       = 16 * tile + 2 * s;
            unsigned b0 = load_vec<unsigned>(k[g] + d), b1 = load_vec<unsigned>(k[g] + d + 8);
            mma_bf16(hi[0], hi[1], hi[2], hi[3], qa[tile][0], qa[tile][1], qa[tile][2], qa[tile][3],
                     b0, b1);
            mma_bf16(lo[0], lo[1], lo[2], lo[3], qlo[tile][0], qlo[tile][1], qlo[tile][2],
                     qlo[tile][3], b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = fmaf(hi[i] + lo[i], ks[2 * s + i % 2][group], sc[i]);
    }
}

// Decode one pair of 32-wide halves in the represented basis. For rotated rows we invert
// H64 before the private BF16 MMA staging cast, not after the sigmoid output gate.
template <Codec C, bool Key>
__device__ void stage_group(RelativeParams p, long long row, int g, BF* dst,
                            BF* residual = nullptr) {
    const int l       = threadIdx.x & 31;
    const void* codes = Key ? p.k : p.v;
    float x[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int d = 64 * g + 32 * j + l;
        if constexpr (C == Codec::Bf16 || C == Codec::Ring)
            x[j] = static_cast<const BF*>(codes)[row * 128 + d];
        else {
            float s = static_cast<const __half*>(Key ? p.ks : p.vs)[row * 2 + g];
            if constexpr (C == Codec::E8 && Key) {
                auto* code = static_cast<const uint8_t*>(codes) + row * 32 + 2 * (d / 8);
                alignas(8) int8_t v[8];
                e8_root_decode_8d_fast(code[0], code[1], v);
                x[j] = v[d & 7] * s;
            } else if constexpr (C == Codec::I8 || (C == Codec::R8 && Key))
                x[j] = static_cast<const int8_t*>(codes)[row * 128 + d] * s;
            else {
                auto* code = static_cast<const unsigned*>(codes) + row * 16 + d / 8;
                uint2 v    = gqa_kv_unpack_mr4x8(*code);
                x[j]       = reinterpret_cast<const int8_t*>(&v)[d & 7] * s;
            }
        }
    }
    if constexpr (C == Codec::R8 || C == Codec::R4 || C == Codec::E8) gqa_kv_hadamard64(x[0], x[1]);
    dst[l + 64 * g]      = __float2bfloat16(x[0]);
    dst[l + 32 + 64 * g] = __float2bfloat16(x[1]);
    if constexpr (Key && C != Codec::Ring && C != Codec::Bf16) {
        residual[l + 64 * g]      = __float2bfloat16(x[0] - float(dst[l + 64 * g]));
        residual[l + 32 + 64 * g] = __float2bfloat16(x[1] - float(dst[l + 32 + 64 * g]));
    }
}

__device__ inline float* partial_ptr(float* scratch, RelativePlan plan, int b, int col, int head,
                                     int split) {
    return scratch + (((b * plan.columns + col) * 24 + head) * plan.splits + split) * 130;
}

__device__ inline unsigned pair(const BF* p) { return *reinterpret_cast<const unsigned*>(p); }

// Four warps share a 16-key K/V tile. Each warp packs five query columns times three GQA
// heads into the M axis. This very same MMA arithmetic also handles a single live query.
template <Codec C>
__global__ void relative_partial_kernel(const BF* q, const BF* r, const BF* proj, RelativeParams p,
                                        RelativePlan plan, int begin, int count, float* scratch) {
    __shared__ BF sk[16][136], sv[16][136];
    // QK is sensitive to rounding a decoded K a second time, particularly for rotated
    // INT8 keys. Keep the residual of the MMA staging cast for quantized key planes.
    constexpr bool compensated = C != Codec::Bf16 && C != Codec::Ring && C != Codec::R4;
    __shared__ BF kr[compensated ? 16 : 1][136];
    __shared__ BF rotated[C == Codec::R4 ? 60 : 1][128], residual[C == Codec::R4 ? 60 : 1][128];
    __shared__ float scales[16][2];
    int warp = threadIdx.x / 32, l = threadIdx.x % 32, gr = l / 4, sub = l % 4;
    int split = blockIdx.x, kv = blockIdx.y % 8, b = blockIdx.y / 8, blockcol = 20 * blockIdx.z,
        start      = begin + blockcol;
    const int live = p.valid ? p.valid[b] : p.width, lane = p.select[b];
    const int base   = live ? p.pos[b * p.width] : 0;
    const int first  = C == Codec::Ring ? max(0, base + start - 1023) : 0;
    const int origin = relative_split(first, C == Codec::Ring) + split;
    const int lo     = relative_split_start(origin, C == Codec::Ring);
    const int hi     = min(min(base + begin + count, base + live), base + start + 20);
    int cols[2], heads[2], pos[2];
    unsigned qa[8][4];
    unsigned qlo[8][4];
    if constexpr (C == Codec::R4) {
        rotate_queries(q, rotated[0], residual[0],
                       3 * max(0, min(20, min(begin + count, live) - start)), b * p.width + start,
                       kv);
        __syncthreads();
    }
    float rel[2][16];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int m = 8 * i + gr, c = start + 5 * warp + m / 3;
        bool valid    = m < 15 && c < min(begin + count, live);
        cols[i]       = (m < 15 && c < begin + count) ? c : -1;
        heads[i]      = 3 * kv + m % 3;
        pos[i]        = valid ? base + c : -1;
        long long row = (static_cast<long long>(b * p.width + c) * 24 + heads[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qa[j][i]     = valid ? pair(q + 128 * row + 16 * j + 2 * sub) : 0;
            qa[j][2 + i] = valid ? pair(q + 128 * row + 16 * j + 8 + 2 * sub) : 0;
            if constexpr (C == Codec::R4) {
                int ix = warp * 15 + m, d = 16 * j + 2 * sub;
                qa[j][i]      = valid ? pair(rotated[ix] + d) : 0;
                qa[j][2 + i]  = valid ? pair(rotated[ix] + d + 8) : 0;
                qlo[j][i]     = valid ? pair(residual[ix] + d) : 0;
                qlo[j][2 + i] = valid ? pair(residual[ix] + d + 8) : 0;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) rel[i][j] = valid ? float(r[16 * row + j]) : 0.f;
    }
    float acc[16][4] = {}, mx[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};
    for (int tile = lo; tile < min(hi, relative_split_start(origin + 1, C == Codec::Ring));
         tile += 16) {
        // Each warp stages 64 dimensions per iteration. Keys outside the group's entire
        // live interval are zero-filled without touching unmapped or overwritten storage.
        if constexpr (C == Codec::Ring || C == Codec::Bf16) {
// Each half-warp streams one complete contiguous head row as 16-byte loads.
// Bulk staging matters on decode: a tile is used by only three query heads.
#pragma unroll
            for (int u = threadIdx.x; u < 256; u += 128) {
                int n = u / 16, j = tile + n, d = 8 * (u % 16);
                uint4 a{}, v{};
                if (j >= first && j < hi) {
                    long long row;
                    const BF* keys = static_cast<const BF*>(p.k);
                    const BF* vals = static_cast<const BF*>(p.v);
                    if constexpr (C == Codec::Ring) {
                        int evict = j + 1032 - base;
                        if (evict >= 0 && evict < live) {
                            keys = static_cast<const BF*>(p.dk);
                            vals = static_cast<const BF*>(p.dv);
                            row  = (b * p.width + evict) * 8 + kv;
                        } else
                            row = ring_row(p, lane, kv, j);
                    } else
                        row = page_row(p, lane, kv, j);
                    a = load_vec<uint4>(keys + row * 128 + d);
                    v = load_vec<uint4>(vals + row * 128 + d);
                }
                *reinterpret_cast<uint4*>(&sk[n][d]) = a;
                *reinterpret_cast<uint4*>(&sv[n][d]) = v;
            }
        } else if constexpr (C == Codec::R4) {
            for (int u = threadIdx.x; u < 256; u += 128) {
                int n = u / 16;
                stage_r4(p, lane, kv, tile + n, hi, 8 * (u % 16), sk[n], sv[n], scales[n]);
            }
        } else
            for (int unit = warp; unit < 32; unit += 4) {
                int n = unit / 2, g = unit % 2, j = tile + n;
                if (j >= first && j < hi) {
                    auto row = page_row(p, lane, kv, j);
                    stage_group<C, true>(p, row, g, sk[n], kr[n]);
                    stage_group<C, false>(p, row, g, sv[n]);
                } else {
                    sk[n][64 * g + l] = sk[n][64 * g + l + 32] = __float2bfloat16(0);
                    sv[n][64 * g + l] = sv[n][64 * g + l + 32] = __float2bfloat16(0);
                    if constexpr (compensated)
                        kr[n][64 * g + l] = kr[n][64 * g + l + 32] = __float2bfloat16(0);
                }
            }
        __syncthreads();
        float sc[2][4] = {};
        unsigned weights[4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            if constexpr (C == Codec::R4)
                r4_scores(sc[n], qa, qlo, sk + 8 * n, scales + 8 * n, l);
            else {
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    mma_bf16(sc[n][0], sc[n][1], sc[n][2], sc[n][3], qa[k][0], qa[k][1], qa[k][2],
                             qa[k][3], pair(sk[8 * n + gr] + 16 * k + 2 * sub),
                             pair(sk[8 * n + gr] + 16 * k + 8 + 2 * sub));
                if constexpr (compensated) {
                    float corr[4] = {};
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        mma_bf16(corr[0], corr[1], corr[2], corr[3], qa[k][0], qa[k][1], qa[k][2],
                                 qa[k][3], pair(kr[8 * n + gr] + 16 * k + 2 * sub),
                                 pair(kr[8 * n + gr] + 16 * k + 8 + 2 * sub));
#pragma unroll
                    for (int j = 0; j < 4; ++j) sc[n][j] += corr[j];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ma = mx[i];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int dist   = pos[i] - (tile + 8 * n + 2 * sub + j);
                    float bias = 0;
                    if (static_cast<unsigned>(dist) < 1024u) {
#pragma unroll
                        for (int f = 0; f < 16; ++f)
                            bias = fmaf(rel[i][f], float(proj[1024 * f + dist]), bias);
                    }
                    auto& s = sc[n][2 * i + j];
                    s       = dist >= 0 && (C != Codec::Ring || dist < 1024)
                                  ? fmaf(s, 0.08838834764831844f, bias)
                                  : -CUDART_INF_F;
                    ma      = fmaxf(ma, s);
                }
            }
            ma          = fmaxf(ma, __shfl_xor_sync(0xffffffff, ma, 1));
            ma          = fmaxf(ma, __shfl_xor_sync(0xffffffff, ma, 2));
            float alpha = ma == mx[i] ? 1.f : expf(mx[i] - ma);
            mx[i]       = ma;
            float den   = 0;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float v0 = sc[n][2 * i] == -CUDART_INF_F ? 0 : expf(sc[n][2 * i] - ma);
                float v1 = sc[n][2 * i + 1] == -CUDART_INF_F ? 0 : expf(sc[n][2 * i + 1] - ma);
                weights[2 * n + i] = pack_bf16x2(v0, v1);
                den += v0 + v1;
            }
            den += __shfl_xor_sync(0xffffffff, den, 1);
            den += __shfl_xor_sync(0xffffffff, den, 2);
            sum[i] = fmaf(alpha, sum[i], den);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][2 * i] *= alpha;
                acc[n][2 * i + 1] *= alpha;
            }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d       = 8 * n + gr;
            unsigned v0 = pack_bf16x2(sv[2 * sub][d], sv[2 * sub + 1][d]);
            unsigned v1 = pack_bf16x2(sv[8 + 2 * sub][d], sv[9 + 2 * sub][d]);
            mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], weights[0], weights[1], weights[2],
                     weights[3], v0, v1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (cols[i] >= 0) {
            float* ptr = partial_ptr(scratch, plan, b, cols[i] - begin, heads[i], split);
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

__global__ void relative_merge_kernel(const BF* sinks, const BF* gate, RelativeParams p,
                                      RelativePlan plan, int begin, const float* scratch, BF* out) {
    int h = blockIdx.y, b = blockIdx.z, c = blockIdx.x, t = b * p.width + begin + c,
        d         = threadIdx.x;
    long long row = static_cast<long long>(t) * 24 + h;
    if (p.valid && begin + c >= p.valid[b]) {
        out[row * 128 + d] = __float2bfloat16(0);
        return;
    }
    bool ring = p.codec == Codec::Ring;
    int pos = p.pos[t], first = ring ? relative_split(max(0, pos - 1023), true) : 0;
    int group_first = ring ? relative_split(max(0, pos - c % 20 - 1023), true) : 0;
    int n           = relative_split(pos, ring) - first + 1;
    const float* ptr =
        scratch + ((((b * plan.columns + c) * 24 + h) * plan.splits) + first - group_first) * 130;
    extern __shared__ float factors[];
    __shared__ float tmp[128];
    float m = sinks[row];
    for (int s = d; s < n; s += 128) m = fmaxf(m, ptr[s * 130 + 128]);
    tmp[d] = m;
    __syncthreads();
    for (int off = 64; off; off >>= 1) {
        if (d < off) tmp[d] = fmaxf(tmp[d], tmp[d + off]);
        __syncthreads();
    }
    m = tmp[0];
    __syncthreads();
    float den = d == 0 ? expf(float(sinks[row]) - m) : 0;
    for (int s = d; s < n; s += 128) {
        float a    = expf(ptr[s * 130 + 128] - m);
        factors[s] = a;
        den        = fmaf(a, ptr[s * 130 + 129], den);
    }
    tmp[d] = den;
    __syncthreads();
    for (int off = 64; off; off >>= 1) {
        if (d < off) tmp[d] += tmp[d + off];
        __syncthreads();
    }
    den = tmp[0];
    if (p.codec == Codec::R4) __syncthreads();
    float num = 0;
    for (int s = 0; s < n; ++s) num = fmaf(factors[s], ptr[s * 130 + d], num);
    if (p.codec == Codec::R4) {
        tmp[d] = num / den;
        __syncthreads();
        if (d < 64) {
            int i   = (d / 32) * 64 + d % 32;
            float x = tmp[i], y = tmp[i + 32];
            gqa_kv_hadamard64(x, y);
            out[row * 128 + i] = __float2bfloat16(x * sigmoid(float(gate[row * 128 + i])));
            out[row * 128 + i + 32] =
                __float2bfloat16(y * sigmoid(float(gate[row * 128 + i + 32])));
        }
    } else
        out[row * 128 + d] = __float2bfloat16(num / den * sigmoid(float(gate[row * 128 + d])));
}
} // namespace ninfer::ops::detail
