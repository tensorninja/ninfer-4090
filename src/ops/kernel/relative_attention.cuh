#pragma once
#include "ops/common/mma.cuh"
#include "ops/kernel/relative_prologue.cuh"
#include <math_constants.h>

namespace ninfer::ops::detail {
// Prologue normalization bounds Q/K/V before storage. In the rotated RK4 basis,
// packed half2 dequantization can feed FP16 MMA directly, with FP32 accumulation.
// Other codecs retain BF16 staging. Prompt and decode use the same operand types.
template <Codec C>
using Stage = std::conditional_t<C == Codec::R4, __half, BF>;

template <Codec C>
__device__ inline unsigned probability_pair(float x, float y) {
    if constexpr (C == Codec::R4) {
        auto v = __floats2half2_rn(x, y);
        return *reinterpret_cast<const unsigned*>(&v);
    } else
        return pack_bf16x2(x, y);
}

template <Codec C, typename... Operands>
__device__ inline void relative_mma(float& x, float& y, float& z, float& w, Operands... operands) {
    if constexpr (C == Codec::R4)
        mma_f16(x, y, z, w, operands...);
    else
        mma_bf16(x, y, z, w, operands...);
}

__device__ inline void rotate_queries(const BF* q, __half* dst, int rows, int base, int head) {
    int l = threadIdx.x % 32;
    for (int row = threadIdx.x / 32; row < rows; row += 4) {
        const BF* src = q + ((base + row / 3) * 24 + 3 * head + row % 3) * 128;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float x = src[g * 64 + l], y = src[g * 64 + l + 32];
            gqa_kv_hadamard64(x, y);
            int d       = row * 128 + g * 64 + l;
            dst[d]      = __float2half_rn(x);
            dst[d + 32] = __float2half_rn(y);
        }
    }
}

__device__ inline void stage_r4(RelativeParams p, long long row, bool live, int d, __half* k,
                                __half* v) {
    int4 keys{}, vals{};
    if (live) {
        keys = gqa_kv_dequant_mr4x8_f16(static_cast<const unsigned*>(p.k)[16 * row + d / 8],
                                        static_cast<const __half*>(p.ks)[2 * row + d / 64]);
        vals = gqa_kv_dequant_mr4x8_f16(static_cast<const unsigned*>(p.v)[16 * row + d / 8],
                                        static_cast<const __half*>(p.vs)[2 * row + d / 64]);
    }
    store_vec(k + d, keys);
    store_vec(v + d, vals);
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

template <class T>
__device__ inline unsigned pair(const T* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

// QK, online softmax and PV of one staged 16-key tile at absolute position `tile` for a thread's
// two query rows. Key j is visible to row i when j <= last[i] and, on rings, pos[i]-j < 1024. A
// fully masked tile leaves the row's state unchanged, so the result of a row never depends on the
// tiles staged for other rows of its CTA.
template <Codec C, bool Compensated, bool Prepared = false>
__device__ __forceinline__ void
relative_tile(const Stage<C> (*sk)[136], const Stage<C> (*sv)[136], const BF (*kr)[136],
              const unsigned (&qa)[8][4], const float (&rel)[2][16], const int (&pos)[2],
              const int (&last)[2], int tile, const BF* proj, float (&acc)[16][4], float (&mx)[2],
              float (&sum)[2], const float* bias0 = nullptr, const float* bias1 = nullptr) {
    const int l = threadIdx.x % 32, gr = l / 4, sub = l % 4;
    float sc[2][4] = {};
    unsigned weights[4];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned b0, b1;
            ldmatrix_x2(b0, b1, smem_addr(&sk[8 * n + l % 8][16 * k + 8 * ((l / 8) % 2)]));
            relative_mma<C>(sc[n][0], sc[n][1], sc[n][2], sc[n][3], qa[k][0], qa[k][1], qa[k][2],
                            qa[k][3], b0, b1);
        }
        if constexpr (Compensated) {
            float corr[4] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k)
                mma_bf16(corr[0], corr[1], corr[2], corr[3], qa[k][0], qa[k][1], qa[k][2], qa[k][3],
                         pair(kr[8 * n + gr] + 16 * k + 2 * sub),
                         pair(kr[8 * n + gr] + 16 * k + 8 + 2 * sub));
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[n][j] += corr[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float ma = mx[i];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int key    = tile + 8 * n + 2 * sub + j;
                int dist   = pos[i] - key;
                float bias = 0;
                if (static_cast<unsigned>(dist) < 1024u) {
                    if constexpr (Prepared)
                        bias = (i ? bias1 : bias0)[dist];
                    else
#pragma unroll
                        for (int f = 0; f < 16; ++f)
                            bias = fmaf(rel[i][f], float(proj[1024 * f + dist]), bias);
                }
                auto& s = sc[n][2 * i + j];
                s       = key <= last[i] && (C != Codec::Ring || dist < 1024)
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
            weights[2 * n + i] = probability_pair<C>(v0, v1);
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
        unsigned v0, v1;
        ldmatrix_x2_t(v0, v1, smem_addr(&sv[l % 16][8 * n]));
        relative_mma<C>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], weights[0], weights[1],
                        weights[2], weights[3], v0, v1);
    }
}

// Fixed-order merge of a query row's n split partials at ptr (stride 130) with its sink, then the
// sigmoid output gate. One 128-thread CTA per row; factors holds n floats of shared memory.
__device__ __forceinline__ void relative_merge_row(const float* ptr, int n, float sink,
                                                   const BF* gate, BF* out, bool rotated,
                                                   float* factors) {
    __shared__ float tmp[128];
    const int d = threadIdx.x;
    float m     = sink;
    for (int s = d; s < n; s += 128) m = fmaxf(m, ptr[s * 130 + 128]);
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, off));
    if (!(d % 32)) tmp[d / 32] = m;
    __syncthreads();
    m = fmaxf(fmaxf(tmp[0], tmp[1]), fmaxf(tmp[2], tmp[3]));
    __syncthreads();
    float den = d == 0 ? expf(sink - m) : 0;
    for (int s = d; s < n; s += 128) {
        float a    = expf(ptr[s * 130 + 128] - m);
        factors[s] = a;
        den        = fmaf(a, ptr[s * 130 + 129], den);
    }
    tmp[d] = den;
    __syncthreads();
    if (d < 32) {
        // Preserve the old descending-stride FP32 sum tree, but once values
        // from the other warps are incorporated no CTA barriers are needed.
        den = (den + tmp[d + 64]) + (tmp[d + 32] + tmp[d + 96]);
        for (int off = 16; off; off >>= 1) den += __shfl_down_sync(~0u, den, off);
        if (!d) tmp[0] = den;
    }
    __syncthreads();
    den = tmp[0];
    if (rotated) __syncthreads();
    float num = 0;
#pragma unroll 4
    for (int s = 0; s < n; ++s) num = fmaf(factors[s], ptr[s * 130 + d], num);
    if (rotated) {
        tmp[d] = num / den;
        __syncthreads();
        if (d < 64) {
            int i   = (d / 32) * 64 + d % 32;
            float x = tmp[i], y = tmp[i + 32];
            gqa_kv_hadamard64(x, y);
            out[i]      = __float2bfloat16(x * sigmoid(float(gate[i])));
            out[i + 32] = __float2bfloat16(y * sigmoid(float(gate[i + 32])));
        }
    } else
        out[d] = __float2bfloat16(num / den * sigmoid(float(gate[d])));
}

// Per warp: four query heads by 128 relative distances. Read the contiguous
// projection plane once for all four heads, preserving the 16 ordered FFMA.
template <bool Rotate>
__global__ void relative_prepare_kernel(const BF* q, const BF* r, const BF* proj, RelativeParams p,
                                        RelativePlan plan, int begin, int count, float* biases,
                                        __half* qr) {
    int l = threadIdx.x % 32, b = blockIdx.z;
    int h    = blockIdx.y * 16 + 4 * (threadIdx.x / 32);
    int live = p.valid ? min(count, p.valid[b] - begin) : count;
    if (h >= live * 24) return; // 24 heads is a multiple of four
    int src = (b * p.width + begin) * 24 + h, dst = b * plan.columns * 24 + h;
    int d = 128 * blockIdx.x + l * 4;
    float acc[4][4]{};
#pragma unroll
    for (int f = 0; f < 16; ++f) {
        auto v = load_vec<uint2>(proj + f * 1024 + d);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float coeff = r[(src + i) * 16 + f];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = fmaf(coeff, float(reinterpret_cast<BF*>(&v)[j]), acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        store_vec(biases + (dst + i) * 1024 + d,
                  make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]));
        if constexpr (Rotate)
            if (!blockIdx.x) {
                for (int g = 0; g < 2; ++g) {
                    int off = 64 * g + l;
                    float x = q[(src + i) * 128 + off], y = q[(src + i) * 128 + off + 32];
                    gqa_kv_hadamard64(x, y);
                    qr[(dst + i) * 128 + off]      = __float2half_rn(x);
                    qr[(dst + i) * 128 + off + 32] = __float2half_rn(y);
                }
            }
    }
}

// Four warps share a 16-key K/V tile. Each warp packs five query columns times three GQA
// heads into the M axis. This very same MMA arithmetic also handles a single live query.
template <Codec C, bool Prepared = false>
__global__ void relative_partial_kernel(const BF* q, const BF* r, const BF* proj, RelativeParams p,
                                        RelativePlan plan, int begin, int count, float* scratch,
                                        const float* biases, const __half* qr) {
    __shared__ __align__(16) Stage<C> sk[16][136], sv[16][136];
    // QK is sensitive to rounding a decoded K a second time, particularly for rotated
    // INT8 keys. Keep the residual of the MMA staging cast for quantized key planes.
    constexpr bool compensated = C != Codec::Bf16 && C != Codec::Ring && C != Codec::R4;
    __shared__ BF kr[compensated ? 16 : 1][136];
    __shared__ __half rotated[C == Codec::R4 && !Prepared ? 60 : 1][128];
    int warp = threadIdx.x / 32, l = threadIdx.x % 32, gr = l / 4, sub = l % 4;
    int split = blockIdx.x, kv = blockIdx.y % 8, b = blockIdx.y / 8, blockcol = 20 * blockIdx.z,
        start      = begin + blockcol;
    const int live = p.valid ? p.valid[b] : p.width, lane = p.select[b];
    const int base   = live ? p.pos[b * p.width] : 0;
    const int first  = C == Codec::Ring ? max(0, base + start - 1023) : 0;
    const int origin = relative_split(first, C == Codec::Ring) + split;
    const int lo     = relative_split_start(origin, C == Codec::Ring);
    const int hi     = min(min(base + begin + count, base + live), base + start + 20);
    if (lo >= hi) return; // merge only reads this row's visible splits
    int cols[2], heads[2], pos[2];
    unsigned qa[8][4];
    if constexpr (C == Codec::R4 && !Prepared) {
        rotate_queries(q, rotated[0], 3 * max(0, min(20, min(begin + count, live) - start)),
                       b * p.width + start, kv);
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
                const __half* v = Prepared
                                      ? qr + ((b * plan.columns + c - begin) * 24 + heads[i]) * 128
                                      : rotated[ix];
                qa[j][i]        = valid ? pair(v + d) : 0;
                qa[j][2 + i]    = valid ? pair(v + d + 8) : 0;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if constexpr (!Prepared) rel[i][j] = valid ? float(r[16 * row + j]) : 0.f;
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
                stage_r4(p, page_row(p, lane, kv, tile) + n, tile + n < hi, 8 * (u % 16), sk[n],
                         sv[n]);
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
        const auto bias = [&](int i) {
            return Prepared
                       ? biases +
                             ((b * plan.columns + max(0, cols[i] - begin)) * 24 + heads[i]) * 1024
                       : nullptr;
        };
        relative_tile<C, compensated, Prepared>(sk, sv, kr, qa, rel, pos, pos, tile, proj, acc, mx,
                                                sum, bias(0), bias(1));
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (cols[i] >= 0) {
            float* ptr = partial_ptr(scratch, plan, b, cols[i] - begin, heads[i], split);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(ptr + 8 * n + 2 * sub) =
                    make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
            }
            if (!sub) {
                ptr[128] = mx[i];
                ptr[129] = sum[i];
            }
        }
}

static __global__ void relative_merge_kernel(const BF* sinks, const BF* gate, RelativeParams p,
                                             RelativePlan plan, int begin, const float* scratch,
                                             BF* out) {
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
    relative_merge_row(ptr, n, sinks[row], gate + row * 128, out + row * 128, p.codec == Codec::R4,
                       factors);
}
} // namespace ninfer::ops::detail
