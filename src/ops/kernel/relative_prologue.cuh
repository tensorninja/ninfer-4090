#pragma once
#include "ops/kernel/gqa_attention_kv_encode.cuh"
#include "ops/launcher/relative_attention.h"

namespace ninfer::ops::detail {
using BF = __nv_bfloat16;

struct RelativeGeometry {
    static constexpr int HeadDim = 128, KVHeads = 8;
};

using Codec = RelativeCodec;

__device__ inline float warp_sum_all(float v) {
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}

__device__ inline long long ring_row(RelativeParams p, int lane, int head, int pos) {
    return (static_cast<long long>(lane) * 8 + head) * p.stride + pos % 1032;
}

__device__ inline long long page_row(RelativeParams p, int lane, int head, int pos) {
    const int page = p.table[static_cast<long long>(lane) * p.stride + pos / 64];
    return (static_cast<long long>(page) * 8 + head) * 64 + (pos & 63);
}

__device__ inline float scale_value(const void* ptr, bool fp32, int i) {
    return fp32 ? static_cast<const float*>(ptr)[i]
                : __bfloat162float(static_cast<const BF*>(ptr)[i]);
}

template <int D>
__device__ void clip_query(BF* data, const void* scale, bool fp32, int head, int token, float tau,
                           bool live) {
    int l = threadIdx.x & 31;
    float x[(D + 31) / 32];
    float sq = 0;
    BF* row  = data + (static_cast<long long>(token) * 24 + head) * D;
#pragma unroll
    for (int j = 0; j < (D + 31) / 32; ++j) {
        int d = l + 32 * j;
        x[j]  = d < D && live ? float(row[d]) * scale_value(scale, fp32, head * D + d) : 0;
        sq    = fmaf(x[j], x[j], sq);
    }
    float clip = fminf(1.f, (D == 16 ? 8.f : 22.627416998f) / (sqrtf(warp_sum_all(sq)) + 1.e-6f));
#pragma unroll
    for (int j = 0; j < (D + 31) / 32; ++j)
        if (l + 32 * j < D)
            row[l + 32 * j] = __float2bfloat16(float(__float2bfloat16(x[j] * clip)) * tau);
}

template <Codec C>
__global__ void relative_prologue_kernel(BF* q, const BF* k, const BF* v, BF* r, const void* qs,
                                         const void* rs, bool qfp, bool rfp, RelativeParams p,
                                         int begin) {
    int c = begin + blockIdx.x, b = blockIdx.z, t = b * p.width + c, h = blockIdx.y,
        warp = threadIdx.x / 32, l = threadIdx.x & 31;
    bool live = !p.valid || c < p.valid[b];
    int pos   = live ? p.pos[t] : 0;
    if (warp < 3) {
        float tau =
            C == Codec::Ring ? 1.f : __fadd_rn(1.f, 0.1f * logf(fmaxf(1.f, (pos + 1) / 8192.f)));
        clip_query<128>(q, qs, qfp, h * 3 + warp, t, tau, live);
        clip_query<16>(r, rs, rfp, h * 3 + warp, t, tau, live);
        return;
    }
    if (!live) return;
    long long src = (static_cast<long long>(t) * 8 + h) * 128;
    float a[4], z[4], ss = 0, vs = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = k[src + l + 32 * j];
        z[j] = v[src + l + 32 * j];
        ss   = fmaf(a[j], a[j], ss);
        vs   = fmaf(z[j], z[j], vs);
    }
    float clip = fminf(1.f, 22.627416998f / (sqrtf(warp_sum_all(ss)) + 1.e-6f));
    float inv  = rsqrtf(warp_sum_all(vs) / 128.f + 1.e-6f);
    int lane   = p.select[b];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = float(__float2bfloat16(a[j] * clip));
        z[j] = float(__float2bfloat16(z[j] * inv));
    }
    if constexpr (C == Codec::Ring || C == Codec::Bf16) {
        long long row = C == Codec::Ring ? ring_row(p, lane, h, pos) : page_row(p, lane, h, pos);
        BF* ck        = static_cast<BF*>(p.k) + 128 * row;
        BF* cv        = static_cast<BF*>(p.v) + 128 * row;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = l + 32 * j;
            if constexpr (C == Codec::Ring)
                if (p.dk && pos >= 1032 && c >= 9) {
                    static_cast<BF*>(p.dk)[src + d] = ck[d];
                    static_cast<BF*>(p.dv)[src + d] = cv[d];
                }
            ck[d] = __float2bfloat16(a[j]);
            cv[d] = __float2bfloat16(z[j]);
        }
    } else {
        int page = l == 0 ? p.table[static_cast<long long>(lane) * p.stride + pos / 64] : 0;
#pragma unroll
        for (int g = 0; g < 2; ++g)
            gqa_kv_encode_group<RelativeGeometry, C != Codec::I8, C != Codec::I8, C != Codec::I8,
                                C == Codec::R4, C == Codec::E8>(
                a[2 * g], a[2 * g + 1], z[2 * g], z[2 * g + 1], page, h, g, pos & 63, l,
                static_cast<int8_t*>(p.k), static_cast<uint8_t*>(p.v), static_cast<__half*>(p.ks),
                static_cast<__half*>(p.vs));
    }
}
} // namespace ninfer::ops::detail
