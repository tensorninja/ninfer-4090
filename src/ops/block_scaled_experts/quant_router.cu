#include "ops/block_scaled_experts/launch.h"
#include "core/device.h"
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cfloat>

namespace ninfer::ops::detail {
namespace {
template <int W>
__device__ float group_max(float v, unsigned mask) {
    for (int i = 1; i < W; i *= 2) v = fmaxf(v, __shfl_xor_sync(mask, v, i, W));
    return v;
}

__device__ uint8_t e2m1(float v) {
    float a = fabsf(v);
    return (__float_as_uint(v) >> 28 & 8) | (a > 5        ? 7
                                             : a >= 3.5f  ? 6
                                             : a > 2.5f   ? 5
                                             : a >= 1.75f ? 4
                                             : a > 1.25f  ? 3
                                             : a >= .75f  ? 2
                                             : a > .25f   ? 1
                                                          : 0);
}

struct Candidate {
    int code;
    uint8_t scale;
    float error;
};

__device__ Candidate candidate(float v, float b, float enc, float dec, float outer, float f,
                               unsigned mask) {
    __nv_fp8_e4m3 scale(fminf(__fmul_rn(b, __fmul_rn(enc, f)), 448.f));
    float s = float(scale);
    int q   = e2m1(__fmul_rn(v, fminf(__fdiv_rn(1.f, __fmul_rn(s, dec)), FLT_MAX)));
    constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float err =
        fabsf(__fsub_rn(__fmul_rn(__fmul_rn((q & 8 ? -1.f : 1.f) * levels[q & 7], s), outer), v));
    for (int i = 1; i < 16; i *= 2) err = __fadd_rn(err, __shfl_xor_sync(mask, err, i, 16));
    return {q, scale.__x, err};
}

constexpr int kQuantThreads = 128;

// Each tile independently finds the row maximum. For short expert rows this avoids
// a global reduction and lets many SMs encode disjoint groups in the same launch.
template <bool Nv>
__device__ void quant_tile(const __nv_bfloat16* x, uint8_t* q, uint8_t* sc, float* amax, int k,
                           int tile, int tiles) {
    size_t row = blockIdx.x;
    x += row * k;
    q += row * (Nv ? k / 2 : k);
    sc += row * (Nv ? k / 16 : k / 32);
    __shared__ unsigned sm[kQuantThreads / 32];
    float enc = 0, dec = 0, outer = 0;
    bool valid = true;
    if constexpr (Nv) {
        unsigned mag = 0;
        if (reinterpret_cast<uintptr_t>(x) % 16 == 0) {
            unsigned pair = 0;
            for (int64_t i = threadIdx.x; i < k / 8; i += kQuantThreads) {
                uint4 p = reinterpret_cast<const uint4*>(x)[i];
                for (unsigned v : {p.x, p.y, p.z, p.w}) pair = __vmaxu2(pair, v & 0x7fff7fffu);
            }
            mag = max(pair >> 16, pair & 0xffff);
        } else {
            for (int64_t i = threadIdx.x; i < k; i += kQuantThreads)
                mag = max(mag, __bfloat16_as_ushort(x[i]) & 0x7fffu);
        }
        mag = __reduce_max_sync(~0u, mag);
        if (!(threadIdx.x % 32)) sm[threadIdx.x / 32] = mag;
        __syncthreads();
        mag     = __reduce_max_sync(~0u, sm[threadIdx.x % (kQuantThreads / 32)]);
        float m = __uint_as_float(mag << 16);
        valid   = mag < 0x7f80;
        if (!threadIdx.x && !tile) amax[row] = valid ? m : __uint_as_float(0x7fc00000);
        enc   = fminf(__fdiv_rn(1536.f, m), FLT_MAX);
        dec   = __fdiv_rn(1.f, enc);
        outer = __fmul_rn(m, 1.f / 1536);
    }
    for (int64_t i = tile * kQuantThreads + threadIdx.x; i < k; i += tiles * kQuantThreads) {
        float v       = float(x[i]);
        unsigned mask = __activemask();
        if constexpr (Nv) {
            float b     = group_max<16>(fabsf(v), mask);
            Candidate c = candidate(v, b, enc, dec, outer, 1.f / 6, mask),
                      d = candidate(v, b, enc, dec, outer, .25f, mask);
            if (d.error < c.error) c = d;
            int hi = __shfl_xor_sync(mask, c.code, 1);
            if (!(i % 2)) q[i / 2] = valid ? c.code | (hi << 4) : 0;
            if (!(i % 16)) sc[i / 16] = valid ? c.scale : 0;
        } else {
            float raw  = __fmul_rn(group_max<32>(fabsf(v), mask), 1.f / 448);
            unsigned e = isnan(raw) ? 255
                         : raw <= 0x1p-127f
                             ? 0
                             : min(((__float_as_uint(raw) + 0x7fffff) >> 23) & 255, 254u);
            float inv  = e == 0     ? 0x1p127f
                         : e == 255 ? 0.f
                                    : __fdiv_rn(1.f, __uint_as_float(e << 23));
            float y    = __fmul_rn(v, inv);
            q[i]       = isnan(y) ? 127 : __nv_fp8_e4m3(fminf(448.f, fmaxf(-448.f, y))).__x;
            if (!(i % 32)) sc[i / 32] = e;
        }
    }
}

template <bool Nv>
__global__ void quant(const __nv_bfloat16* x, uint8_t* q, uint8_t* sc, float* amax, int k) {
    quant_tile<Nv>(x, q, sc, amax, k, blockIdx.y, gridDim.y);
}

__device__ __forceinline__ void bf16x8(const uint4& raw, float (&out)[8]) {
    const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        out[2 * j]     = f.x;
        out[2 * j + 1] = f.y;
    }
}

// One SM can start on each expert immediately. Adjacent token warps share
// the weight loads but preserve the same 72 FMAs/lane and shuffle tree.
__global__ void router_scores(const __nv_bfloat16* x, const __nv_bfloat16* w, float* scores,
                              int tokens) {
    const size_t t = size_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (t >= tokens) return;
    int e = blockIdx.y, lane = threadIdx.x;
    const auto* xv = reinterpret_cast<const uint4*>(x + t * 2304);
    const auto* wv = reinterpret_cast<const uint4*>(w + e * 2304);
    float v        = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        float xs[8], ws[8];
        bf16x8(xv[lane + 32 * i], xs);
        bf16x8(wv[lane + 32 * i], ws);
#pragma unroll
        for (int j = 0; j < 8; ++j) v = fmaf(xs[j], ws[j], v);
    }
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(~0u, v, d);
    if (!lane) scores[t * 128 + e] = 1.f / (1.f + expf(-v));
}

template <bool Nv>
__global__ void select_quant(const float* scores, const float* bias, int* ids, float* weights,
                             const __nv_bfloat16* x, uint8_t* q, uint8_t* sc, float* amax,
                             uint32_t* route_counts) {
    if (blockIdx.y) {
        quant_tile<Nv>(x, q, sc, amax, 2304, blockIdx.y - 1, gridDim.y - 1);
        return;
    }
    size_t t = blockIdx.x;
    int lane = threadIdx.x % 32;
    __shared__ float score[128], rank[128];
    score[threadIdx.x] = scores[t * 128 + threadIdx.x];
    rank[threadIdx.x]  = score[threadIdx.x] + bias[threadIdx.x];
    __syncthreads();
    if (threadIdx.x >= 32) return;
    unsigned r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // An unsigned max reduction ranks all finite FP32 values. Canonicalize signed zero.
        float v       = rank[lane + 32 * j];
        unsigned bits = v == 0.f ? 0u : __float_as_uint(v);
        r[j]          = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    }
    float sum = 0;
    int mine  = 0;
    for (int round = 0; round < 8; ++round) {
        unsigned best = r[0];
        int id     = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (r[j] > best) {
                best = r[j];
                id   = lane + 32 * j;
            }
        }
        unsigned winner = __reduce_max_sync(~0u, best);
        id              = __reduce_min_sync(~0u, best == winner ? id : 128);
        sum += score[id];
        if (lane == round) { mine = id; }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (id == lane + 32 * j) r[j] = 0;
    }
    if (lane < 8) {
        ids[t * 8 + lane]     = mine;
        weights[t * 8 + lane] = score[mine] / (sum + 1e-20f) * 8.f;
        if (route_counts) atomicAdd(route_counts + mine, 1u);
    }
}
} // namespace

void launch_block_quant(const __nv_bfloat16* x, uint8_t* q, uint8_t* s, float* a, int t, int k,
                        cudaStream_t stream) {
    dim3 grid(t, min(18, 1 + (k - 1) / kQuantThreads));
    if (a)
        quant<true><<<grid, kQuantThreads, 0, stream>>>(x, q, s, a, k);
    else
        quant<false><<<grid, kQuantThreads, 0, stream>>>(x, q, s, nullptr, k);
    CUDA_CHECK(cudaGetLastError());
}

void launch_sigmoid_router(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* b, int* ids,
                           float* weights, uint8_t* q, uint8_t* s, float* a, float* scores, int t,
                           uint32_t* route_counts, cudaStream_t stream) {
    int warps = min(t, 8);
    router_scores<<<dim3(1 + (t - 1) / warps, 128), dim3(32, warps), 0, stream>>>(x, w, scores, t);
    CUDA_CHECK(cudaGetLastError());
    dim3 grid(t, 1 + 2304 / kQuantThreads);
    if (a)
        select_quant<true><<<grid, kQuantThreads, 0, stream>>>(scores, b, ids, weights, x, q, s, a,
                                                               route_counts);
    else
        select_quant<false><<<grid, kQuantThreads, 0, stream>>>(scores, b, ids, weights, x, q, s,
                                                                nullptr, route_counts);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
