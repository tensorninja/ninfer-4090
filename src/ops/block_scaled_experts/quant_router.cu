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

template <bool Nv>
__global__ void quant(const __nv_bfloat16* x, uint8_t* q, uint8_t* sc, float* amax, int k) {
    size_t row = blockIdx.x;
    x += row * k;
    q += row * (Nv ? k / 2 : k);
    sc += row * (Nv ? k / 16 : k / 32);
    __shared__ float sm[8];
    float enc = 0, dec = 0, outer = 0;
    bool valid = true;
    if constexpr (Nv) {
        float m = 0;
        for (int64_t i = threadIdx.x; i < k; i += 256) {
            float v = float(x[i]);
            m       = fmaxf(m, isfinite(v) ? fabsf(v) : CUDART_INF_F);
        }
        m = group_max<32>(m, ~0u);
        if (!(threadIdx.x % 32)) sm[threadIdx.x / 32] = m;
        __syncthreads();
        m     = group_max<32>(threadIdx.x % 32 < 8 ? sm[threadIdx.x % 32] : 0.f, ~0u);
        valid = isfinite(m);
        if (!threadIdx.x) amax[row] = valid ? m : __uint_as_float(0x7fc00000);
        enc   = fminf(__fdiv_rn(1536.f, m), FLT_MAX);
        dec   = __fdiv_rn(1.f, enc);
        outer = __fmul_rn(m, 1.f / 1536);
    }
    for (int64_t i = threadIdx.x; i < k; i += 256) {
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

__global__ void router(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, int* ids,
                       float* weights) {
    size_t t = blockIdx.x;
    int lane = threadIdx.x % 32;
    __shared__ float score[128], rank[128];
    for (int e = threadIdx.x / 32; e < 128; e += 8) {
        float v = 0;
        for (int k = lane; k < 2304; k += 32)
            v = fmaf(float(x[t * 2304 + k]), float(w[e * 2304 + k]), v);
        for (int d = 16; d; d /= 2) v += __shfl_down_sync(~0u, v, d);
        if (!lane) {
            score[e] = 1.f / (1.f + expf(-v));
            rank[e]  = score[e] + bias[e];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int r = 0; r < 8; r++) {
            int best = 0;
            for (int j = 1; j < 128; j++)
                if (rank[j] > rank[best]) best = j;
            ids[t * 8 + r] = best;
            sum += score[best];
            rank[best] = -CUDART_INF_F;
        }
        for (int r = 0; r < 8; r++)
            weights[t * 8 + r] = score[ids[t * 8 + r]] / (sum + 1e-20f) * 8.f;
    }
}
} // namespace

void launch_block_quant(const __nv_bfloat16* x, uint8_t* q, uint8_t* s, float* a, int t, int k,
                        cudaStream_t stream) {
    if (a)
        quant<true><<<t, 256, 0, stream>>>(x, q, s, a, k);
    else
        quant<false><<<t, 256, 0, stream>>>(x, q, s, nullptr, k);
    CUDA_CHECK(cudaGetLastError());
}

void launch_sigmoid_router(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* b, int* ids,
                           float* weights, int t, cudaStream_t stream) {
    router<<<t, 256, 0, stream>>>(x, w, b, ids, weights);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
