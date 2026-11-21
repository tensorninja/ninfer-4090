#pragma once
#include <cuda_bf16.h>
#include <math_constants.h>

namespace ninfer::ops::detail::block_context {
using Bf = __nv_bfloat16;

struct Cache {
    const Bf *k, *v;
    const int* pages;
    int stride;
};

__device__ inline long long index(Cache c, int lane, int pos, int h) {
    if (!c.pages) return 128LL * ((pos % 1032) + static_cast<long long>(c.stride) * (h + 8 * lane));
    int page = c.pages[lane * c.stride + pos / 64];
    return 128LL * ((pos % 64) + 64LL * (h + 8LL * page));
}

constexpr int Tile = 64;

__global__ void partial(const Bf* q, const Bf* k, const Bf* v, const int* lengths, const int* sel,
                        Cache c, int width, float* tmp, Bf* out) {
    int row = blockIdx.x, b = row / (width * 24), head = row % 24, h = head / 3;
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int L = lengths[b], start = c.pages ? 0 : max(0, L - 1024), first = blockIdx.y * Tile;
    int count   = min(Tile, L - start + width - first);
    float* part = tmp ? tmp + 130LL * (row * gridDim.y + blockIdx.y) : nullptr;
    if (count <= 0) {
        if (!t) part[129] = 0;
        return;
    }
    __shared__ float score[Tile], m, z;
    __shared__ const Bf* values[Tile];
    float acc = 0, den = 0, top = -CUDART_INF_F;
    for (; first < L - start + width; first += Tile * gridDim.y) {
        count = min(Tile, L - start + width - first);
        for (int j = warp; j < count; j += 8) {
            int pos = start + first + j;
            const Bf *kp, *vp;
            if (pos < L) {
                auto i = index(c, sel[b], pos, h);
                kp     = c.k + i;
                vp     = c.v + i;
            } else {
                auto i = 128LL * (h + 8 * (pos - L + width * b));
                kp     = k + i;
                vp     = v + i;
            }
            float dot = 0;
            for (int d = lane; d < 128; d += 32) dot += float(q[128LL * row + d]) * float(kp[d]);
            for (int i = 16; i; i /= 2) dot += __shfl_down_sync(0xffffffff, dot, i);
            if (!lane) {
                score[j]  = dot * 0.08838834764831844f;
                values[j] = vp;
            }
        }
        __syncthreads();
        if (!t) {
            float a = -CUDART_INF_F;
            for (int j = 0; j < count; j++) a = fmaxf(a, score[j]);
            m = a;
        }
        __syncthreads();
        if (t < count) score[t] = expf(score[t] - m);
        __syncthreads();
        if (!t) {
            float a = 0;
            for (int j = 0; j < count; j++) a += score[j];
            z = a;
        }
        __syncthreads();
        if (t < 128) {
            float a = 0;
            for (int j = 0; j < count; j++) a += score[j] * float(values[j][t]);
            float next = fmaxf(top, m), f = expf(top - next), g = expf(m - next);
            acc = f * acc + g * a;
            den = f * den + g * z;
            top = next;
        }
        __syncthreads();
    }
    if (t < 128) {
        if (part) {
            part[t] = acc;
            if (!t) {
                part[128] = top;
                part[129] = den;
            }
        } else
            out[128LL * row + t] = acc / den;
    }
}

__global__ void reduce(const float* tmp, int splits, Bf* out) {
    int d   = threadIdx.x;
    auto p  = tmp + 130LL * splits * blockIdx.x;
    float m = -CUDART_INF_F, z = 0, a = 0;
    for (int j = 0; j < splits; j++, p += 130) {
        if (!p[129]) continue;
        float next = fmaxf(m, p[128]);
        float f = expf(m - next), g = expf(p[128] - next);
        a = a * f + p[d] * g;
        z = z * f + p[129] * g;
        m = next;
    }
    out[128LL * blockIdx.x + d] = a / z;
}
} // namespace ninfer::ops::detail::block_context
