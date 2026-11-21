#pragma once
#include <cuda_bf16.h>

namespace ninfer::ops::detail::readout {
using Bf = __nv_bfloat16;

__device__ inline float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ inline float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

struct Sources {
    const Bf* p[4];
};

__global__ void mix(Sources src, const Bf* logit, const Bf* gain, float eps, Bf* out) {
    int t = threadIdx.x;
    __shared__ float alpha[4], partial[8];
    if (t < 4) {
        float m = fmaxf(fmaxf(logit[0], logit[1]), fmaxf(logit[2], logit[3]));
        float z = 0;
        for (int i = 0; i < 4; i++) z += expf(float(logit[i]) - m);
        alpha[t] = bf(expf(float(logit[t]) - m) / z);
    }
    __syncthreads();
    float x[9], sq = 0;
    long long start = 2304LL * blockIdx.x;
    for (int i = 0; i < 9; i++) {
        float a = 0;
        for (int j = 0; j < 4; j++) a += alpha[j] * float(src.p[j][start + t + 256 * i]);
        x[i] = a;
        sq += a * a;
    }
    sq = warp_sum(sq);
    if (!(t % 32)) partial[t / 32] = sq;
    __syncthreads();
    if (t < 32) {
        sq = warp_sum(t < 8 ? partial[t] : 0);
        if (!t) partial[0] = rsqrtf(sq / 2304 + eps);
    }
    __syncthreads();
    for (int i = 0; i < 9; i++)
        out[start + t + 256 * i] = x[i] * partial[0] * float(gain[t + 256 * i]);
}

__global__ void context(const Bf* hidden, const Bf* feature, const Bf* proj, const Bf* bias,
                        float* out, int steps, int batch) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int b = blockIdx.y % batch, s = blockIdx.y / batch;
    auto w = proj + row * 5120 + 512;
    hidden += 2304LL * (s + steps * b);
    feature += 2304 * b;
    float sum = 0;
    for (int k = lane; k < 2304; k += 32) {
        sum += float(hidden[k]) * float(w[k]);
        sum += float(feature[k]) * float(w[2304 + k]);
    }
    sum = warp_sum(sum);
    if (!lane) out[768LL * blockIdx.y + row] = sum + float(bias[row]);
}

__global__ void gate(const float* ctx, const Bf* proj, const Bf* state, const Bf* table,
                     const int* ids, Bf* next, Bf* latent) {
    int b = blockIdx.y, row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    state += 256 * b;
    table += 256LL * ids[b];
    float raw[3];
    for (int j = 0; j < 3; j++) {
        int r     = row + j * 256;
        auto w    = proj + 5120 * r;
        float sum = 0;
        for (int k = lane; k < 256; k += 32) {
            sum += float(state[k]) * float(w[k]);
            sum += float(table[k]) * float(w[256 + k]);
        }
        raw[j] = bf(warp_sum(sum) + ctx[b * 768 + r]);
    }
    if (!lane) {
        float g = bf(1.f / (1.f + expf(-raw[0]))), c = bf(tanhf(raw[1]));
        next[b * 256 + row]   = bf(g * float(state[row])) + bf(bf(1 - g) * c);
        latent[b * 256 + row] = tanhf(raw[2]);
    }
}

__global__ void fold(const Bf* head, const Bf* projection, const Bf* bias, Bf* w, Bf* b,
                     int vocab) {
    int x = threadIdx.x, y = threadIdx.y, col = blockIdx.y * 32 + x, row = blockIdx.x * 16 + y;
    __shared__ Bf a[16][32], p[32][32];
    double acc = 0, bc = 0;
    for (int k = 0; k < 2304; k += 32) {
        a[y][x]      = head[2304LL * min(row, vocab - 1) + k + x];
        p[y][x]      = projection[(k + y) * 256 + col];
        p[y + 16][x] = projection[(k + y + 16) * 256 + col];
        __syncthreads();
        for (int i = 0; i < 32; i++) {
            double v = float(a[y][i]);
            acc += v * double(float(p[i][x]));
            if (!col) bc += v * double(float(bias[k + i]));
        }
        __syncthreads();
    }
    if (row < vocab) {
        w[256LL * row + col] = __double2bfloat16(acc);
        if (!col) b[row] = __double2bfloat16(bc);
    }
}

// A warp streams a contiguous weight row once for up to four requests.
template <int B>
__global__ void correct(const Bf* base, const Bf* latent, const Bf* w, const Bf* bias, float cap,
                        Bf* out, int vocab, int batch) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= vocab) return;
    int first    = blockIdx.y * B;
    uint4 packed = reinterpret_cast<const uint4*>(w + 256LL * row)[lane];
    for (int i = 0; i < B && first + i < batch; i++) {
        uint4 x   = reinterpret_cast<const uint4*>(latent + 256 * (first + i))[lane];
        float acc = 0;
#pragma unroll
        for (int k = 0; k < 8; k++)
            acc += float(reinterpret_cast<Bf*>(&packed)[k]) * float(reinterpret_cast<Bf*>(&x)[k]);
        acc = warp_sum(acc);
        if (!lane) {
            int off   = vocab * (first + i) + row;
            float sum = bf(float(base[off]) + bf(acc + float(bias[row])));
            out[off]  = cap * tanhf(sum / cap);
        }
    }
}
} // namespace ninfer::ops::detail::readout
