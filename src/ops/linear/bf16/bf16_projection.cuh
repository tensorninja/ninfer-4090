#pragma once

#include "ops/linear/bf16/bf16_projection.h"

#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::detail::bf16_projection {
using Bf = __nv_bfloat16;

// Both schedules form one k=128 partial from eight consecutive m16n8k16 atoms,
// then add the FP32 partials in increasing K order. Only output tiling changes.
constexpr int BK = 128;

template <int K>
constexpr int kPanelsPerWarp = K == 9216   ? 12
                               : K == 3072 ? 6
                                           : 3;

__device__ __forceinline__ int offset(int r, int k) { return r * BK + (k ^ ((r & 7) << 3)); }

template <int Rows, int Threads, bool Weight, bool Tail = false>
__device__ __forceinline__ void stage(Bf* dst, const Bf* src, int k, int valid, int tid,
                                      int remaining = BK) {
#pragma unroll
    for (int i = tid; i < Rows * (BK / 8); i += Threads) {
        int r = i / (BK / 8), col = (i % (BK / 8)) * 8;
        // Inactive rows are never stored and do not contribute to any live row.
        const Bf* p = src + static_cast<long long>(r < valid ? r : 0) * k + col;
        if constexpr (Tail)
            cp_async_zfill<16, Cache::cg>(dst + offset(r, col), col < remaining ? p : src,
                                          col < remaining ? 16 : 0);
        else if constexpr (Weight)
            cp_async<16, Cache::cg, L2Prefetch::B256>(dst + offset(r, col), p);
        else
            cp_async<16, Cache::ca>(dst + offset(r, col), p);
    }
}

__device__ __forceinline__ void load_a(unsigned (&a)[4], const Bf* panel, int kk, int lane) {
    ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(panel + offset(lane % 16, kk + 8 * (lane / 16))));
}

__device__ __forceinline__ void load_b(unsigned (&b)[2], const Bf* panel, int kk, int lane) {
    ldmatrix_x2(b[0], b[1], smem_addr(panel + offset(lane % 8, kk + 8 * ((lane / 8) % 2))));
}

__device__ __forceinline__ void atom(float (&c)[4], const unsigned (&a)[4],
                                     const unsigned (&b)[2]) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1]);
}

template <int BM>
__device__ __forceinline__ Bf16ProjectionJob select_job(const Bf16ProjectionGroup& group,
                                                        int& row) {
    int tile = blockIdx.x;
    int j    = 0;
    while (tile >= (group.jobs[j].rows + BM - 1) / BM) {
        tile -= (group.jobs[j].rows + BM - 1) / BM;
        ++j;
    }
    row = tile * BM;
    return group.jobs[j];
}

template <bool F32, bool HasBias = false>
__device__ __forceinline__ void store(Bf16ProjectionJob job, int row, int col, int tokens,
                                      float v) {
    if (row >= job.rows || col >= tokens) return;
    long long i = static_cast<long long>(col) * job.rows + row;
    if constexpr (HasBias) {
        if (job.bias) v += float(static_cast<const Bf*>(job.bias)[row]);
    }
    if constexpr (F32)
        static_cast<float*>(job.out)[i] = v;
    else
        static_cast<Bf*>(job.out)[i] = __float2bfloat16_rn(v);
}

// A CTA consumes whole physical weight rows in parallel. Its warps own
// disjoint 128-element K panels; no global split-K scratch, counters or second launch.
template <int K, int BN, bool F32>
__global__ void narrow(const __grid_constant__ Bf16ProjectionGroup group, int tokens, int first) {
    constexpr int Parts = K / BK, Iters = kPanelsPerWarp<K>, Warps = Parts / Iters, NT = BN / 8;
    static_assert(Parts % Iters == 0);
    int row;
    auto job = select_job<16>(group, row);
    int col = first + blockIdx.y * BN, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    extern __shared__ __align__(16) unsigned char scratch[];
    Bf* w                    = reinterpret_cast<Bf*>(scratch) + warp * (16 + BN) * BK;
    Bf* x                    = w + 16 * BK;
    float part[Iters][NT][4] = {};
#pragma unroll
    for (int i = 0; i < Iters; ++i) {
        // Panel IDs are striped over warps; the final fold restores increasing K.
        int kb = (warp + i * Warps) * BK;
        stage<16, 32, true>(w, static_cast<const Bf*>(job.w) + row * K + kb, K, job.rows - row,
                            lane);
        stage<BN, 32, false>(x,
                             static_cast<const Bf*>(job.x) + static_cast<long long>(col) * K + kb,
                             K, tokens - col, lane);
        cp_commit();
        cp_wait<0>();
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[4];
            load_a(a, w, kk, lane);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                unsigned b[2];
                load_b(b, x + n * 8 * BK, kk, lane);
                atom(part[i][n], a, b);
            }
        }
        __syncwarp();
    }
    // All warp-private panel reads have finished before scratch is reused.
    __syncthreads();
    float* sums = reinterpret_cast<float*>(scratch);
#pragma unroll
    for (int i = 0; i < Iters; ++i) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sums[((((i * Warps + warp) * NT + n) * 4 + j) * 32) + lane] = part[i][n][j];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * BN; i += blockDim.x) {
        float sum = 0;
#pragma unroll
        for (int p = 0; p < Parts; ++p) sum += sums[p * 16 * BN + i];
        int j = (i / 32) % 4, l = i % 32;
        store<F32>(job, row + l / 4 + (j / 2) * 8, col + (i / 128) * 8 + 2 * (l % 4) + j % 2,
                   tokens, sum);
    }
}

// Grouped prefill: share each staged panel across four row/column warp tiles.
template <int K, bool F32>
__global__ __launch_bounds__(256) void wide(const __grid_constant__ Bf16ProjectionGroup group,
                                            int tokens, int first) {
    constexpr int BM = 64, BN = 64, WM = 32, WN = 16, MT = WM / 16, NT = WN / 8;
    __shared__ __align__(16) Bf sm[(BM + BN) * BK];
    int row;
    auto job = select_job<BM>(group, row);
    int col = first + blockIdx.y * BN, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wm = (warp / 4) * WM, wn = (warp % 4) * WN;
    float sum[MT][NT][4] = {};
    for (int kb = 0; kb < K; kb += BK) {
        stage<BM, 256, true, K % BK != 0>(sm, static_cast<const Bf*>(job.w) + row * K + kb, K,
                                          job.rows - row, threadIdx.x, K - kb);
        stage<BN, 256, false, K % BK != 0>(
            sm + BM * BK, static_cast<const Bf*>(job.x) + static_cast<long long>(col) * K + kb, K,
            tokens - col, threadIdx.x, K - kb);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        float part[MT][NT][4] = {};
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[MT][4], b[NT][2];
#pragma unroll
            for (int m = 0; m < MT; ++m) load_a(a[m], sm + (wm + m * 16) * BK, kk, lane);
#pragma unroll
            for (int n = 0; n < NT; ++n) load_b(b[n], sm + (BM + wn + n * 8) * BK, kk, lane);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int n = 0; n < NT; ++n) atom(part[m][n], a[m], b[n]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[m][n][j] += part[m][n][j];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                store<F32, K == 1024 || K == 4096>(job, row + wm + 16 * m + lane / 4 + 8 * (j / 2),
                                                   col + wn + 8 * n + 2 * (lane % 4) + j % 2,
                                                   tokens, sum[m][n][j]);
        }
    }
}

} // namespace ninfer::ops::detail::bf16_projection
