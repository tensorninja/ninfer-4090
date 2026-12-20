#pragma once

#include "checks.h"
#include "core/device.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::affine {

using B = __nv_bfloat16;

struct Job {
    const uint4* q;
    const half2* params;
    B* y;
    int n;
};

struct Jobs {
    Job jobs[4];
    int k, t, rows;

    // The job holding row `first` of the concatenated outputs, its index in `index` and its own
    // row in `first`.
    __device__ __forceinline__ Job select(int& first, int& index) const {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (first < jobs[j].n) {
                index = j;
                return jobs[j];
            }
            first -= jobs[j].n;
        }
        index = 3;
        return jobs[3];
    }

    __device__ __forceinline__ Job select(int& first) const {
        int index = 0;
        return select(first, index);
    }
};

inline Jobs make_jobs(std::span<const AffineProjection> jobs, int k, int t, QType type) {
    require(jobs.size() >= 1 && jobs.size() <= 4,
            "affine linear: expected one to four projections");
    Jobs args{};
    args.k    = k;
    args.t    = t;
    int index = 0;
    for (const auto& job : jobs) {
        const Weight& w = job.weight;
        check_weight(w, k, type,
                     type == QType::W8G32_F16S ? QuantLayout::RowSplit : QuantLayout::AffineN8K128);
        require(w.n % 64 == 0, "affine linear: rows must be a multiple of 64");
        matrix(job.out, DType::BF16, w.n, t);
        args.jobs[index++] = {static_cast<const uint4*>(w.qdata),
                              static_cast<const half2*>(w.scales), static_cast<B*>(job.out.data),
                              w.n};
        args.rows += w.n;
    }
    return args;
}

// A k128 tile has 32 vectors per 8 rows. One vector holds the four k32
// words consumed by a given MMA lane, without any inter-lane exchange.
__device__ __forceinline__ const uint4* tile(Job w, int row8, int k, int h) {
    return w.q + (size_t(row8) * (k / 128) + h) * 32;
}

__device__ __forceinline__ void store_pair(Job w, int row, int t, float lo, float hi) {
    store_vec(w.y + size_t(t) * w.n + row, __floats2bfloat162_rn(lo, hi));
}
} // namespace ninfer::ops::affine
