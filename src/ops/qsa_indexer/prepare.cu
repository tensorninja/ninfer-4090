#include "ops/qsa_indexer/launch.h"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/common/mrope.cuh"

#include "ops/common/packed_segments.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
using bf = __nv_bfloat16;

struct Input {
    const bf* projection;
    const int *positions, *starts, *slots;
    bf* tails;
    int tokens, lanes;

    __device__ const bf* tail(int b) const {
        return tails + static_cast<int64_t>(slots[2 * b]) * kQsaTailWords;
    }

    // Relative positions before the call are always within the old incomplete group.
    __device__ bf raw(int b, int t, int d) const {
        return t < 0 ? tail(b)[((starts[b] & 3) + t) * 128 + d]
                     : projection[(b * tokens + t) * 640 + 512 + d];
    }

    __device__ void rotation(int b, int t, int pair, bf& c, bf& s) const {
        if (t < 0) {
            c = tail(b)[384 + pair];
            s = tail(b)[416 + pair];
        } else {
            text_mrope_bf16(positions, tokens * lanes, b * tokens + t, pair, c, s);
        }
    }
};

template <class View>
__device__ void prepare_head(View in, int b, int t, int h, int i, bool key, bf* out,
                             const float* qw, const float* kw) {
    float x[4], sum = 0;
    for (int j = 0; j < 4; ++j) {
        const int d = i + 32 * j;
        if (key) {
            float v = 0;
            for (int r = 0; r < 4; ++r) v += __bfloat162float(in.raw(b, t - 3 + r, d));
            x[j] = __bfloat162float(__float2bfloat16(v * .25f));
        } else
            x[j] = __bfloat162float(in.projection[(b * in.tokens + t) * 640 + h * 128 + d]);
        sum += x[j] * x[j];
    }
    for (int delta = 16; delta; delta /= 2) sum += __shfl_xor_sync(~0u, sum, delta);
    const float inv = rsqrtf(sum * (1.f / 128) + 1e-6f);
    bf n[4];
    for (int j = 0; j < 4; ++j)
        n[j] = __float2bfloat16((x[j] * inv) * (1.f + (key ? kw : qw)[i + 32 * j]));
    bf c, s;
    in.rotation(b, key ? t - 3 : t, i, c, s);
    out[i]      = __hsub(__hmul_rn(n[0], c), __hmul_rn(n[1], s));
    out[i + 32] = __hadd(__hmul_rn(n[1], c), __hmul_rn(n[0], s));
    out[i + 64] = n[2];
    out[i + 96] = n[3];
}

struct BranchInput {
    const bf *projection, *tail;
    const int* positions;
    int tokens, first, prefix;

    __device__ bf raw(int, int t, int d) const {
        return t < first ? tail[((prefix & 3) + t - first) * 128 + d]
                         : projection[t * 640 + 512 + d];
    }

    __device__ void rotation(int, int t, int pair, bf& c, bf& s) const {
        if (t < first) {
            c = tail[384 + pair];
            s = tail[416 + pair];
        } else
            text_mrope_bf16(positions, tokens, t, pair, c, s);
    }
};

__global__ void prepare_branch(BranchInput in, const int* segments, int count, const float* qw,
                               const float* kw, bf* keys, bf* q) {
    int t = blockIdx.x, h = threadIdx.x / 32, i = threadIdx.x % 32;
    in.first = segments[2 * packed_segment(segments, count, t)];
    bool key = h == 4;
    if (key && ((in.prefix + t - in.first) & 3) != 3) return;
    prepare_head(in, 0, t, h, i, key, key ? keys + t * 128 : q + (t * 4 + h) * 128, qw, kw);
}

// One warp per head; lane i owns the rotary pair (i,32+i) and the two unrotated words.
__global__ void prepare(Input in, const int* tables, const int* rows, int pages, const float* qw,
                        const float* kw, bf* keys, bf* q) {
    const int t = blockIdx.x, b = blockIdx.y, h = threadIdx.x / 32, i = threadIdx.x % 32;
    const int p    = in.starts[b] + t;
    const bool key = h == 4;
    if (key && (p & 3) != 3) return;
    bf* out = key ? keys + paged_kv_element_offset<32, 1>(
                               tables + static_cast<int64_t>(rows[b]) * pages, 0, p - 3, 0)
                  : q + ((b * in.tokens + t) * 4 + h) * 128;
    prepare_head(in, b, t, h, i, key, out, qw, kw);
}

// Submitted after all group reads, so a lane can safely target its own input slot. With
// `ends`, row b carries the tail before position ends[b] (ends[b] == starts[b]: untouched).
__global__ void carry(Input in, const int* ends) {
    const int b = blockIdx.x, i = threadIdx.x;
    const int count = ends ? ends[b] - in.starts[b] : in.tokens;
    if (count <= 0) return;
    const int n = (in.starts[b] + count) & 3, first = count - n;
    auto* out = in.tails + static_cast<int64_t>(in.slots[2 * b + 1]) * kQsaTailWords;
    // Old words always retain their own offset (no in-place permutation).
    if (i < 384) out[i] = i / 128 < n ? in.raw(b, first + i / 128, i % 128) : __float2bfloat16(0);
    if (i < 32) {
        bf c = __float2bfloat16(0), s = c;
        if (n) in.rotation(b, first, i, c, s);
        out[384 + i] = c;
        out[416 + i] = s;
    }
}
} // namespace

void launch_prepare_segmented(const Tensor& x, const Tensor& pos, const Tensor& qw,
                              const Tensor& kw, const Tensor& seg, int prefix, const Tensor& tail,
                              Tensor& keys, Tensor& q, cudaStream_t stream) {
    BranchInput in{
        (const bf*)x.data, (const bf*)tail.data, (const int*)pos.data, q.ne[1], 0, prefix};
    prepare_branch<<<in.tokens, 160, 0, stream>>>(in, (const int*)seg.data, seg.ne[1],
                                                  (const float*)qw.data, (const float*)kw.data,
                                                  (bf*)keys.data, (bf*)q.data);
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

void launch_index_prepare(const Tensor& projection, const Tensor& positions, const Tensor& qw,
                          const Tensor& kw, const QsaIndexBatch& batch, const Tensor& slots,
                          Tensor& tails, Tensor& q, cudaStream_t stream) {
    Input in{static_cast<const bf*>(projection.data),
             static_cast<const int*>(positions.data),
             static_cast<const int*>(batch.starts.data),
             static_cast<const int*>(slots.data),
             static_cast<bf*>(tails.data),
             q.ne[1],
             q.ne[2]};
    prepare<<<dim3(in.tokens, in.lanes), 160, 0, stream>>>(
        in, static_cast<const int*>(batch.tables.data), static_cast<const int*>(batch.rows.data),
        batch.tables.ne[0], static_cast<const float*>(qw.data), static_cast<const float*>(kw.data),
        static_cast<bf*>(batch.keys.data), static_cast<bf*>(q.data));
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
    carry<<<in.lanes, 384, 0, stream>>>(in, nullptr);
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

void launch_index_carry(const Tensor& projection, const Tensor& positions, const Tensor& starts,
                        const Tensor& slots, const Tensor& ends, Tensor& tails,
                        cudaStream_t stream) {
    Input in{static_cast<const bf*>(projection.data),
             static_cast<const int*>(positions.data),
             static_cast<const int*>(starts.data),
             static_cast<const int*>(slots.data),
             static_cast<bf*>(tails.data),
             projection.ne[1],
             projection.ne[2]};
    carry<<<in.lanes, 384, 0, stream>>>(in, static_cast<const int*>(ends.data));
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
} // namespace ninfer::ops::detail
