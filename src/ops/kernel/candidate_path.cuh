#pragma once

// Implements: include/ninfer/ops/candidate_path.h
// top_k_logits: each thread keeps a register-resident sorted top-16; a CTA then extracts its 16
// best in 16 block-argmax rounds. Stage 1 runs per (chunk, column), stage 2 merges the chunks.
// candidate_path_select: one warp per projection row, then one CTA per batch row walks the path.

#include <cuda_bf16.h>

#include <cfloat>
#include <climits>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kTopKChunks  = 32;
inline constexpr int kTopKThreads = 256;

struct TopKEntry {
    float value;
    int index;
};

__device__ __forceinline__ bool topk_better(float value, int index, float other_value,
                                            int other_index) {
    return value > other_value || (value == other_value && index < other_index);
}

template <int K>
struct TopKList {
    float value[K];
    int index[K];

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            value[i] = -FLT_MAX;
            index[i] = INT_MAX;
        }
    }

    __device__ __forceinline__ void insert(float v, int idx) {
        if (!topk_better(v, idx, value[K - 1], index[K - 1])) { return; }
        value[K - 1] = v;
        index[K - 1] = idx;
#pragma unroll
        for (int i = K - 1; i > 0; --i) {
            if (topk_better(value[i], index[i], value[i - 1], index[i - 1])) {
                const float tv = value[i];
                const int ti   = index[i];
                value[i]       = value[i - 1];
                index[i]       = index[i - 1];
                value[i - 1]   = tv;
                index[i - 1]   = ti;
            }
        }
    }

    __device__ __forceinline__ void pop() {
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            value[i] = value[i + 1];
            index[i] = index[i + 1];
        }
        value[K - 1] = -FLT_MAX;
        index[K - 1] = INT_MAX;
    }
};

// Extracts the block's K best entries in order; thread 0's `out` receives them.
template <int K, int Threads>
__device__ __forceinline__ void topk_block_extract(TopKList<K>& list, float* out_value,
                                                   int* out_index) {
    constexpr int Warps = Threads / 32;
    __shared__ float warp_value[Warps];
    __shared__ int warp_candidate[Warps];
    __shared__ int warp_thread[Warps];
    __shared__ int winner_thread;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int round = 0; round < K; ++round) {
        float v  = list.value[0];
        int idx  = list.index[0];
        int from = tid;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
            const int oi   = __shfl_xor_sync(0xffffffffu, idx, offset);
            const int of   = __shfl_xor_sync(0xffffffffu, from, offset);
            if (topk_better(ov, oi, v, idx)) {
                v    = ov;
                idx  = oi;
                from = of;
            }
        }
        if (lane == 0) {
            warp_value[warp]     = v;
            warp_candidate[warp] = idx;
            warp_thread[warp]    = from;
        }
        __syncthreads();
        if (tid == 0) {
            float best_value = warp_value[0];
            int best_index   = warp_candidate[0];
            int best_thread  = warp_thread[0];
            for (int w = 1; w < Warps; ++w) {
                if (topk_better(warp_value[w], warp_candidate[w], best_value, best_index)) {
                    best_value  = warp_value[w];
                    best_index  = warp_candidate[w];
                    best_thread = warp_thread[w];
                }
            }
            winner_thread = best_thread;
        }
        __syncthreads();
        if (tid == winner_thread) {
            out_value[round] = list.value[0];
            out_index[round] = list.index[0];
            list.pop();
        }
        __syncthreads();
    }
}

__global__ void top_k_stage_kernel(const __nv_bfloat16* __restrict__ logits,
                                   std::int64_t column_stride, int domain,
                                   float* __restrict__ partial_value,
                                   int* __restrict__ partial_index) {
    constexpr int K   = 16;
    const int chunk   = static_cast<int>(blockIdx.x);
    const int column  = static_cast<int>(blockIdx.y);
    const int span    = (domain + kTopKChunks - 1) / kTopKChunks;
    const int begin   = chunk * span;
    const int end     = min(domain, begin + span);
    const auto* input = logits + column_stride * column;
    TopKList<K> list;
    list.clear();
    for (int row = begin + static_cast<int>(threadIdx.x); row < end; row += kTopKThreads) {
        list.insert(__bfloat162float(input[row]), row);
    }
    __shared__ float values[K];
    __shared__ int indices[K];
    topk_block_extract<K, kTopKThreads>(list, values, indices);
    if (threadIdx.x < K) {
        const std::int64_t base = (static_cast<std::int64_t>(column) * kTopKChunks + chunk) * K;
        partial_value[base + threadIdx.x] = values[threadIdx.x];
        partial_index[base + threadIdx.x] = indices[threadIdx.x];
    }
}

__global__ void top_k_merge_kernel(const float* __restrict__ partial_value,
                                   const int* __restrict__ partial_index,
                                   float* __restrict__ values, int* __restrict__ indices) {
    constexpr int K         = 16;
    const int column        = static_cast<int>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(column) * kTopKChunks * K;
    TopKList<K> list;
    list.clear();
    for (int i = static_cast<int>(threadIdx.x); i < kTopKChunks * K; i += kTopKThreads) {
        list.insert(partial_value[base + i], partial_index[base + i]);
    }
    __shared__ float out_value[K];
    __shared__ int out_index[K];
    topk_block_extract<K, kTopKThreads>(list, out_value, out_index);
    if (threadIdx.x < K) {
        values[static_cast<std::int64_t>(column) * K + threadIdx.x]  = out_value[threadIdx.x];
        indices[static_cast<std::int64_t>(column) * K + threadIdx.x] = out_index[threadIdx.x];
    }
}

// projected[r, j] = sum_c weight[r, c] * hidden[c, j]; one warp per row, 8 rows per CTA.
__global__ void candidate_projection_kernel(const __nv_bfloat16* __restrict__ hidden,
                                            const __nv_bfloat16* __restrict__ weight, int width,
                                            int rank, float* __restrict__ projected) {
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int row    = static_cast<int>(blockIdx.x) * 8 + warp;
    const int column = static_cast<int>(blockIdx.y);
    if (row >= rank) { return; }
    const auto* w = weight + static_cast<std::int64_t>(row) * width;
    const auto* h = hidden + static_cast<std::int64_t>(column) * width;
    float sum     = 0.0f;
    for (int c = lane * 8; c < width; c += 32 * 8) {
        const uint4 wb = *reinterpret_cast<const uint4*>(w + c);
        const uint4 hb = *reinterpret_cast<const uint4*>(h + c);
        const auto* wv = reinterpret_cast<const __nv_bfloat16*>(&wb);
        const auto* hv = reinterpret_cast<const __nv_bfloat16*>(&hb);
#pragma unroll
        for (int i = 0; i < 8; ++i) { sum += __bfloat162float(wv[i]) * __bfloat162float(hv[i]); }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) { projected[static_cast<std::int64_t>(column) * rank + row] = sum; }
}

// One 256-thread CTA per batch row; rank is 256 so thread r owns codebook column r.
__global__ void candidate_path_kernel(const float* __restrict__ projected,
                                      const float* __restrict__ values,
                                      const int* __restrict__ indices,
                                      const std::int32_t* __restrict__ anchors,
                                      const __nv_bfloat16* __restrict__ predecessor,
                                      const __nv_bfloat16* __restrict__ successor, int positions,
                                      std::int32_t* __restrict__ path) {
    constexpr int K    = 16;
    constexpr int Rank = 256;
    const int batch    = static_cast<int>(blockIdx.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    __shared__ float pair[Rank];
    __shared__ float score[K];
    __shared__ int previous;
    if (tid == 0) { previous = anchors[batch]; }
    __syncthreads();
    for (int p = 0; p < positions; ++p) {
        const int column = p + positions * batch;
        pair[tid] =
            __bfloat162float(predecessor[static_cast<std::int64_t>(previous) * Rank + tid]) *
            projected[static_cast<std::int64_t>(column) * Rank + tid];
        __syncthreads();
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int k         = warp * 2 + item;
            const int candidate = indices[static_cast<std::int64_t>(column) * K + k];
            const auto* row     = successor + static_cast<std::int64_t>(candidate) * Rank;
            float sum           = 0.0f;
#pragma unroll
            for (int j = 0; j < Rank / 32; ++j) {
                const int r = lane + 32 * j;
                sum += __bfloat162float(row[r]) * pair[r];
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0) { score[k] = values[static_cast<std::int64_t>(column) * K + k] + sum; }
        }
        __syncthreads();
        if (tid == 0) {
            int best         = 0;
            float best_score = score[0];
            for (int k = 1; k < K; ++k) {
                if (score[k] > best_score) {
                    best_score = score[k];
                    best       = k;
                }
            }
            const int chosen = indices[static_cast<std::int64_t>(column) * K + best];
            path[column]     = chosen;
            previous         = chosen;
        }
        __syncthreads();
    }
}

} // namespace ninfer::ops
