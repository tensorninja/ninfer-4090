// Implements: include/ninfer/ops/token_logprobs.h
// Match: validated BF16 or FP32 logits with unit element stride, C <= 64 and a token domain within
// kTokenLogprobsMaxTokenDomain.
// Algorithm: one block per (4096-token tile, column) reduces an FP32 max and shifted exp-sum and,
// for rows that ask for alternatives or score in sampler mode, ranks the tile's leading keys; one
// block per column then merges the tiles. Ranking uses sample()'s exact (value, lower id) keys,
// and a sampler-mode column renormalizes its candidates with sample()'s own support routine.
#include "ops/token_logprobs/launch.h"

#include "core/device.h"
#include "ops/kernel/sampling_device.cuh"
#include "ops/token_logprobs/layout.h"

#include <cub/block/block_merge_sort.cuh>

#include <cuda_bf16.h>
#include <math_constants.h>

namespace ninfer::ops::detail {
namespace {

static_assert(kTokenLogprobsMaxTop == kSamplerCandidateCap,
              "sampler-mode scores rank every sample() candidate");

using Key                   = unsigned long long;
constexpr unsigned kFull    = 0xffffffffu;
constexpr int kWarpScratch  = 64; // candidate keys one warp compacts before its exact sort
constexpr int kBlockTopKeys = kLogprobWarps * kTokenLogprobsMaxTop;

struct RankScratch {
    Key candidates[kLogprobWarps][kWarpScratch];
    Key warp_top[kBlockTopKeys];
};

__device__ __forceinline__ Key key_max(Key a, Key b) { return a > b ? a : b; }
__device__ __forceinline__ Key key_min(Key a, Key b) { return a < b ? a : b; }

__device__ __forceinline__ Key warp_max_key(Key k) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        k = key_max(k, __shfl_xor_sync(kFull, k, offset));
    }
    return k;
}

// One compare-exchange of a descending bitonic sort over elements e = 32 * register + lane.
__device__ __forceinline__ Key bitonic_step(Key x, int e, int lane, int k, int j) {
    const Key other     = __shfl_xor_sync(kFull, x, j);
    const bool keep_max = ((lane & j) == 0) == ((e & k) == 0);
    return keep_max ? key_max(x, other) : key_min(x, other);
}

__device__ __forceinline__ Key warp_sort32_desc(Key x, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) { x = bitonic_step(x, lane, lane, k, j); }
    }
    return x;
}

// Sorts the 64 keys {a at e=lane, b at e=32+lane} descending; returns rank `lane`.
__device__ __forceinline__ Key warp_sort64_desc_head(Key a, Key b, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            a = bitonic_step(a, lane, lane, k, j);
            b = bitonic_step(b, 32 + lane, lane, k, j);
        }
    }
    a = key_max(a, b); // the j=32 exchange leaves the 32 largest keys in a, as a bitonic run
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) { a = bitonic_step(a, lane, lane, 64, j); }
    return a;
}

// Warp-cooperative exact top-n (1 <= n <= 20) of the warp's 32*R keys, where key 0 is empty.
// Lane r < n returns the rank-r key, or 0 when fewer keys exist.
//
// The n-th largest lane maximum T bounds the answer from below: n lanes hold a key >= T, so no
// key below T ranks among the top n. The keys >= T are compacted and sorted exactly; a candidate
// set larger than 64 (several large keys per leading lane, or fewer than n non-empty lanes) uses n
// exact warp-max rounds instead.
template <int R>
__device__ Key warp_top_n(const Key (&keys)[R], int n, Key* scratch) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    Key lane_max   = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) { lane_max = key_max(lane_max, keys[i]); }
    const Key threshold = __shfl_sync(kFull, warp_sort32_desc(lane_max, lane), n - 1);

    int count = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) { count += (keys[i] != 0ull && keys[i] >= threshold) ? 1 : 0; }
    int inclusive = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(kFull, inclusive, offset);
        if (lane >= offset) { inclusive += other; }
    }
    const int total = __shfl_sync(kFull, inclusive, 31);

    if (total <= kWarpScratch) {
        int pos = inclusive - count;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (keys[i] != 0ull && keys[i] >= threshold) { scratch[pos++] = keys[i]; }
        }
        __syncwarp();
        const Key a = lane < total ? scratch[lane] : 0ull;
        const Key b = lane + 32 < total ? scratch[lane + 32] : 0ull;
        __syncwarp();
        return total <= 32 ? warp_sort32_desc(a, lane) : warp_sort64_desc_head(a, b, lane);
    }

    Key previous = ~0ull;
    Key mine     = 0ull;
    for (int r = 0; r < n; ++r) {
        Key best = 0ull;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (keys[i] < previous) { best = key_max(best, keys[i]); }
        }
        best = warp_max_key(best);
        if (lane == r) { mine = best; }
        previous = best;
    }
    return mine;
}

// Block-wide exact top-n. Every thread calls; warp 0 lane r < n returns the rank-r key.
template <int R>
__device__ Key block_top_n(const Key (&keys)[R], int n, RankScratch& scratch) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const Key mine = warp_top_n<R>(keys, n, scratch.candidates[warp]);
    if (lane < n) { scratch.warp_top[warp * n + lane] = mine; }
    __syncthreads();
    if (warp != 0) { return 0ull; }
    constexpr int kMergeItems = kBlockTopKeys / 32;
    static_assert(kBlockTopKeys % 32 == 0);
    Key merged[kMergeItems];
#pragma unroll
    for (int i = 0; i < kMergeItems; ++i) {
        const int p = lane + 32 * i;
        merged[i]   = p < kLogprobWarps * n ? scratch.warp_top[p] : 0ull;
    }
    return warp_top_n<kMergeItems>(merged, n, scratch.candidates[0]);
}

__device__ __forceinline__ float block_max(float v, float* shared) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFull, v, offset));
    }
    if ((threadIdx.x & 31) == 0) { shared[threadIdx.x >> 5] = v; }
    __syncthreads();
    float r = shared[0];
#pragma unroll
    for (int w = 1; w < kLogprobWarps; ++w) { r = fmaxf(r, shared[w]); }
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_sum(float v, float* shared) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(kFull, v, offset); }
    if ((threadIdx.x & 31) == 0) { shared[threadIdx.x >> 5] = v; }
    __syncthreads();
    float r = shared[0];
#pragma unroll
    for (int w = 1; w < kLogprobWarps; ++w) { r += shared[w]; }
    __syncthreads();
    return r;
}

// The Top64 route ranks with a block merge sort: after it, thread t holds ranks [16t, 16t + 16).
using Top64Sort = cub::BlockMergeSort<Key, kLogprobBlock, kLogprobTop64MergeItems>;
static_assert(kLogprobItemsPerThread == kLogprobTop64MergeItems);

// Block-wide exact top-n for n <= 64. Every thread calls; thread r < n returns the rank-r key.
__device__ Key block_top_n_sorted(Key (&keys)[kLogprobTop64MergeItems], int n,
                                  typename Top64Sort::TempStorage& storage, Key* ranked) {
    Top64Sort(storage).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int i = 0; i < kLogprobTop64MergeItems; ++i) {
        const int rank = static_cast<int>(threadIdx.x) * kLogprobTop64MergeItems + i;
        if (rank < n) { ranked[rank] = keys[i]; }
    }
    __syncthreads();
    return threadIdx.x < static_cast<unsigned>(n) ? ranked[threadIdx.x] : 0ull;
}

// Per-route constants: the tile candidate stride and the finalize merge width.
template <int kRank>
struct RankRoute;

template <>
struct RankRoute<kTokenLogprobsMaxTop> {
    static constexpr int kMergeItems = kLogprobMergeItemsPerThread;
};

template <>
struct RankRoute<kLogprobTop64Rank> {
    static constexpr int kMergeItems = kLogprobTop64MergeItems;
};

// How one column is scored: `top_n` alternatives (-1 when the column is not scored) and the
// `ranked` leading keys it needs, which a sampler-mode row raises to its candidate count.
struct ColumnScore {
    int top_n    = -1;
    int ranked   = 0;
    int row      = 0;
    bool sampler = false;
};

template <int kRank>
__device__ __forceinline__ ColumnScore column_score(int col, const TokenLogprobRows& rows,
                                                    const std::int32_t* row_counts,
                                                    std::int32_t token_domain) {
    ColumnScore score;
    score.row   = col / rows.cols_per_row;
    const int j = col - score.row * rows.cols_per_row;
    if (((rows.enabled >> score.row) & 1u) == 0u) { return score; }
    if (row_counts != nullptr && j >= row_counts[score.row]) { return score; }
    score.top_n   = rows.top_n[score.row];
    score.ranked  = score.top_n;
    score.sampler = ((rows.sampler >> score.row) & 1u) != 0u;
    if (score.sampler) {
        const TokenLogprobSampler& s = rows.sampling[score.row];
        SamplingConfig cfg;
        cfg.top_k     = s.top_k;
        const int cap =
            s.temperature > 0.0f ? sampling_candidate_cap_bounded(cfg, token_domain, kRank) : 1;
        score.ranked  = max(score.ranked, cap);
    }
    return score;
}

template <typename Logit, int kRank>
__launch_bounds__(kLogprobBlock) __global__
    void token_logprobs_tile_kernel(const Logit* logits, std::int64_t column_stride,
                                    const std::int32_t* row_counts, TokenLogprobRows rows,
                                    std::int32_t token_domain, TokenLogprobsWorkspace workspace) {
    const int tile          = static_cast<int>(blockIdx.x);
    const int col           = static_cast<int>(blockIdx.y);
    const ColumnScore score = column_score<kRank>(col, rows, row_counts, token_domain);
    if (score.top_n < 0) { return; }
    const int n = score.ranked;

    __shared__ float reduce[kLogprobWarps];

    const std::int64_t base = static_cast<std::int64_t>(col) * column_stride;
    const int start         = tile * kLogprobTileItems;
    float x[kLogprobItemsPerThread];
    float local_max = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < kLogprobItemsPerThread; ++i) {
        const int v = start + i * kLogprobBlock + static_cast<int>(threadIdx.x);
        x[i]        = v < token_domain ? sampling_logit(logits, base + v) : -CUDART_INF_F;
        local_max   = fmaxf(local_max, x[i]);
    }
    const float tile_max = block_max(local_max, reduce);
    float local_sum      = 0.0f;
#pragma unroll
    for (int i = 0; i < kLogprobItemsPerThread; ++i) {
        const int v = start + i * kLogprobBlock + static_cast<int>(threadIdx.x);
        if (v < token_domain) { local_sum += __expf(x[i] - tile_max); }
    }
    const float tile_sum = block_sum(local_sum, reduce);
    const int slot       = col * workspace.tiles + tile;
    if (threadIdx.x == 0) {
        workspace.tile_max[slot] = tile_max;
        workspace.tile_sum[slot] = tile_sum;
    }
    if (n == 0) { return; }

    Key keys[kLogprobItemsPerThread];
#pragma unroll
    for (int i = 0; i < kLogprobItemsPerThread; ++i) {
        const int v = start + i * kLogprobBlock + static_cast<int>(threadIdx.x);
        keys[i]     = v < token_domain ? sampling_sort_key(x[i], v) : 0ull;
    }
    Key top = 0ull;
    if constexpr (kRank == kTokenLogprobsMaxTop) {
        __shared__ RankScratch rank;
        top = block_top_n(keys, n, rank);
    } else {
        __shared__ typename Top64Sort::TempStorage sort_storage;
        __shared__ Key ranked[kRank];
        top = block_top_n_sorted(keys, n, sort_storage, ranked);
    }
    if (threadIdx.x < static_cast<unsigned>(n)) {
        workspace.tile_keys[slot * kRank + static_cast<int>(threadIdx.x)] = top;
    }
}

template <typename Logit, int kRank>
__launch_bounds__(kLogprobBlock) __global__
    void token_logprobs_finalize_kernel(const Logit* logits, std::int64_t column_stride,
                                        const std::int32_t* tokens, const std::int32_t* row_counts,
                                        TokenLogprobRows rows, std::int32_t token_domain,
                                        TokenLogprobsWorkspace workspace, LogprobRecord* out) {
    const int col           = static_cast<int>(blockIdx.x);
    const ColumnScore score = column_score<kRank>(col, rows, row_counts, token_domain);
    if (score.top_n < 0) { return; }
    const int n = score.ranked;

    __shared__ float reduce[kLogprobWarps];
    __shared__ float cand_val[kRank];
    __shared__ int cand_idx[kRank];
    __shared__ float prob[kRank];
    __shared__ int n_support;

    const int tiles         = workspace.tiles;
    const float* tile_max   = workspace.tile_max + col * tiles;
    const float* tile_sum   = workspace.tile_sum + col * tiles;
    float local_max         = -CUDART_INF_F;
    for (int t = static_cast<int>(threadIdx.x); t < tiles; t += kLogprobBlock) {
        local_max = fmaxf(local_max, tile_max[t]);
    }
    const float global_max = block_max(local_max, reduce);
    float local_sum         = 0.0f;
    for (int t = static_cast<int>(threadIdx.x); t < tiles; t += kLogprobBlock) {
        local_sum += tile_sum[t] * expf(tile_max[t] - global_max);
    }
    const float lse = global_max + logf(block_sum(local_sum, reduce));

    LogprobRecord& record = out[col];
    if (threadIdx.x == 0) {
        const std::int32_t token = tokens[col];
        const std::int64_t base  = static_cast<std::int64_t>(col) * column_stride;
        const float chosen = (token >= 0 && token < token_domain) ? sampling_logit(logits, base + token)
                                                                  : CUDART_NAN_F;
        record.lp          = chosen - lse;
        record.lse         = lse;
    }

    Key top = 0ull;
    if (n > 0) {
        constexpr int kMergeItems = RankRoute<kRank>::kMergeItems;
        Key keys[kMergeItems];
        const int count = tiles * n;
        const Key* tile_keys = workspace.tile_keys + static_cast<std::int64_t>(col) * tiles * kRank;
#pragma unroll
        for (int i = 0; i < kMergeItems; ++i) {
            const int p = static_cast<int>(threadIdx.x) + i * kLogprobBlock;
            keys[i]     = p < count ? tile_keys[(p / n) * kRank + p % n] : 0ull;
        }
        if constexpr (kRank == kTokenLogprobsMaxTop) {
            __shared__ RankScratch rank;
            top = block_top_n(keys, n, rank);
        } else {
            __shared__ typename Top64Sort::TempStorage sort_storage;
            __shared__ Key ranked[kRank];
            top = block_top_n_sorted(keys, n, sort_storage, ranked);
        }
    }
    if (!score.sampler) {
        if (threadIdx.x < static_cast<unsigned>(kTokenLogprobsMaxTop)) {
            const int r = static_cast<int>(threadIdx.x);
            if (r < n && top != 0ull) {
                record.top_id[r] = sampling_key_index(top);
                record.top_lp[r] = sampling_key_float(top) - lse;
            } else {
                record.top_id[r] = -1;
                record.top_lp[r] = -CUDART_INF_F;
            }
        }
        return;
    }

    // Sampler mode: the ranked keys are sample()'s candidates in its order, and
    // sampling_normalize_support() is the routine sample() itself runs on them, so the support
    // and its FP32 probabilities are the ones the draw used.
    if (threadIdx.x < static_cast<unsigned>(n)) {
        cand_val[threadIdx.x] = sampling_key_float(top);
        cand_idx[threadIdx.x] = sampling_key_index(top);
    }
    __syncthreads();
    const TokenLogprobSampler& s = rows.sampling[score.row];
    if (s.temperature > 0.0f) {
        SamplingConfig cfg;
        cfg.temperature = s.temperature;
        cfg.top_k       = s.top_k;
        cfg.top_p       = s.top_p;
        cfg.min_p       = s.min_p;
        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support,
                                   sampling_candidate_cap_bounded(cfg, token_domain, kRank));
    } else {
        if (threadIdx.x == 0) {
            prob[0]   = 1.0f;
            n_support = 1;
        }
        __syncthreads();
    }
    const int support = n_support;
    if (threadIdx.x == 0) {
        const std::int32_t token = tokens[col];
        float lp                 = -CUDART_INF_F;
        for (int j = 0; j < support; ++j) {
            if (cand_idx[j] == token) {
                lp = logf(prob[j]);
                break;
            }
        }
        record.lp = lp;
    }
    if (threadIdx.x < static_cast<unsigned>(kTokenLogprobsMaxTop)) {
        const int r = static_cast<int>(threadIdx.x);
        if (r < score.top_n && r < support) {
            record.top_id[r] = cand_idx[r];
            record.top_lp[r] = logf(prob[r]);
        } else {
            record.top_id[r] = -1;
            record.top_lp[r] = -CUDART_INF_F;
        }
    }
}

template <typename Logit, int kRank>
void launch_typed(const Tensor& logits, const Tensor& tokens, const std::int32_t* row_counts,
                  std::int32_t token_domain, const TokenLogprobRows& rows, LogprobRecord* out,
                  DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t columns   = logits.ne[1];
    const std::int64_t stride    = logits.nb[1] / static_cast<std::int64_t>(sizeof(Logit));
    const auto layout = make_token_logprobs_workspace_layout(token_domain, columns, kRank);
    const TokenLogprobsWorkspace scratch = layout.bind(workspace);
    const auto* data             = static_cast<const Logit*>(logits.data);
    const dim3 tile_grid(static_cast<unsigned>(layout.tiles), static_cast<unsigned>(columns));
    token_logprobs_tile_kernel<Logit, kRank><<<tile_grid, kLogprobBlock, 0, stream>>>(
        data, stride, row_counts, rows, token_domain, scratch);
    CUDA_CHECK(cudaGetLastError());
    token_logprobs_finalize_kernel<Logit, kRank>
        <<<static_cast<unsigned>(columns), kLogprobBlock, 0, stream>>>(
            data, stride, static_cast<const std::int32_t*>(tokens.data), row_counts, rows,
            token_domain, scratch, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void token_logprobs_launch(const Tensor& logits, const Tensor& tokens,
                           const std::int32_t* row_counts, std::int32_t token_domain,
                           const TokenLogprobRows& rows, LogprobRecord* out, DeviceSpan workspace,
                           cudaStream_t stream) {
    const bool top64 = rows.candidates == SamplerCandidates::Top64;
    if (logits.dtype == DType::FP32) {
        if (top64) {
            launch_typed<float, kLogprobTop64Rank>(logits, tokens, row_counts, token_domain, rows,
                                                   out, workspace, stream);
        } else {
            launch_typed<float, kTokenLogprobsMaxTop>(logits, tokens, row_counts, token_domain,
                                                      rows, out, workspace, stream);
        }
    } else if (top64) {
        launch_typed<__nv_bfloat16, kLogprobTop64Rank>(logits, tokens, row_counts, token_domain,
                                                       rows, out, workspace, stream);
    } else {
        launch_typed<__nv_bfloat16, kTokenLogprobsMaxTop>(logits, tokens, row_counts, token_domain,
                                                          rows, out, workspace, stream);
    }
}

} // namespace ninfer::ops::detail
