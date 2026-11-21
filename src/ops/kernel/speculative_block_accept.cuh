#pragma once

// Implements: include/ninfer/ops/speculative_round.h (speculative_accept_block_drafts)
// Match: FP32 target verification columns, BF16 step-major draft columns, K<=7, B<=8.
// Algorithm assumptions: every column (K+1 target, K draft) of every row builds its truncated
// distribution with the sampler's partial/group key pipeline, in three launches without device
// counters; one thread per row then runs the sequential accept. Greedy rows build only the target
// argmax; point-mass draft rows build no draft column.

#include "ops/kernel/sampling_device.cuh"
#include "ops/kernel/speculative_round.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kBlockAcceptMaxDrafts = 7;

// One thread per verify id: column j of row b is the anchor (j=0) or step-major proposal j-1.
__global__ void block_verify_ids_kernel(const std::int32_t* anchors, const std::int32_t* drafts,
                                        std::int32_t* verify_ids, int k, int batch) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= (k + 1) * batch) { return; }
    const int row     = index / (k + 1);
    const int col     = index - row * (k + 1);
    verify_ids[index] = col == 0 ? anchors[row] : drafts[(col - 1) * batch + row];
}

struct BlockAcceptColumns {
    const float* target                 = nullptr; // [rows, K+1, B]
    const __nv_bfloat16* drafts         = nullptr; // [rows, B, K]
    const std::int32_t* ids             = nullptr; // [B, K]
    const SamplingConfig* configs       = nullptr;
    const SamplingConfig* draft_configs = nullptr;
    std::int32_t physical_rows          = 0;
    std::int32_t token_domain           = 0;
    std::int32_t k                      = 0;
    std::int32_t batch                  = 0;
};

// Column c < K+1 is target column c; c > K is draft column c-K-1.
struct BlockAcceptColumn {
    bool skip   = false;
    bool greedy = false;
    SamplingConfig cfg;
    int overlay_len = 0;
};

__device__ inline BlockAcceptColumn block_accept_column(const BlockAcceptColumns& c, int row,
                                                        int col) {
    BlockAcceptColumn out;
    const SamplingConfig target = c.configs[row];
    const bool greedy_row       = !(target.temperature > 0.0f);
    if (col <= c.k) {
        out.cfg         = target;
        out.greedy      = greedy_row;
        out.overlay_len = greedy_row ? 0 : col;
        return out;
    }
    out.cfg  = c.draft_configs[row];
    out.skip = greedy_row || !(out.cfg.temperature > 0.0f);
    return out;
}

__device__ inline float block_accept_logit(const BlockAcceptColumns& c, int row, int col, int v) {
    if (col <= c.k) {
        return c.target[(static_cast<std::int64_t>(row) * (c.k + 1) + col) * c.physical_rows + v];
    }
    const int step = col - c.k - 1;
    return __bfloat162float(
        c.drafts[(static_cast<std::int64_t>(step) * c.batch + row) * c.physical_rows + v]);
}

__device__ inline void block_accept_load_overlay(const BlockAcceptColumns& c, int row,
                                                 std::int32_t* overlay) {
    if (threadIdx.x < c.k) { overlay[threadIdx.x] = c.ids[threadIdx.x * c.batch + row]; }
    __syncthreads();
}

__launch_bounds__(kSamplerBlock) __global__
    void block_accept_partial_kernel(BlockAcceptColumns c, SamplingWorkspace workspace,
                                     std::size_t row_stride) {
    const int row                  = static_cast<int>(blockIdx.z);
    const int col                  = static_cast<int>(blockIdx.y);
    const int partial              = static_cast<int>(blockIdx.x);
    const BlockAcceptColumn column = block_accept_column(c, row, col);
    if (column.skip) { return; }
    workspace = speculative_workspace_row(workspace, row_stride, row);

    __shared__ typename SamplingPartialSort::TempStorage sort_storage;
    __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
    __shared__ std::int32_t overlay[kBlockAcceptMaxDrafts];
    block_accept_load_overlay(c, row, overlay);
    unsigned long long keys[kSamplerItemsPerThread];
    const int cap        = column.greedy ? 1 : sampling_candidate_cap(column.cfg, c.token_domain);
    const int tile_start = partial * kSamplerPartialTileItems;
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < c.token_domain) {
            const float raw = block_accept_logit(c, row, col, v);
            const float x   = column.greedy ? raw
                                            : sampling_adjusted_logit(raw, v, column.cfg, overlay,
                                                                      column.overlay_len);
            keys[item]      = sampling_sort_key(x, v);
        } else {
            keys[item] = 0ull;
        }
    }
    if (column.greedy) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_block_max_key(best, warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, partial, 0)] = best;
        }
        return;
    }
    SamplingPartialSort(sort_storage).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerItemsPerThread + item;
        if (rank < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, partial, rank)] =
                keys[item];
        }
    }
}

// Merges `count` candidate lists of `cap` keys, starting at partial slot `first`, into the best
// `cap` keys in descending order (block-wide; `keys` is the sorted per-thread result).
__device__ inline void block_accept_merge(const SamplingWorkspace& workspace, int col, int first,
                                          int count, int cap,
                                          typename SamplingGroupSort::TempStorage& storage,
                                          unsigned long long (&keys)[kSamplerGroupItemsPerThread]) {
    const int n = count * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + threadIdx.x;
        keys[item]  = p < n ? workspace.partial_keys[sampling_partial_offset(
                                 workspace, col, first + p / cap, p % cap)]
                            : 0ull;
    }
    SamplingGroupSort(storage).Sort(keys, SamplingKeyGreater{});
}

__launch_bounds__(kSamplerGroupBlock) __global__
    void block_accept_group_kernel(BlockAcceptColumns c, std::int32_t partial_blocks,
                                   SamplingWorkspace workspace, std::size_t row_stride) {
    const int row                  = static_cast<int>(blockIdx.z);
    const int col                  = static_cast<int>(blockIdx.y);
    const int group                = static_cast<int>(blockIdx.x);
    const BlockAcceptColumn column = block_accept_column(c, row, col);
    if (column.skip) { return; }
    workspace = speculative_workspace_row(workspace, row_stride, row);
    __shared__ typename SamplingGroupSort::TempStorage storage;
    unsigned long long keys[kSamplerGroupItemsPerThread];
    const int cap   = column.greedy ? 1 : sampling_candidate_cap(column.cfg, c.token_domain);
    const int first = group * kSamplerPartialsPerGroup;
    const int count = min(kSamplerPartialsPerGroup, partial_blocks - first);
    block_accept_merge(workspace, col, first, count, cap, storage, keys);
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, partial_blocks + group,
                                                           rank)] = keys[item];
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__
    void block_accept_final_kernel(BlockAcceptColumns c, std::int32_t partial_blocks,
                                   std::int32_t groups, SamplingWorkspace workspace,
                                   std::size_t row_stride) {
    const int row                  = static_cast<int>(blockIdx.y);
    const int col                  = static_cast<int>(blockIdx.x);
    const BlockAcceptColumn column = block_accept_column(c, row, col);
    if (column.skip) { return; }
    workspace = speculative_workspace_row(workspace, row_stride, row);
    __shared__ typename SamplingGroupSort::TempStorage storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    unsigned long long keys[kSamplerGroupItemsPerThread];
    const int cap = column.greedy ? 1 : sampling_candidate_cap(column.cfg, c.token_domain);
    block_accept_merge(workspace, col, partial_blocks, groups, cap, storage, keys);
    if (column.greedy) {
        if (threadIdx.x == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)]  = sampling_key_index(keys[0]);
            workspace.dist_prob[sampling_dist_offset(col, 0)] = 1.0f;
            workspace.dist_support[col]                       = 1;
        }
        return;
    }
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            cand_val[rank] = sampling_key_float(keys[item]);
            cand_idx[rank] = sampling_key_index(keys[item]);
        }
    }
    __syncthreads();
    sampling_normalize_support(column.cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (threadIdx.x == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            workspace.dist_idx[sampling_dist_offset(col, j)]  = cand_idx[j];
            workspace.dist_prob[sampling_dist_offset(col, j)] = prob[j];
        }
    }
}

__device__ inline float block_accept_mass(const SamplingWorkspace& workspace, int col, int token) {
    const int n = workspace.dist_support[col];
    for (int j = 0; j < n; ++j) {
        if (workspace.dist_idx[sampling_dist_offset(col, j)] == token) {
            return workspace.dist_prob[sampling_dist_offset(col, j)];
        }
    }
    return 0.0f;
}

__global__ void block_accept_commit_kernel(BlockAcceptColumns c, const std::int32_t* lengths,
                                           std::int32_t* licensed_tokens,
                                           std::int32_t* licensed_counts, std::int32_t* accepted,
                                           SamplingWorkspace workspace, std::size_t row_stride) {
    const int row = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0) { return; }
    workspace                  = speculative_workspace_row(workspace, row_stride, row);
    const int k                = c.k;
    const SamplingConfig cfg   = c.configs[row];
    const SamplingConfig draft = c.draft_configs[row];
    const bool point_mass      = !(draft.temperature > 0.0f);
    std::int32_t* tokens       = licensed_tokens + row * (k + 1);
    const auto proposal        = [&](int i) { return c.ids[i * c.batch + row]; };
    const auto target_token = [&](int j) { return workspace.dist_idx[sampling_dist_offset(j, 0)]; };

    int a     = 0;
    int tstar = 0;
    if (!(cfg.temperature > 0.0f)) {
        while (a < k && proposal(a) == target_token(a)) { ++a; }
        tstar = target_token(a);
    } else {
        const int L = lengths[row];
        bool done   = false;
        for (int i = 0; i < k && !done; ++i) {
            const int d    = proposal(i);
            const float pd = block_accept_mass(workspace, i, d);
            const float qd = point_mass ? 1.0f : block_accept_mass(workspace, k + 1 + i, d);
            const float u =
                sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
            if (u * qd < pd) {
                a = i + 1;
                continue;
            }
            done        = true;
            const int n = workspace.dist_support[i];
            const float ur =
                sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeCorrection, 0u);
            float mass = 0.0f;
            for (int j = 0; j < n; ++j) {
                const int v   = workspace.dist_idx[sampling_dist_offset(i, j)];
                const float q = point_mass ? (v == d ? 1.0f : 0.0f)
                                           : block_accept_mass(workspace, k + 1 + i, v);
                mass += fmaxf(workspace.dist_prob[sampling_dist_offset(i, j)] - q, 0.0f);
            }
            if (!(mass > 0.0f)) {
                tstar = sampling_pick_from_support(workspace.dist_idx + sampling_dist_offset(i, 0),
                                                   workspace.dist_prob + sampling_dist_offset(i, 0),
                                                   n, -1, ur);
                break;
            }
            const float goal = ur * mass;
            float acc        = 0.0f;
            for (int j = 0; j < n; ++j) {
                const int v   = workspace.dist_idx[sampling_dist_offset(i, j)];
                const float q = point_mass ? (v == d ? 1.0f : 0.0f)
                                           : block_accept_mass(workspace, k + 1 + i, v);
                const float r = fmaxf(workspace.dist_prob[sampling_dist_offset(i, j)] - q, 0.0f);
                if (r <= 0.0f) { continue; }
                acc += r;
                tstar = v;
                if (goal < acc) { break; }
            }
        }
        if (!done) {
            const float u =
                sampling_uniform(cfg.seed, L + k + 1, kSamplePurposeSpeculativeBonus, 0u);
            tstar = sampling_pick_from_support(workspace.dist_idx + sampling_dist_offset(k, 0),
                                               workspace.dist_prob + sampling_dist_offset(k, 0),
                                               workspace.dist_support[k], -1, u);
        }
    }
    for (int i = 0; i <= k; ++i) { tokens[i] = 0; }
    for (int i = 0; i < a; ++i) { tokens[i] = proposal(i); }
    tokens[a]            = tstar;
    licensed_counts[row] = a + 1;
    accepted[row]        = a;
    if (cfg.temperature > 0.0f && cfg.token_counts != nullptr) {
        for (int i = 0; i <= a; ++i) { atomicAdd(&cfg.token_counts[tokens[i]], 1); }
    }
}

} // namespace ninfer::ops
