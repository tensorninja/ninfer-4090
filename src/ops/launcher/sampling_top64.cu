// Implements: include/ninfer/ops/sampling.h, sample() with SamplerCandidates::Top64.
// Match: validated contiguous BF16 or FP32 logits, token domain <= kSamplerTop64MaxTokenDomain,
// any positive B.
// Algorithm: one block per (4096-token tile, row) sorts the tile's exact (value, lower id) keys
// with a block merge sort and keeps its leading K keys (greedy rows keep the tile maximum); one
// block per row merges every tile's keys the same way and runs sample()'s own support and draw
// routines on the K leading candidates. Ranking is exact, so the candidate set and its order equal
// the Top20 route's for every top_k it represents.
#include "ops/launcher/sampling_top64.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/kernel/sampling_device.cuh"

#include <cub/block/block_merge_sort.cuh>

#include <cuda_bf16.h>

namespace ninfer::ops::detail {
namespace {

constexpr int kBound     = static_cast<int>(SamplerCandidates::Top64);
constexpr int kBlock     = 256;
constexpr int kItems     = 16;
constexpr int kTileItems = kBlock * kItems;
constexpr int kMaxTiles  = kSamplerTop64MaxTokenDomain / kTileItems;
using Key                = unsigned long long;
using Top64Sort          = cub::BlockMergeSort<Key, kBlock, kItems>;

static_assert(kSamplerTop64MaxTokenDomain % kTileItems == 0);
static_assert(kMaxTiles * kBound <= kTileItems, "final merge must hold every tile candidate");

int tiles_of(std::int32_t token_domain) { return div_up(token_domain, kTileItems); }

struct Top64Layout {
    TensorRegion keys; // I64 [64, tiles, B]
    std::size_t bytes  = 0;
    std::int32_t tiles = 0;
};

Top64Layout make_layout(std::int32_t token_domain, std::int32_t columns) {
    Top64Layout out;
    out.tiles = tiles_of(token_domain);
    LayoutBuilder layout;
    out.keys  = layout.add_tensor(DType::I64, {kBound, out.tiles, columns}, 256,
                                  "top-64 sampling tile candidates");
    out.bytes = layout.finish(256, "top-64 sampling workspace");
    return out;
}

template <typename Logit>
__launch_bounds__(kBlock) __global__
    void top64_tile_kernel(const Logit* logits, const SamplingConfig* configs,
                           std::int32_t token_domain, std::int32_t physical_rows, Key* tile_keys,
                           std::int32_t tiles) {
    const int tile           = static_cast<int>(blockIdx.x);
    const int row            = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const std::int64_t base  = static_cast<std::int64_t>(row) * physical_rows;
    const int start          = tile * kTileItems;
    Key* dst                 = tile_keys + (static_cast<std::int64_t>(row) * tiles + tile) * kBound;

    __shared__ typename Top64Sort::TempStorage sort_storage;
    __shared__ Key warp_keys[kBlock / 32];
    Key keys[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int v = start + i * kBlock + static_cast<int>(threadIdx.x);
        if (v < token_domain) {
            const float raw = sampling_logit(logits, base + v);
            keys[i] = sampling_sort_key(greedy ? raw : sampling_adjusted_logit(raw, v, cfg), v);
        } else {
            keys[i] = 0ull;
        }
    }
    if (greedy) {
        Key best = keys[0];
#pragma unroll
        for (int i = 1; i < kItems; ++i) { best = keys[i] > best ? keys[i] : best; }
        best = sampling_block_max_key(best, warp_keys);
        if (threadIdx.x == 0) { dst[0] = best; }
        return;
    }
    const int cap = sampling_candidate_cap_bounded(cfg, token_domain, kBound);
    // Blocked arrangement: thread t holds ranks [kItems*t, kItems*t + kItems).
    Top64Sort(sort_storage).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int rank = static_cast<int>(threadIdx.x) * kItems + i;
        if (rank < cap) { dst[rank] = keys[i]; }
    }
}

__launch_bounds__(kBlock) __global__
    void top64_finalize_kernel(std::int32_t* out, const SamplingConfig* configs,
                               const std::int32_t* logical_positions, std::int32_t purpose,
                               std::int32_t token_domain, const Key* tile_keys,
                               std::int32_t tiles) {
    const int row            = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = configs[row];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const Key* src           = tile_keys + static_cast<std::int64_t>(row) * tiles * kBound;

    __shared__ typename Top64Sort::TempStorage sort_storage;
    __shared__ Key warp_keys[kBlock / 32];
    __shared__ float cand_val[kBound];
    __shared__ int cand_idx[kBound];
    __shared__ float prob[kBound];
    __shared__ int n_support;

    if (greedy) {
        Key best = 0ull;
        for (int t = static_cast<int>(threadIdx.x); t < tiles; t += kBlock) {
            best = src[t * kBound] > best ? src[t * kBound] : best;
        }
        best = sampling_block_max_key(best, warp_keys);
        if (threadIdx.x == 0) { out[row] = sampling_key_index(best); }
        return;
    }

    const int cap   = sampling_candidate_cap_bounded(cfg, token_domain, kBound);
    const int count = tiles * cap;
    Key keys[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int p = i * kBlock + static_cast<int>(threadIdx.x);
        keys[i]     = p < count ? src[(p / cap) * kBound + p % cap] : 0ull;
    }
    Top64Sort(sort_storage).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int rank = static_cast<int>(threadIdx.x) * kItems + i;
        if (rank < cap) {
            cand_val[rank] = sampling_key_float(keys[i]);
            cand_idx[rank] = sampling_key_index(keys[i]);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (threadIdx.x != 0) { return; }
    const int support = n_support;
    const float u     = sampling_uniform(cfg.seed, logical_positions[row], purpose, 0u);
    float acc         = 0.0f;
    int picked        = cand_idx[support - 1];
    for (int j = 0; j < support; ++j) {
        acc += prob[j];
        if (u < acc) {
            picked = cand_idx[j];
            break;
        }
    }
    out[row] = picked;
    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
}

template <typename Logit>
void launch_typed(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                  const SamplingConfig* configs, const Tensor& logical_positions,
                  std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t rows  = logits.ne[1];
    const Top64Layout layout = make_layout(token_domain, rows);
    auto* keys               = static_cast<Key*>(layout.keys.bind(workspace).data);
    const dim3 tile_grid(static_cast<unsigned>(layout.tiles), static_cast<unsigned>(rows));
    top64_tile_kernel<Logit>
        <<<tile_grid, kBlock, 0, stream>>>(static_cast<const Logit*>(logits.data), configs,
                                           token_domain, logits.ne[0], keys, layout.tiles);
    CUDA_CHECK(cudaGetLastError());
    top64_finalize_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(out.data), configs,
        static_cast<const std::int32_t*>(logical_positions.data), purpose, token_domain, keys,
        layout.tiles);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t sampling_top64_workspace_bytes(std::int32_t token_domain, std::int32_t columns) {
    return make_layout(token_domain, columns).bytes;
}

void sample_top64_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        launch_typed<float>(logits, out, token_domain, configs, logical_positions, purpose,
                            workspace, stream);
    } else {
        launch_typed<__nv_bfloat16>(logits, out, token_domain, configs, logical_positions, purpose,
                                    workspace, stream);
    }
}

} // namespace ninfer::ops::detail
