// Implements: include/ninfer/ops/speculative_round.h, speculative_accept_matched_drafts().
// Match: contiguous BF16 or FP32 logits [physical_rows,W,B], 2<=W<=16, 1<=B<=8, token domain in
// [1, kSamplerTop64MaxTokenDomain].
// Algorithm: column j of row b is sampled exactly as sample(Top64) samples one decode row, with the
// penalty overlay of the row's draft prefix (verify_ids[1..j]) and the key (seed, L+j+1, Decode):
// one block per (4096-token tile, column) keeps the tile's leading keys, one block per column
// merges them and draws. One thread per row then walks the matched prefix and licenses it.
#include "ninfer/ops/speculative_round.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/kernel/sampling_device.cuh"

#include <cub/block/block_merge_sort.cuh>

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kBound      = static_cast<int>(SamplerCandidates::Top64);
constexpr int kBlock      = 256;
constexpr int kItems      = 16;
constexpr int kTileItems  = kBlock * kItems;
constexpr int kMaxColumns = 16;
constexpr int kMaxRows    = 8;
using Key                 = unsigned long long;
using Sort                = cub::BlockMergeSort<Key, kBlock, kItems>;

static_assert(kSamplerTop64MaxTokenDomain / kTileItems * kBound <= kTileItems);

struct Layout {
    TensorRegion keys;    // I64 [64, tiles, W*B]
    TensorRegion targets; // I32 [W*B]
    std::size_t bytes  = 0;
    std::int32_t tiles = 0;
};

Layout make_layout(std::int32_t token_domain, std::int32_t columns) {
    Layout out;
    out.tiles = div_up(token_domain, kTileItems);
    LayoutBuilder layout;
    out.keys    = layout.add_tensor(DType::I64, {kBound, out.tiles, columns}, 256,
                                    "matched accept tile candidates");
    out.targets = layout.add_tensor(DType::I32, {columns}, 256, "matched accept column draws");
    out.bytes   = layout.finish(256, "matched accept workspace");
    return out;
}

struct Rows {
    const std::int32_t* ids;     // [W,B]
    const std::int32_t* valid;   // [B]
    const std::int32_t* lengths; // [B]
    int width;
};

template <typename Logit>
__launch_bounds__(kBlock) __global__
    void tile_kernel(const Logit* logits, const SamplingConfig* configs, Rows rows,
                     std::int32_t token_domain, std::int32_t physical_rows, Key* tile_keys,
                     std::int32_t tiles) {
    const int tile = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(blockIdx.y);
    const int b = col / rows.width, j = col % rows.width;
    if (j >= rows.valid[b]) { return; }
    const SamplingConfig cfg = configs[b];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const std::int64_t base  = static_cast<std::int64_t>(col) * physical_rows;
    const int start          = tile * kTileItems;
    Key* dst                 = tile_keys + (static_cast<std::int64_t>(col) * tiles + tile) * kBound;
    // Column j continues the draft prefix verify_ids[1..j], not yet in token_counts.
    const std::int32_t* overlay = rows.ids + b * rows.width + 1;

    __shared__ typename Sort::TempStorage sort_storage;
    __shared__ Key warp_keys[kBlock / 32];
    Key keys[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int v = start + i * kBlock + static_cast<int>(threadIdx.x);
        if (v < token_domain) {
            const float raw = sampling_logit(logits, base + v);
            keys[i]         = sampling_sort_key(
                greedy ? raw : sampling_adjusted_logit(raw, v, cfg, overlay, j), v);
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
    Sort(sort_storage).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int rank = static_cast<int>(threadIdx.x) * kItems + i;
        if (rank < cap) { dst[rank] = keys[i]; }
    }
}

__launch_bounds__(kBlock) __global__
    void draw_kernel(const SamplingConfig* configs, Rows rows, std::int32_t token_domain,
                     const Key* tile_keys, std::int32_t tiles, std::int32_t* targets) {
    const int col = static_cast<int>(blockIdx.x);
    const int b = col / rows.width, j = col % rows.width;
    if (j >= rows.valid[b]) { return; }
    const SamplingConfig cfg = configs[b];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const Key* src           = tile_keys + static_cast<std::int64_t>(col) * tiles * kBound;

    __shared__ typename Sort::TempStorage sort_storage;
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
        if (threadIdx.x == 0) { targets[col] = sampling_key_index(best); }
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
    Sort(sort_storage).Sort(keys, SamplingKeyGreater{});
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
    const float u = sampling_uniform(cfg.seed, rows.lengths[b] + j + 1, kSamplePurposeDecode, 0u);
    float acc     = 0.0f;
    int picked    = cand_idx[support - 1];
    for (int s = 0; s < support; ++s) {
        acc += prob[s];
        if (u < acc) {
            picked = cand_idx[s];
            break;
        }
    }
    targets[col] = picked;
}

__global__ void license_kernel(const SamplingConfig* configs, Rows rows,
                               const std::int32_t* targets, std::int32_t* licensed_tokens,
                               std::int32_t* licensed_counts, std::int32_t* accepted) {
    const int b = static_cast<int>(threadIdx.x);
    const int w = rows.width, valid = rows.valid[b];
    const std::int32_t* t = targets + b * w;
    const std::int32_t* d = rows.ids + b * w; // d[j] is the draft at column j's position
    int a                 = 0;
    while (a + 1 < valid && d[a + 1] == t[a]) { ++a; }
    std::int32_t* out = licensed_tokens + b * w;
    for (int j = 0; j < w; ++j) { out[j] = j <= a ? t[j] : 0; }
    licensed_counts[b]       = a + 1;
    accepted[b]              = a;
    const SamplingConfig cfg = configs[b];
    if (cfg.temperature > 0.0f && cfg.token_counts != nullptr) {
        for (int j = 0; j <= a; ++j) { cfg.token_counts[t[j]] += 1; }
    }
}

void check_i32(const Tensor& t, std::int64_t elements, const char* what) {
    if (t.dtype != DType::I32 || !t.is_contiguous() || t.numel() != elements) {
        throw std::invalid_argument(std::string("speculative_accept_matched_drafts: ") + what);
    }
}

} // namespace

std::size_t speculative_accept_matched_drafts_workspace_capacity_bytes(std::int32_t token_domain,
                                                                       std::int32_t max_columns,
                                                                       std::int32_t max_batch) {
    if (token_domain <= 0 || token_domain > kSamplerTop64MaxTokenDomain || max_columns < 2 ||
        max_columns > kMaxColumns || max_batch < 1 || max_batch > kMaxRows) {
        throw std::invalid_argument("speculative_accept_matched_drafts: invalid workspace domain");
    }
    return make_layout(token_domain, max_columns * max_batch).bytes;
}

void speculative_accept_matched_drafts(const Tensor& logits, const Tensor& verify_ids,
                                       const Tensor& valid_columns, const Tensor& lengths,
                                       Tensor& licensed_tokens, Tensor& licensed_counts,
                                       Tensor& accepted, std::int32_t token_domain,
                                       const SamplingConfig* configs, WorkspaceArena& workspace,
                                       cudaStream_t stream) {
    const std::int64_t w = verify_ids.ne[0], b = verify_ids.numel() / std::max<std::int64_t>(w, 1);
    if (w < 2 || w > kMaxColumns || b < 1 || b > kMaxRows || verify_ids.ne[1] != b) {
        throw std::invalid_argument(
            "speculative_accept_matched_drafts: verify_ids must be I32 [W,B]");
    }
    check_i32(verify_ids, w * b, "verify_ids must be contiguous I32 [W,B]");
    check_i32(valid_columns, b, "valid_columns must be contiguous I32 [B]");
    check_i32(lengths, b, "lengths must be contiguous I32 [B]");
    check_i32(licensed_tokens, w * b, "licensed_tokens must be contiguous I32 [W,B]");
    check_i32(licensed_counts, b, "licensed_counts must be contiguous I32 [B]");
    check_i32(accepted, b, "accepted must be contiguous I32 [B]");
    if ((logits.dtype != DType::BF16 && logits.dtype != DType::FP32) || !logits.is_contiguous() ||
        logits.numel() != std::int64_t{logits.ne[0]} * w * b || token_domain <= 0 ||
        token_domain > logits.ne[0] || token_domain > kSamplerTop64MaxTokenDomain ||
        configs == nullptr) {
        throw std::invalid_argument(
            "speculative_accept_matched_drafts: logits must be contiguous BF16/FP32 [rows,W,B]");
    }
    const auto columns       = static_cast<std::int32_t>(w * b);
    const Layout layout      = make_layout(token_domain, columns);
    auto scope               = workspace.scope();
    const DeviceSpan scratch = workspace.alloc_bytes(layout.bytes);
    auto* keys               = static_cast<Key*>(layout.keys.bind(scratch).data);
    auto* targets            = static_cast<std::int32_t*>(layout.targets.bind(scratch).data);
    const Rows rows{static_cast<const std::int32_t*>(verify_ids.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(lengths.data), static_cast<int>(w)};
    const dim3 tile_grid(static_cast<unsigned>(layout.tiles), static_cast<unsigned>(columns));
    if (logits.dtype == DType::FP32) {
        tile_kernel<float><<<tile_grid, kBlock, 0, stream>>>(
            static_cast<const float*>(logits.data), configs, rows, token_domain,
            static_cast<std::int32_t>(logits.ne[0]), keys, layout.tiles);
    } else {
        tile_kernel<__nv_bfloat16><<<tile_grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), configs, rows, token_domain,
            static_cast<std::int32_t>(logits.ne[0]), keys, layout.tiles);
    }
    CUDA_CHECK(cudaGetLastError());
    draw_kernel<<<static_cast<unsigned>(columns), kBlock, 0, stream>>>(configs, rows, token_domain,
                                                                       keys, layout.tiles, targets);
    CUDA_CHECK(cudaGetLastError());
    license_kernel<<<1, static_cast<unsigned>(b), 0, stream>>>(
        configs, rows, targets, static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data),
        static_cast<std::int32_t*>(accepted.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
