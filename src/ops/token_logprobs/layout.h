#pragma once

// Private route geometry and workspace layout of include/ninfer/ops/token_logprobs.h. The same
// builder supplies the public sizing query and the launcher binding.

#include "core/layout.h"
#include "ninfer/ops/token_logprobs.h"
#include "ops/common/math.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kLogprobBlock          = 256;
inline constexpr int kLogprobWarps          = kLogprobBlock / 32;
inline constexpr int kLogprobItemsPerThread = 16;
inline constexpr int kLogprobTileItems      = kLogprobBlock * kLogprobItemsPerThread;
// The finalize block holds every tile candidate of one column in registers.
inline constexpr int kLogprobMergeItemsPerThread = 8;
inline constexpr int kLogprobMergeCapacity       = kLogprobBlock * kLogprobMergeItemsPerThread;

inline int token_logprobs_tiles(int token_domain) {
    return div_up(token_domain, kLogprobTileItems);
}

static_assert(kTokenLogprobsMaxTokenDomain / kLogprobTileItems * kTokenLogprobsMaxTop <=
                  kLogprobMergeCapacity,
              "final merge must hold every tile candidate of the largest token domain");
static_assert(kTokenLogprobsMaxTokenDomain % kLogprobTileItems == 0);

// The Top64 route ranks up to 64 keys per tile and merges them in a 16-item-per-thread block sort.
inline constexpr int kLogprobTop64Rank       = 64;
inline constexpr int kLogprobTop64MergeItems = 16;
static_assert(kTokenLogprobsTop64MaxTokenDomain / kLogprobTileItems * kLogprobTop64Rank <=
                  kLogprobBlock * kLogprobTop64MergeItems,
              "top-64 final merge must hold every tile candidate of the largest token domain");
static_assert(kTokenLogprobsTop64MaxTokenDomain % kLogprobTileItems == 0);

struct TokenLogprobsWorkspace {
    float* tile_max                = nullptr; // [C, tiles]
    float* tile_sum                = nullptr; // [C, tiles], exp-sum shifted by tile_max
    unsigned long long* tile_keys  = nullptr; // [C, tiles, rank], ranked tile candidates
    std::int32_t tiles             = 0;
};

struct TokenLogprobsWorkspaceLayout {
    TensorRegion tile_max;
    TensorRegion tile_sum;
    TensorRegion tile_keys;
    std::size_t bytes  = 0;
    std::int32_t tiles = 0;

    [[nodiscard]] TokenLogprobsWorkspace bind(DeviceSpan backing) const {
        return {
            static_cast<float*>(tile_max.bind(backing).data),
            static_cast<float*>(tile_sum.bind(backing).data),
            static_cast<unsigned long long*>(tile_keys.bind(backing).data),
            tiles,
        };
    }
};

// `rank` is the route's tile candidate stride: kTokenLogprobsMaxTop (Top20) or kLogprobTop64Rank.
inline TokenLogprobsWorkspaceLayout make_token_logprobs_workspace_layout(std::int32_t token_domain,
                                                                         std::int32_t columns,
                                                                         std::int32_t rank) {
    TokenLogprobsWorkspaceLayout out;
    out.tiles = token_logprobs_tiles(token_domain);
    LayoutBuilder layout;
    out.tile_max  = layout.add_tensor(DType::FP32, {out.tiles, columns}, 256,
                                      "token logprobs tile maxima");
    out.tile_sum  = layout.add_tensor(DType::FP32, {out.tiles, columns}, 256,
                                      "token logprobs tile exp-sums");
    out.tile_keys = layout.add_tensor(DType::I64, {rank, out.tiles, columns}, 256,
                                      "token logprobs tile candidates");
    out.bytes     = layout.finish(256, "token logprobs workspace");
    return out;
}

} // namespace ninfer::ops::detail
