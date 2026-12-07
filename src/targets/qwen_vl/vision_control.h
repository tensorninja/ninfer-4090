#pragma once

// The host control of each prompt Vision item: patch positions, attention segments, the merged
// tokens' scatter targets and the bilinear position-table lookups the encoder consumes.

#include "targets/qwen_vl/prompt.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::targets::qwen_vl {

struct VisionItemControl {
    PromptModality modality = PromptModality::Image;
    VisionGrid grid;
    std::size_t patch_begin     = 0;
    std::size_t patch_count     = 0;
    std::size_t merged_count    = 0;
    std::int32_t segment_length = 0;
    std::int32_t segment_count  = 0;
    std::vector<std::int32_t> position_ids;
    std::vector<std::int32_t> cu_seqlens;
    std::vector<std::int32_t> scatter_indices;
    std::vector<std::int32_t> position_table_indices;
    std::vector<float> position_table_weights;
};

struct VisionControl {
    std::vector<VisionItemControl> items;
};

[[nodiscard]] VisionControl build_vision_control(const PromptData& prompt);

} // namespace ninfer::targets::qwen_vl
