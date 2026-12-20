#pragma once

#include "artifact/sha256.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::media::muse_glimmer {

struct Group {
    int first_frame, last_frame;
    double timestamp;
    artifact::Sha256Digest identity;
};

struct Item {
    int height = 0, width = 0; // raw patches per temporal group
    std::vector<Group> groups;
    // Raster order [group, height, width, time=2, RGB, y=14, x=14]. The window
    // gather normalizes the uploaded bytes directly into the BF16 stem input.
    std::vector<std::uint8_t> patches;

    [[nodiscard]] int rows() const { return height * width / 4; }
};

void validate_processor(std::string_view config);
std::vector<int> sample_indices(int total, double fps);
Item preprocess(std::span<const std::uint8_t> bytes, bool video, std::uint32_t remaining_tokens);

} // namespace ninfer::media::muse_glimmer
