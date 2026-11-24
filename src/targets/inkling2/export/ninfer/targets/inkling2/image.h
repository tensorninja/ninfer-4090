#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::inkling2 {
struct PatchImage {
    int patch_width, patch_height; // Native 20px patches after padding to 40px cells.
    std::vector<uint16_t> pixels;  // BF16 [1200,W*H], (py,px,c) features.
};

PatchImage preprocess_rgb(std::span<const uint8_t> rgb, int width, int height);
} // namespace ninfer::targets::inkling2
