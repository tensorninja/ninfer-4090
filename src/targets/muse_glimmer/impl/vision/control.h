#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace ninfer::targets::muse_glimmer::vision {

// Token controls for a batch of identically sized temporal groups. The tower
// stays in window order through both attention modes, including the MLPs.
struct Control {
    std::vector<int> order, shuffle, positions, indices, cu{0};
    std::vector<float> weights;
    int uniform = 0;

    Control(int height, int width, int groups, int side) {
        const int area = height * width, patches = groups * area;
        order.reserve(patches);
        shuffle.resize(patches);
        positions.resize(2 * patches);
        indices.resize(4 * patches);
        weights.resize(4 * patches);
        for (int group = 0; group < groups; ++group) {
            for (int top = 0; top < height; top += side) {
                for (int left = 0; left < width; left += side) {
                    for (int y = top; y < std::min(top + side, height); ++y) {
                        for (int x = left; x < std::min(left + side, width); ++x) {
                            const int p = y * width + x;
                            const int i = static_cast<int>(order.size());
                            order.push_back(group * area + p);
                            positions[i]           = x + 1;
                            positions[patches + i] = y + 1;
                            const int merged = group * (area / 4) + (y / 2) * (width / 2) + x / 2;
                            shuffle[4 * merged + 2 * (y % 2) + x % 2] = i;
                            // The learned table uses [T,W,H], unlike the rotary coordinates.
                            const float row = (p / height + .5f) * side / width - .5f;
                            const float col = (p % height + .5f) * side / height - .5f;
                            for (int corner = 0; corner < 4; ++corner) {
                                const int r = int(std::floor(row)) + corner / 2;
                                const int c = int(std::floor(col)) + corner % 2;
                                if (r >= 0 && r < side && c >= 0 && c < side) {
                                    indices[4 * i + corner] = r * side + c;
                                    weights[4 * i + corner] =
                                        (1 - std::abs(row - r)) * (1 - std::abs(col - c));
                                }
                            }
                        }
                    }
                    cu.push_back(static_cast<int>(order.size()));
                }
            }
        }
        uniform = cu[1];
        for (std::size_t i = 2; i < cu.size(); ++i) {
            if (cu[i] - cu[i - 1] != uniform) {
                uniform = 0;
                break;
            }
        }
    }
};
} // namespace ninfer::targets::muse_glimmer::vision
