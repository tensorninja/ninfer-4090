#include "ninfer/targets/inkling2/image.h"
#include <bit>
#include <cmath>
#include <iostream>
using namespace ninfer::targets::inkling2;

// Independent significand rounding (all nonzero test values are normal BF16).
static float bf(float f) {
    if (!f) return f;
    int e;
    float m = std::frexp(f, &e);
    return std::ldexp(std::nearbyint(m * 256.f), e - 8);
}

int main() {
    constexpr int width = 257, height = 43;
    std::vector<uint8_t> rgb(width * height * 3);
    for (size_t i = 0; i < rgb.size(); i++) rgb[i] = uint8_t(i * 31);
    const auto im = preprocess_rgb(rgb, width, height);
    if (im.patch_width != 14 || im.patch_height != 4 || im.pixels.size() != 14 * 4 * 1200) return 1;
    constexpr float mean[]  = {.48145466f, .4578275f, .40821073f},
                    clip[]  = {.26862954f, .2613026f, .2757771f},
                    scale[] = {.26862954f, .26130258f, .27577711f};
    for (int y = 0; y < 80; y++)
        for (int x = 0; x < 280; x++)
            for (int c = 0; c < 3; c++) {
                float v = (y < height && x < width) ? rgb[(y * width + x) * 3 + c] : -1;
                float expected =
                    bf(2.f * (bf((v / 255.f - mean[c]) / clip[c]) * scale[c] + mean[c]) - 1.f);
                auto i = ((y / 20 * 14 + x / 20) * 400 + y % 20 * 20 + x % 20) * 3 + c;
                if (im.pixels[i] != (std::bit_cast<uint32_t>(expected) >> 16)) {
                    std::cerr << "normalization mismatch at " << x << "," << y << "," << c << "\n";
                    return 1;
                }
            }
}
