#include "ninfer/targets/inkling2/image.h"
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::inkling2 {
namespace {
uint16_t bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

using PixelTable = std::array<std::array<uint16_t, 257>, 3>;

PixelTable normalized_pixels() {
    constexpr float mean[]{.48145466f, .4578275f, .40821073f},
        clip[]{.26862954f, .2613026f, .2757771f}, scale[]{.26862954f, .26130258f, .27577711f};
    PixelTable lut{};
    for (int c = 0; c < 3; c++)
        for (int v = -1; v < 256; v++) {
            auto norm     = bf16((v / 255.f - mean[c]) / clip[c]);
            float scaled  = std::bit_cast<float>(uint32_t(norm) << 16) * scale[c];
            lut[c][v + 1] = bf16(2.f * (scaled + mean[c]) - 1.f);
        }
    return lut;
}
} // namespace

PatchImage preprocess_rgb(std::span<const uint8_t> rgb, int width, int height) {
    if (width <= 0 || height <= 0 || uint64_t(width) * height * 3 != rgb.size())
        throw std::invalid_argument("image: expected packed RGB8");
    const int w = 2 * (1 + (width - 1) / 40), h = 2 * (1 + (height - 1) / 40);
    if (int64_t(w) * h >= std::numeric_limits<int>::max())
        throw std::invalid_argument("image: patch grid too large");
    PatchImage image{w, h, std::vector<uint16_t>(size_t(w) * h * 1200)};
    static const auto lut = normalized_pixels();
    auto* dst             = image.pixels.data();
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int py = 0; py < 20; py++)
                for (int px = 0; px < 20; px++) {
                    int64_t iy = int64_t(y) * 20 + py, ix = int64_t(x) * 20 + px;
                    for (int c = 0; c < 3; c++)
                        *dst++ =
                            lut[c]
                               [iy < height && ix < width ? rgb[(iy * width + ix) * 3 + c] + 1 : 0];
                }
    return image;
}
} // namespace ninfer::targets::inkling2
