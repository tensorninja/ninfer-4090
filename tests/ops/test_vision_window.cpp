#include "ninfer/ops/vision_window.h"
#include "ops/op_tester.h"

#include <numeric>
#include <random>

using namespace ninfer;
using namespace ninfer::test;

int main() {
    if (cuda_unavailable()) { return 77; }
    constexpr int h = 34, w = 54, p = h * w;
    std::vector<int> order(p), inverse(p), indices(p);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(71));
    std::vector<std::uint8_t> rgb(p * 1176);
    std::vector<float> x(p * 1536);
    fill_uniform(x, 15, -2.f, 2.f);
    round_to_bf16(x);
    for (int i = 0; i < p * 1176; ++i) { rgb[i] = std::uint8_t(i * 7 + i / 1176); }
    for (int i = 0; i < p; ++i) { inverse[order[i]] = i; }
    for (int y = 0; y < h; ++y) {
        for (int col = 0; col < w; ++col) {
            indices[4 * (y / 2 * (w / 2) + col / 2) + 2 * (y % 2) + col % 2] = inverse[y * w + col];
        }
    }
    auto d = to_device(rgb), o = to_device(order), di = to_device(indices), dx = to_device_bf16(x);
    DeviceBuffer output(p * 1536 * 2);
    Tensor patches(d.p, DType::U8, {1176, p}), perm(o.p, DType::I32, {p}),
        out(output.p, DType::BF16, {1176, p});
    ops::vision_window_gather(patches, perm, out, nullptr);
    auto gathered = from_device_bf16(output, p * 1176);
    for (int i = 0; i < p * 1176; ++i) {
        const auto v = rgb[order[i / 1176] * 1176 + i % 1176];
        if (gathered[i] != bf16_to_f32(f32_to_bf16(float(double(v) / 127.5 - 1.)))) { return 1; }
    }
    Tensor window(dx.p, DType::BF16, {1536, p}), map(di.p, DType::I32, {4, p / 4}),
        merged(output.p, DType::BF16, {6144, p / 4});
    ops::vision_window_shuffle(window, map, merged, nullptr);
    auto shuffled = from_device_bf16(output, p * 1536);
    for (int i = 0; i < p * 1536; ++i) {
        const int row = i / 6144, channel = (i % 6144) / 4;
        const int y = row / (w / 2) * 2 + i % 4 / 2, col = row % (w / 2) * 2 + i % 2;
        if (shuffled[i] != x[inverse[y * w + col] * 1536 + channel]) { return 1; }
    }
    return 0;
}
