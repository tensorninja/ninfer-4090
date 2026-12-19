#include "ninfer/ops/linear.h"
#include "ops/direct_bf16_weight.h"
using namespace ninfer;
using namespace ninfer::test;

namespace {
// Tile three distinct inputs across a full image. Evaluate each unique dot product
// once in FP64; verify every output, including columns of the last partial tile.
int run(int n, int k, int tokens, bool biased) {
    direct_bf16_weight::DeviceWeight weight(direct_bf16_weight::make_patterned(n, k, 71));
    std::vector<float> three(3 * k), bias(n), input(size_t(tokens) * k);
    fill_uniform(three, 111, -1.f, 1.f);
    fill_uniform(bias, 512, -.3f, .3f);
    round_to_bf16(three);
    round_to_bf16(bias);
    for (int t = 0; t < tokens; t++)
        std::copy_n(three.data() + t % 3 * k, k, input.data() + size_t(t) * k);
    auto x = to_device_bf16(input), b = to_device_bf16(bias);
    DeviceBuffer y(size_t(n) * tokens * 2);
    Tensor xt(x.p, DType::BF16, {k, tokens}), bt(b.p, DType::BF16, {n}),
        yt(y.p, DType::BF16, {n, tokens});
    if (biased)
        ops::linear_bias(xt, weight.view(), bt, yt, nullptr);
    else
        ops::linear(xt, weight.view(), yt, nullptr);
    std::vector<double> pattern(3 * n), expected(size_t(n) * tokens);
    for (int t = 0; t < 3; t++)
        for (int row = 0; row < n; row++)
            pattern[t * n + row] =
                direct_bf16_weight::dot_fp64(weight.host, row, std::span(three).subspan(t * k, k)) +
                (biased ? bias[row] : 0.f);
    for (int t = 0; t < tokens; t++)
        std::copy_n(pattern.data() + t % 3 * n, n, expected.data() + size_t(t) * n);
    auto label = std::string(biased ? "linear_bias" : "linear") + " N=" + std::to_string(n) +
                 " K=" + std::to_string(k) + " T=" + std::to_string(tokens);
    constexpr ReductionCriterion a16{1.0 / 256, 1.0 / 256, 2.0 / 256};
    return verify_reduction(label.c_str(), from_device_bf16(y, expected.size()), expected, a16);
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int fail = 0;
    fail += run(1536, 1176, 1836, false);
    fail += run(4096, 6144, 459, false);
    fail += run(6656, 4096, 459, false);
    fail += run(1024, 1200, 768, false);
    fail += run(1024, 1024, 769, true);
    fail += run(4096, 1024, 3073, true);
    fail += run(1024, 4096, 769, true);
    fail += run(4096, 4096, 192, false);
    fail += run(2304, 4096, 768, false);
    return fail != 0;
}
