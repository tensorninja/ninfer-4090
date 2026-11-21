#include "ninfer/ops/attn_input_proj.h"
#include "ops/direct_bf16_weight.h"

#include <array>
#include <bit>

namespace {
using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

int check(int jobs, int k, int n, bool distinct, bool draft = false) {
    const bool fp32   = n == 201024 && !draft;
    const int streams = distinct ? 3 : 1;
    constexpr int group_rows[]{3072, 1024, 1024, 384, 3072, 24, 32, 32};
    constexpr int stream_id[]{0, 1, 2, 0, 0, 0, 1, 2};
    std::vector<DeviceWeight> weights;
    std::array<std::vector<std::uint32_t>, 8> single[3];
    std::array<std::vector<double>, 8> oracle[3];
    std::vector<std::uint16_t> cols[3][3];
    for (int s = 0; s < streams; ++s)
        for (int c = 0; c < 3; ++c) {
            std::mt19937 rng(7451 + s * 3 + c);
            for (int i = 0; i < k; ++i) {
                // Vary exponents as well as signs; integer-only dot products can hide
                // a change in floating-point reduction association.
                cols[s][c].push_back((rng() & 0x807fU) | ((115 + rng() % 16) << 7));
            }
        }
    for (int j = 0; j < jobs; ++j)
        weights.emplace_back(make_patterned(jobs == 1 ? n : group_rows[j], k, 412 + j));
    int failures = 0;
    auto run     = [&](int seq, int t, int shift, bool baseline) {
        std::vector<DeviceBuffer> xs;
        std::vector<Tensor> inputs, outs;
        std::vector<GuardedDeviceBuffer> ys;
        for (int s = 0; s < streams; ++s) {
            std::vector<std::uint16_t> data(static_cast<std::size_t>(seq) * k);
            for (int i = 0; i < seq; ++i)
                std::copy_n(cols[s][(shift + i) % 3].data(), k,
                                data.data() + static_cast<std::size_t>(i) * k);
            xs.emplace_back(to_device(data));
            inputs.emplace_back(static_cast<std::uint16_t*>(xs.back().p) + (seq - t) * k,
                                    DType::BF16, std::initializer_list<int>{k, t});
        }
        for (auto& w : weights) {
            ys.emplace_back(static_cast<std::size_t>(w.host.n) * t * (fp32 ? 4 : 2));
            ys.back().fill(0xff);
            outs.emplace_back(ys.back().data(), fp32 ? DType::FP32 : DType::BF16,
                                  std::initializer_list<int>{w.host.n, t});
        }
        std::vector<Weight> ws;
        for (auto& w : weights) ws.push_back(w.view());
        auto p = [&](int j) -> ops::AttnProjection { return {ws[j], outs[j]}; };
        if (jobs == 6)
            ops::attn_input_proj(inputs[0], inputs[distinct ? 1 : 0], inputs[distinct ? 2 : 0],
                                     p(0), p(1), p(2), p(3), p(4), p(5), nullptr);
        else if (jobs == 8)
            ops::attn_input_proj(inputs[0], inputs[1], inputs[2], p(0), p(1), p(2), p(3), p(4),
                                     p(5), p(6), p(7), nullptr);
        else if (fp32)
            ops::linear_fp32(inputs[0], ws[0], outs[0], nullptr);
        else
            ops::linear(inputs[0], ws[0], outs[0], nullptr);
        cuda_synchronize();
        for (int j = 0; j < jobs; ++j) {
            failures += ys[j].verify_guards("projection output");
            int rows = ws[j].n;
            for (int c = 0; c < t; ++c) {
                int which     = (seq - t + c + shift) % 3;
                auto& refbits = single[which][j];
                std::vector<std::uint32_t> bits;
                if (fp32)
                    bits = from_device<std::uint32_t>(static_cast<float*>(ys[j].data()) +
                                                              static_cast<std::size_t>(rows) * c,
                                                          rows);
                else {
                    auto b = from_device<std::uint16_t>(static_cast<std::uint16_t*>(ys[j].data()) +
                                                                static_cast<std::size_t>(rows) * c,
                                                            rows);
                    bits.assign(b.begin(), b.end());
                }
                if (!baseline) {
                    if (bits != refbits)
                        throw std::runtime_error(
                            "call invariance failure: rows=" + std::to_string(rows) +
                            " T=" + std::to_string(t) + " column=" + std::to_string(c));
                    // Three distinct represented columns are permuted throughout the call.
                    // Check each against FP64 directly as well as checking every stored bit.
                    if (c >= 3) continue;
                } else {
                    refbits = bits;
                    std::vector<float> act;
                    for (auto b : cols[distinct ? stream_id[j] : 0][which])
                        act.push_back(bf16_to_f32(b));
                    oracle[which][j].resize(rows);
                    for (int r = 0; r < rows; ++r)
                        oracle[which][j][r] = dot_fp64(weights[j].host, r, act);
                }
                std::vector<double> actual(rows);
                for (int r = 0; r < rows; ++r) {
                    actual[r] = fp32 ? std::bit_cast<float>(bits[r]) : bf16_to_f32(bits[r]);
                }
                failures += verify_reduction(
                    "dense rows=" + std::to_string(rows) + " T=" + std::to_string(t), actual,
                    oracle[which][j],
                    fp32 ? ReductionCriterion{3e-6, 1e-6, 5e-6}
                             : ReductionCriterion{1. / 256, 1. / 256, 2. / 256});
            }
        }
    };
    for (int c = 0; c < 3; ++c) run(1, 1, c, true);
    if (draft) {
        for (int t : {7, 8, 21, 24, 65}) run(t, t, 1, false);
    } else {
        for (int t : {2, 3, 8, 17, 64, 257, 4096}) run(t, fp32 && t == 4096 ? 1 : t, 1, false);
    }
    return failures;
}
} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) return 77;
    try {
        int failures = check(6, 2304, 0, false);
        failures += check(6, 2304, 0, true);
        failures += check(8, 2304, 0, true);
        failures += check(1, 3072, 2304, false);
        failures += check(1, 2304, 32, false);
        failures += check(1, 2304, 201024, false);
        for (int n : {3072, 1024, 9216, 201024}) failures += check(1, 2304, n, false, true);
        failures += check(1, 9216, 2304, false, true);
        if (!failures) std::cout << "OK: FP64 oracle and exact column invariance\n";
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
