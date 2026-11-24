#include "ninfer/ops/candidate_path.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kK    = ops::kCandidatePathTopK;
constexpr std::int32_t kRank = ops::kCandidatePathRank;

std::vector<float> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

// Exact oracle: a stable descending sort over [0, domain) with ascending-row tie order.
int run_top_k(std::int32_t rows, std::int32_t domain, std::int32_t columns, std::int32_t stride,
              bool coarse, std::uint32_t seed) {
    const std::string label = "top_k_logits R=" + std::to_string(rows) +
                              " domain=" + std::to_string(domain) +
                              " C=" + std::to_string(columns) +
                              " stride=" + std::to_string(stride) + (coarse ? " ties" : "");
    // Coarse values put many equal logits in every column, so tie order is exercised; the rows
    // past `domain` carry the largest values so a domain leak is visible.
    std::vector<float> logits = random_bf16(static_cast<std::size_t>(stride) * columns, seed,
                                            coarse ? -2.0F : -30.0F, coarse ? 2.0F : 30.0F);
    if (coarse) {
        for (auto& v : logits) v = std::round(v * 4.0F) / 4.0F;
    }
    for (std::int32_t c = 0; c < columns; ++c) {
        for (std::int32_t r = domain; r < rows; ++r) {
            logits[static_cast<std::size_t>(c) * stride + r] = 1000.0F;
        }
    }
    std::vector<float> want_value(static_cast<std::size_t>(kK) * columns);
    std::vector<int> want_index(want_value.size());
    std::vector<int> order(domain);
    for (std::int32_t c = 0; c < columns; ++c) {
        const float* col = logits.data() + static_cast<std::size_t>(c) * stride;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kK, order.end(), [&](int a, int b) {
            return col[a] > col[b] || (col[a] == col[b] && a < b);
        });
        for (std::int32_t k = 0; k < kK; ++k) {
            want_index[static_cast<std::size_t>(c) * kK + k] = order[k];
            want_value[static_cast<std::size_t>(c) * kK + k] = col[order[k]];
        }
    }

    DeviceBuffer d_logits = to_device_bf16(logits);
    GuardedDeviceBuffer d_values(want_value.size() * 4);
    GuardedDeviceBuffer d_indices(want_index.size() * 4);
    Tensor view(d_logits.p, DType::BF16, {stride, columns});
    view = view.slice(0, 0, rows);
    Tensor values(d_values.data(), DType::FP32, {kK, columns});
    Tensor indices(d_indices.data(), DType::I32, {kK, columns});
    WorkspaceArena workspace(ops::top_k_logits_workspace_capacity_bytes(columns));
    ops::top_k_logits(view, domain, values, indices, workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " indices").c_str(),
                                from_device<int>(d_indices.data(), want_index.size()), want_index);
    failures += verify_exact((label + " values").c_str(),
                             from_device<float>(d_values.data(), want_value.size()), want_value);
    failures += d_values.verify_guards(label + " values");
    failures += d_indices.verify_guards(label + " indices");
    return failures;
}

// The oracle evaluates h and every score in FP64 along the production path: at every position the
// selected candidate must be maximal within `tolerance`, and the next predecessor is the selected
// candidate. FP32 accumulation over 5120 and 256 products stays far inside the tolerance.
int run_select(std::int32_t H, std::int32_t V, std::int32_t P, std::int32_t B, std::uint32_t seed) {
    const std::string label = "candidate_path_select H=" + std::to_string(H) +
                              " V=" + std::to_string(V) + " P=" + std::to_string(P) +
                              " B=" + std::to_string(B);
    const std::int32_t columns = P * B;
    const std::vector<float> hidden =
        random_bf16(static_cast<std::size_t>(H) * columns, seed, -2.0F, 2.0F);
    const std::vector<float> weight =
        random_bf16(static_cast<std::size_t>(kRank) * H, seed + 1, -0.03F, 0.03F);
    const std::vector<float> pred =
        random_bf16(static_cast<std::size_t>(V) * kRank, seed + 2, -0.5F, 0.5F);
    const std::vector<float> succ =
        random_bf16(static_cast<std::size_t>(V) * kRank, seed + 3, -0.5F, 0.5F);
    std::vector<float> values(static_cast<std::size_t>(kK) * columns);
    fill_uniform(values, seed + 4, -1.0F, 1.0F);
    round_to_bf16(values);
    std::vector<int> indices(values.size());
    {
        std::vector<float> u(values.size());
        fill_uniform(u, seed + 5, 0.0F, 1.0F);
        for (std::size_t i = 0; i < u.size(); ++i) {
            indices[i] = std::min(V - 1, static_cast<int>(u[i] * static_cast<float>(V)));
        }
    }
    std::vector<int> anchors(B);
    for (std::int32_t b = 0; b < B; ++b) anchors[b] = (V - 1) - 977 * b;

    DeviceBuffer d_hidden  = to_device_bf16(hidden);
    DeviceBuffer d_weight  = to_device_bf16(weight);
    DeviceBuffer d_pred    = to_device_bf16(pred);
    DeviceBuffer d_succ    = to_device_bf16(succ);
    DeviceBuffer d_values  = to_device_f32(values);
    DeviceBuffer d_indices = to_device_i32(indices);
    DeviceBuffer d_anchors = to_device_i32(anchors);
    GuardedDeviceBuffer d_path(static_cast<std::size_t>(columns) * 4);
    const Tensor hidden_t(d_hidden.p, DType::BF16, {H, columns});
    const Tensor weight_t(d_weight.p, DType::BF16, {H, kRank});
    const Tensor values_t(d_values.p, DType::FP32, {kK, columns});
    const Tensor indices_t(d_indices.p, DType::I32, {kK, columns});
    const Tensor anchors_t(d_anchors.p, DType::I32, {B});
    const Tensor pred_t(d_pred.p, DType::BF16, {kRank, V});
    const Tensor succ_t(d_succ.p, DType::BF16, {kRank, V});
    Tensor path_t(d_path.data(), DType::I32, {P, B});
    WorkspaceArena workspace(ops::candidate_path_select_workspace_capacity_bytes(columns));
    ops::candidate_path_select(hidden_t, weight_t, values_t, indices_t, anchors_t, pred_t, succ_t,
                               path_t, workspace, nullptr);
    cuda_synchronize();
    const std::vector<int> path = from_device<int>(d_path.data(), columns);

    constexpr double tolerance = 1.0e-3;
    int failures               = 0;
    int exact                  = 0;
    for (std::int32_t b = 0; b < B; ++b) {
        int previous = anchors[b];
        for (std::int32_t p = 0; p < P; ++p) {
            const std::int32_t j = p + P * b;
            std::vector<double> h(kRank, 0.0);
            for (std::int32_t r = 0; r < kRank; ++r) {
                for (std::int32_t c = 0; c < H; ++c) {
                    h[r] += static_cast<double>(weight[static_cast<std::size_t>(r) * H + c]) *
                            hidden[static_cast<std::size_t>(j) * H + c];
                }
            }
            double best       = -INFINITY;
            int best_k        = 0;
            double chosen     = -INFINITY;
            bool chosen_found = false;
            for (std::int32_t k = 0; k < kK; ++k) {
                const int candidate = indices[static_cast<std::size_t>(j) * kK + k];
                double score        = values[static_cast<std::size_t>(j) * kK + k];
                for (std::int32_t r = 0; r < kRank; ++r) {
                    score +=
                        static_cast<double>(pred[static_cast<std::size_t>(previous) * kRank + r]) *
                        h[r] * succ[static_cast<std::size_t>(candidate) * kRank + r];
                }
                if (score > best) {
                    best   = score;
                    best_k = k;
                }
                if (candidate == path[j]) {
                    chosen       = std::max(chosen, score);
                    chosen_found = true;
                }
            }
            if (!chosen_found || chosen < best - tolerance) {
                std::cerr << label << ": position " << p << " batch " << b << " chose " << path[j]
                          << " score " << chosen << " but the maximum is " << best << '\n';
                ++failures;
            }
            exact += path[j] == indices[static_cast<std::size_t>(j) * kK + best_k];
            previous = path[j];
        }
    }
    failures += d_path.verify_guards(label + " path");
    std::cout << "    " << label << ": " << exact << "/" << columns << " exact argmax\n";
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 8800U;
    // Qwen3.8-27B head: 248320 rows, token domain 248077, seven proposal positions per row.
    for (const std::int32_t B : {1, 3, 8}) {
        failures += run_top_k(248320, 248077, 7 * B, 248320, false, seed++);
        failures += run_top_k(248320, 248077, 7 * B, 248320, true, seed++);
    }
    failures += run_top_k(248320, 248077, 3, 248328, true, seed++);
    failures += run_top_k(600, 512, 2, 640, true, seed++);
    failures += run_top_k(1000, 777, 1, 1000, false, seed++);
    for (const std::int32_t B : {1, 3, 8}) failures += run_select(5120, 248320, 7, B, seed++);
    std::cout << (failures ? "FAIL" : "OK") << " candidate_path\n";
    return failures ? 1 : 0;
}
