// Public-contract qualification for token_logprobs().
//
// The oracle decodes the exact stored logits, evaluates the full-domain log-softmax in FP64 and
// ranks the domain with a complete sort by (value descending, lower id first). It shares no code
// with the device route.
//
// Criteria: ranked ids and every unused or untouched record byte are exact. lp, lse and top_lp
// must lie within kLogprobAbsolute of the FP64 values (the route reduces in FP32 over up to
// 2.5e5 terms whose logsumexp stays below 64); a non-finite value where a finite one is expected
// fails.
#include "ninfer/ops/token_logprobs.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr double kLogprobAbsolute = 1e-4;
constexpr std::uint8_t kUntouched = 0x5a;

enum class Pattern { Random, Levels, LaneStructured, SignedZeros, Peaked, Count };

struct Case {
    std::string label;
    DType dtype;
    std::int32_t physical_rows;
    std::int32_t token_domain;
    std::int32_t column_stride; // elements, >= physical_rows
    std::int32_t columns;
    ops::TokenLogprobRows rows;
    std::vector<std::int32_t> counts; // empty: no row_counts tensor
    std::uint32_t seed;
};

// Column values before storage rounding; the oracle reads the stored values back.
std::vector<float> column_values(Pattern pattern, std::int32_t domain, std::mt19937& rng) {
    std::vector<float> z(static_cast<std::size_t>(domain));
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    switch (pattern) {
    case Pattern::Random:
        for (auto& x : z) { x = -15.0f + 25.0f * unit(rng); }
        for (int i = 0; i < 30; ++i) {
            z[static_cast<std::size_t>(rng() % static_cast<unsigned>(domain))] = 10.0f + 5.0f * unit(rng);
        }
        break;
    case Pattern::Levels: // few distinct values: long runs of exact ties, including at the top
        for (auto& x : z) { x = std::floor(-8.0f + 11.0f * unit(rng) * unit(rng)) * 0.25f; }
        break;
    case Pattern::LaneStructured: // whole lanes outrank others: many candidates per leading lane
        for (std::int32_t v = 0; v < domain; ++v) {
            z[static_cast<std::size_t>(v)] =
                10.0f * static_cast<float>(v % 32) + 0.01f * static_cast<float>((v / 256) % 8);
        }
        break;
    case Pattern::SignedZeros: // the maximum is a tie of +0 and -0
        for (auto& x : z) { x = -20.0f + 19.0f * unit(rng); }
        for (int i = 0; i < 50; ++i) {
            z[static_cast<std::size_t>(rng() % static_cast<unsigned>(domain))] = (i % 2) ? -0.0f : 0.0f;
        }
        break;
    case Pattern::Peaked: // nearly one-hot: tiny probabilities everywhere else
        for (auto& x : z) { x = -10.0f * unit(rng); }
        z[static_cast<std::size_t>(rng() % static_cast<unsigned>(domain))] = 30.0f;
        break;
    case Pattern::Count: break;
    }
    return z;
}

struct Oracle {
    double lse = 0.0;
    std::vector<std::int32_t> order; // complete ranking of the domain
};

Oracle oracle(const std::vector<double>& z) {
    Oracle o;
    const double m = *std::max_element(z.begin(), z.end());
    double sum     = 0.0;
    for (const double x : z) { sum += std::exp(x - m); }
    o.lse = m + std::log(sum);
    o.order.resize(z.size());
    std::iota(o.order.begin(), o.order.end(), 0);
    std::sort(o.order.begin(), o.order.end(), [&](std::int32_t a, std::int32_t b) {
        const double za = z[static_cast<std::size_t>(a)];
        const double zb = z[static_cast<std::size_t>(b)];
        return za > zb || (za == zb && a < b);
    });
    return o;
}

struct ErrorTracker {
    double max_abs = 0.0;
    int failures   = 0;
    void check(const std::string& where, double got, double ref) {
        const double err = std::fabs(got - ref);
        if (!std::isfinite(got) || !(err <= kLogprobAbsolute)) {
            if (failures < 8) {
                std::cerr << where << ": got " << got << " expected " << ref << '\n';
            }
            ++failures;
            return;
        }
        max_abs = std::max(max_abs, err);
    }
};

int run_case(const Case& c) {
    const std::size_t element  = c.dtype == DType::FP32 ? 4 : 2;
    const std::size_t stride   = static_cast<std::size_t>(c.column_stride);
    const std::size_t columns  = static_cast<std::size_t>(c.columns);
    std::mt19937 rng(c.seed);

    // Stored bytes. Padding rows and the stride gap are poisoned; the route must never read them.
    std::vector<std::uint8_t> bytes(stride * columns * element);
    std::vector<std::vector<double>> stored(columns);
    for (std::size_t col = 0; col < columns; ++col) {
        const auto pattern = static_cast<Pattern>((col + c.seed) % static_cast<int>(Pattern::Count));
        const std::vector<float> z = column_values(pattern, c.token_domain, rng);
        stored[col].resize(static_cast<std::size_t>(c.token_domain));
        for (std::size_t v = 0; v < stride; ++v) {
            float value = 0.0f;
            if (v < z.size()) {
                value = z[v];
            } else {
                const float poison[] = {std::numeric_limits<float>::quiet_NaN(), 3.0e38f,
                                        std::numeric_limits<float>::infinity(), 1.0e30f};
                value = poison[v % 4];
            }
            std::uint8_t* dst = bytes.data() + (col * stride + v) * element;
            if (c.dtype == DType::FP32) {
                std::memcpy(dst, &value, 4);
                if (v < z.size()) { stored[col][v] = static_cast<double>(value); }
            } else {
                const std::uint16_t h = f32_to_bf16(value);
                std::memcpy(dst, &h, 2);
                if (v < z.size()) { stored[col][v] = static_cast<double>(bf16_to_f32(h)); }
            }
        }
    }

    std::vector<Oracle> expected(columns);
    std::vector<std::int32_t> tokens(columns);
    for (std::size_t col = 0; col < columns; ++col) {
        expected[col] = oracle(stored[col]);
        const auto& order = expected[col].order;
        switch (col % 4) {
        case 0: tokens[col] = static_cast<std::int32_t>(rng() % static_cast<unsigned>(c.token_domain)); break;
        case 1: tokens[col] = order[0]; break;
        case 2: tokens[col] = c.token_domain - 1; break;
        default: tokens[col] = order[std::min<std::size_t>(25, order.size() - 1)]; break; // outside top-20
        }
    }

    DeviceBuffer device_logits = to_device(bytes);
    DeviceBuffer device_tokens = to_device(tokens);
    DeviceBuffer device_counts = to_device(c.counts.empty() ? std::vector<std::int32_t>{0} : c.counts);
    GuardedDeviceBuffer device_out(columns * sizeof(ops::LogprobRecord));
    device_out.fill(kUntouched);

    Tensor logits(device_logits.p, c.dtype, {c.column_stride, c.columns});
    logits.ne[0] = c.physical_rows;
    Tensor token_tensor(device_tokens.p, DType::I32, {c.columns});
    Tensor count_tensor(device_counts.p, DType::I32,
                        {std::max<std::int32_t>(1, static_cast<std::int32_t>(c.counts.size()))});
    const std::size_t workspace_bytes =
        ops::token_logprobs_workspace_capacity_bytes(c.token_domain, c.columns, c.columns);
    WorkspaceArena workspace(workspace_bytes);
    ops::token_logprobs(logits, token_tensor, c.counts.empty() ? nullptr : &count_tensor,
                        c.token_domain, c.rows, static_cast<ops::LogprobRecord*>(device_out.data()),
                        workspace, nullptr);
    cuda_synchronize();

    std::vector<ops::LogprobRecord> got(columns);
    device_out.copy_to_host(got.data(), columns * sizeof(ops::LogprobRecord));
    int failures = device_out.verify_guards(c.label.c_str());
    failures += verify_exact((c.label + " read-only logits").c_str(),
                             from_device<std::uint8_t>(device_logits, bytes.size()), bytes);

    ErrorTracker errors;
    int scored = 0;
    for (std::size_t col = 0; col < columns; ++col) {
        const int row = static_cast<int>(col) / c.rows.cols_per_row;
        const int j   = static_cast<int>(col) % c.rows.cols_per_row;
        const bool is_scored = ((c.rows.enabled >> row) & 1u) != 0u &&
                               (c.counts.empty() || j < c.counts[static_cast<std::size_t>(row)]);
        const std::string where = c.label + " col " + std::to_string(col);
        if (!is_scored) {
            std::vector<std::uint8_t> raw(sizeof(ops::LogprobRecord));
            std::memcpy(raw.data(), &got[col], raw.size());
            if (!std::all_of(raw.begin(), raw.end(), [](std::uint8_t b) { return b == kUntouched; })) {
                std::cerr << where << ": unscored record was written\n";
                ++failures;
            }
            continue;
        }
        ++scored;
        const Oracle& o = expected[col];
        const auto& z   = stored[col];
        errors.check(where + " lse", got[col].lse, o.lse);
        errors.check(where + " lp", got[col].lp,
                     z[static_cast<std::size_t>(tokens[col])] - o.lse);
        const int n    = c.rows.top_n[row];
        const int used = std::min(n, c.token_domain);
        for (int r = 0; r < ops::kTokenLogprobsMaxTop; ++r) {
            const auto& rec = got[col];
            if (r < used) {
                const std::int32_t id = o.order[static_cast<std::size_t>(r)];
                if (rec.top_id[r] != id) {
                    std::cerr << where << " rank " << r << ": id " << rec.top_id[r]
                              << " expected " << id << '\n';
                    ++failures;
                    break;
                }
                errors.check(where + " top_lp", rec.top_lp[r], z[static_cast<std::size_t>(id)] - o.lse);
            } else if (rec.top_id[r] != -1 || !(std::isinf(rec.top_lp[r]) && rec.top_lp[r] < 0)) {
                std::cerr << where << " rank " << r << ": unused slot not (-1,-inf)\n";
                ++failures;
                break;
            }
        }
    }
    failures += errors.failures;
    std::printf("    %-52s scored=%d/%zu max_abs=%.3g %s\n", c.label.c_str(), scored, columns,
                errors.max_abs, failures == 0 ? "ok" : "FAIL");
    return failures;
}

ops::TokenLogprobRows rows_of(std::initializer_list<std::int32_t> top_n, std::uint32_t enabled,
                              std::int32_t cols_per_row) {
    ops::TokenLogprobRows r;
    int b = 0;
    for (const std::int32_t n : top_n) { r.top_n[b++] = n; }
    r.enabled      = enabled;
    r.cols_per_row = cols_per_row;
    return r;
}

int workspace_contract() {
    int failures = 0;
    const auto throws = [](auto&& call) {
        try {
            (void)call();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    if (!throws([] { return ops::token_logprobs_workspace_capacity_bytes(0, 1, 1); }) ||
        !throws([] { return ops::token_logprobs_workspace_capacity_bytes(417793, 1, 1); }) ||
        !throws([] { return ops::token_logprobs_workspace_capacity_bytes(1000, 1, 65); }) ||
        !throws([] { return ops::token_logprobs_workspace_capacity_bytes(1000, 4, 3); })) {
        std::cerr << "token_logprobs workspace accepted an invalid profile\n";
        ++failures;
    }
    if (ops::token_logprobs_workspace_capacity_bytes(248077, 1, 64) !=
        ops::token_logprobs_workspace_capacity_bytes(248077, 64, 64)) {
        std::cerr << "token_logprobs workspace interval is not its high-water mark\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (insufficient_cuda_memory(256ULL << 20)) { return 77; }

    constexpr std::int32_t kQwenRows = 248320, kQwenDomain = 248077;
    constexpr std::int32_t kInklingRows = 201024, kInklingDomain = 200058;
    const std::vector<Case> cases = {
        {"qwen bf16 C=1 top20", DType::BF16, kQwenRows, kQwenDomain, kQwenRows, 1,
         rows_of({20}, 0x1u, 1), {}, 11},
        {"qwen bf16 C=4 MTP row, counts skip", DType::BF16, kQwenRows, kQwenDomain, kQwenRows, 4,
         rows_of({20}, 0x1u, 4), {2}, 12},
        {"qwen bf16 C=8 mixed rows", DType::BF16, kQwenRows, kQwenDomain, kQwenRows, 8,
         rows_of({0, 1, 5, 20, 20, 3, 0, 7}, 0xfbu, 1), {}, 13},
        {"qwen bf16 C=64 8x8 top20 strided", DType::BF16, kQwenRows, kQwenDomain, kQwenRows + 40,
         64, rows_of({20, 20, 20, 20, 20, 20, 20, 20}, 0xffu, 8), {}, 14},
        {"inkling fp32 C=1 top0", DType::FP32, kInklingRows, kInklingDomain, kInklingRows, 1,
         rows_of({0}, 0x1u, 1), {}, 21},
        {"inkling fp32 C=8 mixed rows", DType::FP32, kInklingRows, kInklingDomain, kInklingRows, 8,
         rows_of({20, 0, 2, 20, 9, 20, 1, 13}, 0xdfu, 1), {}, 22},
        {"inkling fp32 C=64 DSpark counts, strided", DType::FP32, kInklingRows, kInklingDomain,
         kInklingRows + 32, 64, rows_of({20, 0, 3, 20, 7, 20, 1, 15}, 0xffu, 8),
         {8, 1, 3, 0, 8, 5, 2, 7}, 23},
        {"inkling fp32 C=4 top20", DType::FP32, kInklingRows, kInklingDomain, kInklingRows, 4,
         rows_of({20, 20, 20, 20}, 0xfu, 1), {}, 24},
        {"small domain 13 of 64 top20", DType::BF16, 64, 13, 64, 2, rows_of({20, 5}, 0x3u, 1), {},
         31},
    };

    int failures = workspace_contract();
    for (const Case& c : cases) { failures += run_case(c); }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " token_logprobs public contract\n";
    return failures == 0 ? 0 : 1;
}
