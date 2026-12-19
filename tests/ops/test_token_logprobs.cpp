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
//
// Sampler mode has its own FP64 oracle of the documented sampler distribution: the K leading
// candidates of the same ranking, weights exp((z_r - z_0) / T), the min_p and top_p cuts over
// the pre-truncation weight sum, and renormalization over the kept support. The kept support is
// exact, except that a cut whose FP64 margin is within kBoundaryRelative of its threshold may
// land one rank either way (the route decides it in FP32); the probabilities must then match the
// support the route kept. A token outside the support scores -inf, and so may a token whose FP64
// log probability is below kUnderflowLog, where the FP32 weight underflows. As supplementary
// evidence, some scored tokens are drawn by ops::sample() itself and must score finitely.
#include "ninfer/ops/sampling.h"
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

constexpr double kLogprobAbsolute  = 1e-4;
constexpr double kBoundaryRelative = 1e-5;
constexpr double kUnderflowLog     = -80.0;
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

// The sampler distribution of one column under the documented formula, over the oracle ranking.
struct SamplerOracle {
    std::vector<double> weight; // w_r for the K candidates
    std::int32_t support = 0;   // kept ranks
    bool ambiguous       = false;
};

SamplerOracle sampler_oracle(const std::vector<double>& z, const Oracle& o,
                             const ops::TokenLogprobSampler& s, ops::SamplerCandidates bound) {
    SamplerOracle out;
    const auto domain = static_cast<std::int32_t>(z.size());
    if (s.temperature <= 0.0f) {
        out.weight  = {1.0};
        out.support = 1;
        return out;
    }
    const auto k_max     = static_cast<std::int32_t>(bound);
    const std::int32_t k = std::min(s.top_k > 0 && s.top_k < k_max ? s.top_k : k_max, domain);
    const double t       = static_cast<double>(s.temperature);
    const double top     = z[static_cast<std::size_t>(o.order[0])];
    double total         = 0.0;
    for (std::int32_t r = 0; r < k; ++r) {
        out.weight.push_back(std::exp(
            (z[static_cast<std::size_t>(o.order[static_cast<std::size_t>(r)])] - top) / t));
        total += out.weight.back();
    }
    const auto near = [](double a, double b) {
        return std::fabs(a - b) <= kBoundaryRelative * std::max(std::fabs(b), 1e-30);
    };
    const double min_p  = static_cast<double>(s.min_p);
    const double target = static_cast<double>(s.top_p) * total;
    double cumulative   = 0.0;
    for (std::int32_t r = 0; r < k; ++r) {
        const double w = out.weight[static_cast<std::size_t>(r)];
        if (min_p > 0.0) {
            if (near(w, min_p)) { out.ambiguous = true; }
            if (w < min_p) { break; }
        }
        cumulative += w;
        out.support = r + 1;
        if (s.top_p < 1.0f) {
            if (near(cumulative, target)) { out.ambiguous = true; }
            if (cumulative >= target) { break; }
        }
    }
    out.support = std::max(out.support, 1);
    return out;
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

// Checks one sampler-mode record against the oracle distribution truncated to `support` ranks.
// Returns the number of mismatches without reporting them.
int sampler_mismatches(const ops::LogprobRecord& rec, const Oracle& o, const SamplerOracle& so,
                       std::int32_t support, std::int32_t token, int n, double& max_abs) {
    if (support < 1 || support > static_cast<std::int32_t>(so.weight.size())) { return 1; }
    double mass = 0.0;
    for (std::int32_t r = 0; r < support; ++r) { mass += so.weight[static_cast<std::size_t>(r)]; }
    const auto log_mu = [&](std::int32_t rank) {
        return std::log(so.weight[static_cast<std::size_t>(rank)] / mass);
    };
    const auto matches = [&](double got, double ref) {
        if (ref < kUnderflowLog && std::isinf(got) && got < 0) { return true; }
        if (!std::isfinite(got) || !(std::fabs(got - ref) <= kLogprobAbsolute)) { return false; }
        max_abs = std::max(max_abs, std::fabs(got - ref));
        return true;
    };
    int mismatches          = 0;
    std::int32_t token_rank = -1;
    for (std::int32_t r = 0; r < support; ++r) {
        if (o.order[static_cast<std::size_t>(r)] == token) { token_rank = r; }
    }
    if (token_rank < 0) {
        mismatches += (std::isinf(rec.lp) && rec.lp < 0) ? 0 : 1;
    } else if (!matches(rec.lp, log_mu(token_rank))) {
        ++mismatches;
    }
    for (int r = 0; r < ops::kTokenLogprobsMaxTop; ++r) {
        if (r < std::min(n, support)) {
            if (rec.top_id[r] != o.order[static_cast<std::size_t>(r)] ||
                !matches(rec.top_lp[r], log_mu(r))) {
                ++mismatches;
            }
        } else if (rec.top_id[r] != -1 || !(std::isinf(rec.top_lp[r]) && rec.top_lp[r] < 0)) {
            ++mismatches;
        }
    }
    return mismatches;
}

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
    Tensor logits(device_logits.p, c.dtype, {c.column_stride, c.columns});
    logits.ne[0] = c.physical_rows;

    // Sampler rows draw every fourth token with ops::sample() under the row's own parameters
    // (contiguous logits only, as sample() requires).
    std::vector<std::uint8_t> drawn(columns, 0);
    if (c.rows.sampler != 0u && c.column_stride == c.physical_rows) {
        std::vector<ops::SamplingConfig> configs(columns);
        std::vector<std::int32_t> positions(columns);
        for (std::size_t col = 0; col < columns; ++col) {
            const auto& p  = c.rows.sampling[static_cast<int>(col) / c.rows.cols_per_row];
            configs[col]   = {.temperature = p.temperature,
                              .top_k       = p.top_k,
                              .top_p       = p.top_p,
                              .min_p       = p.min_p,
                              .seed        = c.seed};
            positions[col] = static_cast<std::int32_t>(col) * 7 + 3;
        }
        DeviceBuffer device_configs   = to_device(configs);
        DeviceBuffer device_positions = to_device(positions);
        DeviceBuffer device_sampled(columns * sizeof(std::int32_t));
        Tensor sampled(device_sampled.p, DType::I32, {c.columns});
        Tensor position_tensor(device_positions.p, DType::I32, {c.columns});
        WorkspaceArena sample_work(
            std::max<std::size_t>(1, ops::sampling_workspace_capacity_bytes(
                                         c.token_domain, c.columns, c.columns, c.rows.candidates)));
        ops::sample(logits, sampled, c.token_domain, c.rows.candidates,
                    static_cast<const ops::SamplingConfig*>(device_configs.p), position_tensor,
                    ops::kSamplePurposeDecode, sample_work, nullptr);
        cuda_synchronize();
        const auto draws = from_device<std::int32_t>(device_sampled, columns);
        for (std::size_t col = 0; col < columns; ++col) {
            const int row = static_cast<int>(col) / c.rows.cols_per_row;
            if (((c.rows.sampler >> row) & 1u) != 0u && col % 4 == 0) {
                tokens[col] = draws[col];
                drawn[col]  = 1;
            }
        }
    }

    DeviceBuffer device_tokens = to_device(tokens);
    DeviceBuffer device_counts = to_device(c.counts.empty() ? std::vector<std::int32_t>{0} : c.counts);
    GuardedDeviceBuffer device_out(columns * sizeof(ops::LogprobRecord));
    device_out.fill(kUntouched);

    Tensor token_tensor(device_tokens.p, DType::I32, {c.columns});
    Tensor count_tensor(device_counts.p, DType::I32,
                        {std::max<std::int32_t>(1, static_cast<std::int32_t>(c.counts.size()))});
    const std::size_t workspace_bytes = ops::token_logprobs_workspace_capacity_bytes(
        c.token_domain, c.columns, c.columns, c.rows.candidates);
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
        if (((c.rows.sampler >> row) & 1u) != 0u) {
            const SamplerOracle so = sampler_oracle(z, o, c.rows.sampling[row], c.rows.candidates);
            const int n            = c.rows.top_n[row];
            double max_abs         = 0.0;
            int mismatches =
                sampler_mismatches(got[col], o, so, so.support, tokens[col], n, max_abs);
            if (mismatches != 0 && so.ambiguous) {
                for (const std::int32_t alt : {so.support - 1, so.support + 1}) {
                    double alt_abs = 0.0;
                    if (sampler_mismatches(got[col], o, so, alt, tokens[col], n, alt_abs) == 0) {
                        mismatches = 0;
                        max_abs    = alt_abs;
                        break;
                    }
                }
            }
            if (drawn[col] != 0 && !std::isfinite(got[col].lp)) {
                std::cerr << where << ": sample() drew token " << tokens[col]
                          << " outside the scored support\n";
                ++failures;
            }
            if (mismatches != 0) {
                std::cerr << where << ": sampler-mode record disagrees with the oracle (support "
                          << so.support << ", token " << tokens[col] << ", lp " << got[col].lp
                          << ")\n";
                ++failures;
            }
            errors.max_abs = std::max(errors.max_abs, max_abs);
            continue;
        }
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

ops::TokenLogprobRows top64(ops::TokenLogprobRows rows) {
    rows.candidates = ops::SamplerCandidates::Top64;
    return rows;
}

ops::TokenLogprobRows sampler_rows(ops::TokenLogprobRows rows, std::uint32_t sampler,
                                   std::initializer_list<ops::TokenLogprobSampler> params) {
    int b = 0;
    for (const auto& p : params) { rows.sampling[b++] = p; }
    rows.sampler = sampler;
    return rows;
}

// The RL configuration (T=1, no filters), the presets the families ship, greedy, and cuts that
// trim the candidates to a few ranks.
const std::initializer_list<ops::TokenLogprobSampler> kSamplerParams = {
    {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 0.7f, .top_k = 20, .top_p = 0.95f, .min_p = 0.0f},
    {.temperature = 1.0f, .top_k = 5, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 0.6f, .top_k = 0, .top_p = 0.8f, .min_p = 0.05f},
    {.temperature = 0.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 1.3f, .top_k = 1, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 1.0f, .top_k = 50, .top_p = 0.5f, .min_p = 0.0f},
    {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.2f},
};

// Muse Glimmer's preset (T=1, top_k=64, top_p=0.95), the bound reached by top_k=0 and by a
// larger top_k, and cuts inside the 21..64 ranks.
const std::initializer_list<ops::TokenLogprobSampler> kTop64Params = {
    {.temperature = 1.0f, .top_k = 64, .top_p = 0.95f, .min_p = 0.0f},
    {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 1.0f, .top_k = 40, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 0.6f, .top_k = 0, .top_p = 0.8f, .min_p = 0.01f},
    {.temperature = 0.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 1.3f, .top_k = 1, .top_p = 1.0f, .min_p = 0.0f},
    {.temperature = 2.0f, .top_k = 200, .top_p = 0.5f, .min_p = 0.0f},
    {.temperature = 1.0f, .top_k = 7, .top_p = 1.0f, .min_p = 0.2f},
};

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
    const auto top64 = ops::SamplerCandidates::Top64;
    if (!throws(
            [&] { return ops::token_logprobs_workspace_capacity_bytes(262145, 1, 1, top64); }) ||
        ops::token_logprobs_workspace_capacity_bytes(1000, 1, 8, ops::SamplerCandidates::Top20) !=
            ops::token_logprobs_workspace_capacity_bytes(1000, 1, 8)) {
        std::cerr << "token_logprobs top-64 workspace profile is wrong\n";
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
    constexpr std::int32_t kMuseRows = 202048, kMuseDomain = 202048;
    const std::vector<Case> cases = {
        {"qwen bf16 C=1 top20",
         DType::BF16,
         kQwenRows,
         kQwenDomain,
         kQwenRows,
         1,
         rows_of({20}, 0x1u, 1),
         {},
         11},
        {"qwen bf16 C=4 MTP row, counts skip",
         DType::BF16,
         kQwenRows,
         kQwenDomain,
         kQwenRows,
         4,
         rows_of({20}, 0x1u, 4),
         {2},
         12},
        {"qwen bf16 C=8 mixed rows",
         DType::BF16,
         kQwenRows,
         kQwenDomain,
         kQwenRows,
         8,
         rows_of({0, 1, 5, 20, 20, 3, 0, 7}, 0xfbu, 1),
         {},
         13},
        {"qwen bf16 C=64 8x8 top20 strided",
         DType::BF16,
         kQwenRows,
         kQwenDomain,
         kQwenRows + 40,
         64,
         rows_of({20, 20, 20, 20, 20, 20, 20, 20}, 0xffu, 8),
         {},
         14},
        {"inkling fp32 C=1 top0",
         DType::FP32,
         kInklingRows,
         kInklingDomain,
         kInklingRows,
         1,
         rows_of({0}, 0x1u, 1),
         {},
         21},
        {"inkling fp32 C=8 mixed rows",
         DType::FP32,
         kInklingRows,
         kInklingDomain,
         kInklingRows,
         8,
         rows_of({20, 0, 2, 20, 9, 20, 1, 13}, 0xdfu, 1),
         {},
         22},
        {"inkling fp32 C=64 DSpark counts, strided",
         DType::FP32,
         kInklingRows,
         kInklingDomain,
         kInklingRows + 32,
         64,
         rows_of({20, 0, 3, 20, 7, 20, 1, 15}, 0xffu, 8),
         {8, 1, 3, 0, 8, 5, 2, 7},
         23},
        {"inkling fp32 C=4 top20",
         DType::FP32,
         kInklingRows,
         kInklingDomain,
         kInklingRows,
         4,
         rows_of({20, 20, 20, 20}, 0xfu, 1),
         {},
         24},
        {"small domain 13 of 64 top20",
         DType::BF16,
         64,
         13,
         64,
         2,
         rows_of({20, 5}, 0x3u, 1),
         {},
         31},
        {"sampler qwen bf16 C=8 every preset",
         DType::BF16,
         kQwenRows,
         kQwenDomain,
         kQwenRows,
         8,
         sampler_rows(rows_of({20, 0, 5, 20, 3, 20, 1, 10}, 0xffu, 1), 0xffu, kSamplerParams),
         {},
         41},
        {"sampler qwen bf16 C=32 MTP rows, counts",
         DType::BF16,
         kQwenRows,
         kQwenDomain,
         kQwenRows,
         32,
         sampler_rows(rows_of({20, 4, 0, 20, 20, 2, 20, 7}, 0xffu, 4), 0xffu, kSamplerParams),
         {4, 2, 1, 3, 4, 4, 2, 1},
         42},
        {"sampler inkling fp32 C=64 DSpark mixed modes",
         DType::FP32,
         kInklingRows,
         kInklingDomain,
         kInklingRows,
         64,
         sampler_rows(rows_of({20, 0, 3, 20, 7, 20, 1, 15}, 0xffu, 8), 0xa5u, kSamplerParams),
         {8, 1, 3, 2, 8, 5, 2, 7},
         43},
        {"sampler strided fp32 C=8",
         DType::FP32,
         kInklingRows,
         kInklingDomain,
         kInklingRows + 32,
         8,
         sampler_rows(rows_of({20, 1, 2, 3, 4, 5, 6, 7}, 0xffu, 1), 0xffu, kSamplerParams),
         {},
         44},
        {"sampler small domain 13 of 64",
         DType::BF16,
         64,
         13,
         64,
         2,
         sampler_rows(rows_of({20, 5}, 0x3u, 1), 0x3u,
                      {{.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f},
                       {.temperature = 0.8f, .top_k = 0, .top_p = 0.9f, .min_p = 0.0f}}),
         {},
         45},
        {"top64 muse bf16 C=8 model rows",
         DType::BF16,
         kMuseRows,
         kMuseDomain,
         kMuseRows,
         8,
         top64(rows_of({20, 0, 2, 20, 9, 20, 1, 13}, 0xdfu, 1)),
         {},
         51},
        {"top64 sampler muse fp32 C=8 presets",
         DType::FP32,
         kMuseRows,
         kMuseDomain,
         kMuseRows,
         8,
         top64(sampler_rows(rows_of({20, 0, 5, 20, 3, 20, 1, 10}, 0xffu, 1), 0xffu, kTop64Params)),
         {},
         52},
        {"top64 sampler muse bf16 C=64 8x8 counts, mixed modes",
         DType::BF16,
         kMuseRows,
         kMuseDomain,
         kMuseRows,
         64,
         top64(sampler_rows(rows_of({20, 0, 3, 20, 7, 20, 1, 15}, 0xffu, 8), 0xa5u, kTop64Params)),
         {8, 1, 3, 2, 8, 5, 2, 7},
         53},
        {"top64 sampler strided fp32 C=8",
         DType::FP32,
         kMuseRows,
         kMuseDomain,
         kMuseRows + 32,
         8,
         top64(sampler_rows(rows_of({20, 1, 2, 3, 4, 5, 6, 7}, 0xffu, 1), 0xffu, kTop64Params)),
         {},
         54},
        {"top64 sampler small domain 50 of 64",
         DType::BF16,
         64,
         50,
         64,
         2,
         top64(sampler_rows(rows_of({20, 5}, 0x3u, 1), 0x3u,
                            {{.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f},
                             {.temperature = 0.8f, .top_k = 0, .top_p = 0.9f, .min_p = 0.0f}})),
         {},
         55},
    };

    int failures = workspace_contract();
    for (const Case& c : cases) { failures += run_case(c); }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " token_logprobs public contract\n";
    return failures == 0 ? 0 : 1;
}
