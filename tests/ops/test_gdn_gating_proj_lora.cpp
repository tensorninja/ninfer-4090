// LoRA form of the Qwen3.8-27B gdn_norm_gating_proj against an independent FP64 oracle.
//
// The oracle evaluates the contract formula from the represented BF16 inputs: the ideal RMS
// normalization n, the a and b projections of n, the banked corrections B (A n) at the call's
// leading rank, and the activations. Every 27B route is exercised (GEMV, small-T split10, MMA
// split8 and split2 with full and predicated token tiles, unsplit MMA) with mixed per-column
// selectors including -1, selector runs, single-site groups, and leading ranks below the stored
// rank. Columns whose selector is negative, outputs whose site is inactive, calls with no active
// site, and the stored h are checked bit for bit against the uncorrected Op. A captured CUDA Graph
// is replayed after rewriting its device selectors and checked against the same oracle.

#include "ninfer/ops/gdn_gating_proj.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHidden     = 5120;
constexpr std::int32_t kHeads      = 48;
constexpr std::int32_t kAdapters   = 2;
constexpr std::int32_t kStoredRank = 64;
constexpr std::int32_t kSites      = 2; // 0 corrects a, 1 corrects b
constexpr float kEps               = 1.0e-6F;

// Against the ideal normalization. The contract reads the projection and the correction from the
// stored BF16 h, and that rounding alone sets this error: the uncorrected Op's g/beta criterion
// (test_gdn_gating_proj.cpp) with its gross term widened for the doubled pre-activation spread.
// Measured from the stored h, the h boundary contributes 4.4e-4 to 7.6e-4 relative L2 and gross
// errors up to 1.3 times the uncorrected bound.
constexpr ReductionCriterion kIdealFp32{/*relative_l2=*/1.0e-3,
                                        /*gross_absolute=*/1.5e-4,
                                        /*gross_relative_to_max_reference=*/2.0e-3};
// Against the same formula read from the stored h: the FP32 projection, shrink and expand. The
// unsplit route's single sequential FP32 accumulation is the widest, near 2.2e-6 relative L2.
constexpr ReductionCriterion kStoredFp32{/*relative_l2=*/5.0e-6,
                                         /*gross_absolute=*/1.0e-6,
                                         /*gross_relative_to_max_reference=*/1.0e-5};

template <typename Body>
void parallel_for(std::int32_t count, const Body& body) {
    const auto threads = static_cast<std::int32_t>(
        std::min<unsigned>(std::max(1U, std::thread::hardware_concurrency()), 64U));
    std::vector<std::thread> workers;
    for (std::int32_t worker = 0; worker < threads; ++worker) {
        const std::int32_t begin =
            static_cast<std::int32_t>(static_cast<std::int64_t>(count) * worker / threads);
        const std::int32_t end =
            static_cast<std::int32_t>(static_cast<std::int64_t>(count) * (worker + 1) / threads);
        workers.emplace_back([&body, begin, end] {
            for (std::int32_t index = begin; index < end; ++index) { body(index); }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
}

double softplus(double value) {
    return std::max(value, 0.0) + std::log1p(std::exp(-std::abs(value)));
}

double sigmoid(double value) {
    if (value >= 0.0) { return 1.0 / (1.0 + std::exp(-value)); }
    const double e = std::exp(value);
    return e / (1.0 + e);
}

double rms(const std::vector<double>& values) {
    long double sum = 0.0L;
    for (const double value : values) { sum += static_cast<long double>(value) * value; }
    return std::sqrt(static_cast<double>(sum / static_cast<long double>(values.size())));
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

Weight bf16_weight(void* data) {
    Weight weight{};
    weight.qtype           = QType::BF16_CTRL;
    weight.layout          = QuantLayout::Contiguous;
    weight.payload         = data;
    weight.payload_bytes   = static_cast<std::uint64_t>(kHeads) * kHidden * sizeof(std::uint16_t);
    weight.qdata           = data;
    weight.ndim            = 2;
    weight.shape[0]        = kHeads;
    weight.shape[1]        = kHidden;
    weight.padded_shape[0] = kHeads;
    weight.padded_shape[1] = kHidden;
    weight.n               = kHeads;
    weight.k               = kHidden;
    return weight;
}

// The represented model inputs shared by every call.
struct Model {
    std::vector<float> norm_weight, a_weight, b_weight, a_log, dt_bias;
    DeviceBuffer device_norm_weight, device_a_weight, device_b_weight, device_a_log, device_dt_bias;
};

Model make_model(std::uint32_t seed) {
    Model m;
    m.norm_weight.resize(kHidden);
    m.a_weight.resize(static_cast<std::size_t>(kHeads) * kHidden);
    m.b_weight.resize(static_cast<std::size_t>(kHeads) * kHidden);
    m.a_log.resize(kHeads);
    m.dt_bias.resize(kHeads);
    fill_uniform(m.norm_weight, seed + 1U, -0.2F, 0.2F);
    fill_uniform(m.a_weight, seed + 2U, -0.015F, 0.015F);
    fill_uniform(m.b_weight, seed + 3U, -0.015F, 0.015F);
    fill_uniform(m.a_log, seed + 4U, -2.0F, 1.0F);
    fill_uniform(m.dt_bias, seed + 5U, -1.0F, 1.0F);
    round_to_bf16(m.norm_weight);
    round_to_bf16(m.a_weight);
    round_to_bf16(m.b_weight);
    m.device_norm_weight = to_device(bf16_bits(m.norm_weight));
    m.device_a_weight    = to_device(bf16_bits(m.a_weight));
    m.device_b_weight    = to_device(bf16_bits(m.b_weight));
    m.device_a_log       = to_device(m.a_log);
    m.device_dt_bias     = to_device(m.dt_bias);
    return m;
}

// Banked factors at kStoredRank, [site][adapter][stored][k] and [site][adapter][rows][stored].
// Every stored element is nonzero, so a route reading past the call's leading rank fails.
struct Factors {
    std::array<std::vector<float>, kSites> a, b;
    std::array<DeviceBuffer, kSites> device_a, device_b;
};

Factors make_factors(std::uint32_t seed) {
    Factors f;
    for (std::int32_t site = 0; site < kSites; ++site) {
        auto& a = f.a[static_cast<std::size_t>(site)];
        auto& b = f.b[static_cast<std::size_t>(site)];
        a.resize(static_cast<std::size_t>(kAdapters) * kStoredRank * kHidden);
        b.resize(static_cast<std::size_t>(kAdapters) * kHeads * kStoredRank);
        fill_uniform(a, seed + 10U * static_cast<std::uint32_t>(site), -1.0F, 1.0F);
        fill_uniform(b, seed + 10U * static_cast<std::uint32_t>(site) + 1U, -1.0F, 1.0F);
        round_to_bf16(a);
        round_to_bf16(b);
    }
    return f;
}

ops::LoraGroup make_group(const Factors& f, std::int32_t rank, const std::array<bool, 2>& active) {
    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = kStoredRank;
    group.adapter_count = kAdapters;
    group.site_count    = kSites;
    for (std::int32_t site = 0; site < kSites; ++site) {
        if (!active[static_cast<std::size_t>(site)]) { continue; }
        group.sites[static_cast<std::size_t>(site)] = ops::LoraSite{
            .a                = f.device_a[static_cast<std::size_t>(site)].p,
            .b                = f.device_b[static_cast<std::size_t>(site)].p,
            .n                = kHeads,
            .k                = kHidden,
            .a_adapter_stride = static_cast<std::size_t>(kStoredRank) * kHidden * 2U,
            .b_adapter_stride = static_cast<std::size_t>(kHeads) * kStoredRank * 2U,
        };
    }
    return group;
}

// The ideal RMS-normalized input of one token, in FP64.
std::vector<double> ideal_normalized(const Model& m, const std::vector<float>& x,
                                     std::int32_t token) {
    const float* column = x.data() + static_cast<std::size_t>(token) * kHidden;
    double sum_squares  = 0.0;
    for (std::int32_t k = 0; k < kHidden; ++k) {
        sum_squares += static_cast<double>(column[k]) * column[k];
    }
    const double inverse_rms = 1.0 / std::sqrt(sum_squares / kHidden + static_cast<double>(kEps));
    std::vector<double> n(kHidden);
    for (std::int32_t k = 0; k < kHidden; ++k) {
        n[static_cast<std::size_t>(k)] = static_cast<double>(column[k]) * inverse_rms *
                                         (1.0 + static_cast<double>(m.norm_weight[k]));
    }
    return n;
}

// The BF16 h the Op stores for one token, in FP64.
std::vector<double> stored_normalized(const std::vector<std::uint16_t>& h, std::int32_t token) {
    std::vector<double> n(kHidden);
    for (std::int32_t k = 0; k < kHidden; ++k) {
        n[static_cast<std::size_t>(k)] =
            bf16_to_f32(h[static_cast<std::size_t>(token) * kHidden + static_cast<std::size_t>(k)]);
    }
    return n;
}

// FP64 oracle state of one token from a normalized input n: the uncorrected projections and the
// shrink A n of every site and adapter at the stored rank.
struct TokenOracle {
    std::vector<double> a, b; // [head]
    std::vector<double> u;    // [site][adapter][stored]
};

TokenOracle oracle_token(const Model& m, const Factors& f, const std::vector<double>& n) {
    TokenOracle o;
    o.a.assign(kHeads, 0.0);
    o.b.assign(kHeads, 0.0);
    for (std::int32_t head = 0; head < kHeads; ++head) {
        const std::size_t base = static_cast<std::size_t>(head) * kHidden;
        for (std::int32_t k = 0; k < kHidden; ++k) {
            o.a[static_cast<std::size_t>(head)] += static_cast<double>(m.a_weight[base + k]) * n[k];
            o.b[static_cast<std::size_t>(head)] += static_cast<double>(m.b_weight[base + k]) * n[k];
        }
    }
    o.u.assign(static_cast<std::size_t>(kSites) * kAdapters * kStoredRank, 0.0);
    for (std::int32_t plane = 0; plane < kSites * kAdapters * kStoredRank; ++plane) {
        const std::int32_t site = plane / (kAdapters * kStoredRank);
        const std::int32_t rest = plane % (kAdapters * kStoredRank);
        const float* row =
            f.a[static_cast<std::size_t>(site)].data() + static_cast<std::size_t>(rest) * kHidden;
        double sum = 0.0;
        for (std::int32_t k = 0; k < kHidden; ++k) { sum += static_cast<double>(row[k]) * n[k]; }
        o.u[static_cast<std::size_t>(plane)] = sum;
    }
    return o;
}

double delta(const Factors& f, const TokenOracle& o, std::int32_t site, std::int32_t adapter,
             std::int32_t head, std::int32_t rank) {
    const float* b = f.b[static_cast<std::size_t>(site)].data() +
                     (static_cast<std::size_t>(adapter) * kHeads + head) * kStoredRank;
    const double* u =
        o.u.data() + (static_cast<std::size_t>(site) * kAdapters + adapter) * kStoredRank;
    double sum = 0.0;
    for (std::int32_t r = 0; r < rank; ++r) { sum += static_cast<double>(b[r]) * u[r]; }
    return sum;
}

// g (site 0) or beta (site 1) of one head, corrected by `adapter` at `rank` unless it is negative.
double activation(const Model& m, const Factors& f, const TokenOracle& o, std::int32_t site,
                  std::int32_t adapter, std::int32_t head, std::int32_t rank) {
    const double correction = adapter >= 0 ? delta(f, o, site, adapter, head, rank) : 0.0;
    const auto h            = static_cast<std::size_t>(head);
    if (site == 0) {
        return -std::exp(static_cast<double>(m.a_log[h])) *
               softplus(o.a[h] + correction + static_cast<double>(m.dt_bias[h]));
    }
    return sigmoid(o.b[h] + correction);
}

enum class Selectors : std::uint8_t { PerColumn, Runs, AllNegative };

struct Scenario {
    const char* name;
    std::int32_t rank;
    std::array<bool, 2> active;
    Selectors selectors;
};

constexpr std::array<Scenario, 7> kScenarios{{
    {"mixed r64", 64, {true, true}, Selectors::PerColumn},
    {"mixed r32<stored", 32, {true, true}, Selectors::PerColumn},
    {"runs r16<stored", 16, {true, true}, Selectors::Runs},
    {"a only r8<stored", 8, {true, false}, Selectors::PerColumn},
    {"b only r8<stored", 8, {false, true}, Selectors::PerColumn},
    {"all-negative", 32, {true, true}, Selectors::AllNegative},
    {"no-bank", 32, {false, false}, Selectors::PerColumn},
}};

std::vector<std::int32_t> make_selectors(Selectors kind, std::int32_t tokens) {
    switch (kind) {
    case Selectors::PerColumn: {
        std::vector<std::int32_t> selectors(static_cast<std::size_t>(tokens));
        constexpr std::array<std::int32_t, 3> kCycle{1, 0, -1};
        for (std::int32_t t = 0; t < tokens; ++t) {
            selectors[static_cast<std::size_t>(t)] = kCycle[static_cast<std::size_t>(t % 3)];
        }
        return selectors;
    }
    case Selectors::Runs:
        if (tokens % 4 == 0) { return {0, -1, 1, 0}; }
        if (tokens % 2 == 0) { return {-1, 1}; }
        return {0};
    case Selectors::AllNegative:
        return {-1};
    }
    return {};
}

std::vector<std::int32_t> oracle_tokens(std::int32_t tokens) {
    std::vector<std::int32_t> selected;
    if (tokens <= 128) {
        for (std::int32_t t = 0; t < tokens; ++t) { selected.push_back(t); }
        return selected;
    }
    constexpr std::int32_t kSamples = 96;
    for (std::int32_t i = 0; i < kSamples; ++i) {
        const auto t =
            static_cast<std::int32_t>(static_cast<std::int64_t>(tokens - 1) * i / (kSamples - 1));
        if (selected.empty() || selected.back() != t) { selected.push_back(t); }
    }
    return selected;
}

struct CallResult {
    std::vector<std::uint16_t> h;
    std::vector<std::uint32_t> g, beta;
};

// FP64 oracle states of the sampled tokens: from the ideal normalization (the contract formula)
// and from the stored h, which every corrected call writes bit for bit like the uncorrected one.
struct Oracles {
    std::vector<std::int32_t> sampled;
    std::vector<TokenOracle> ideal, stored;
};

Oracles make_oracles(const Model& m, const Factors& f, const std::vector<float>& x,
                     const std::vector<std::uint16_t>& h, std::int32_t tokens) {
    Oracles o;
    o.sampled = oracle_tokens(tokens);
    o.ideal.resize(o.sampled.size());
    o.stored.resize(o.sampled.size());
    parallel_for(static_cast<std::int32_t>(o.sampled.size()), [&](std::int32_t i) {
        const std::int32_t t                  = o.sampled[static_cast<std::size_t>(i)];
        o.ideal[static_cast<std::size_t>(i)]  = oracle_token(m, f, ideal_normalized(m, x, t));
        o.stored[static_cast<std::size_t>(i)] = oracle_token(m, f, stored_normalized(h, t));
    });
    return o;
}

// Checks one corrected call: h and every uncorrected column or inactive output bit for bit against
// the uncorrected Op, and every corrected output against both oracles. The output must also fail
// the ideal criterion against the uncorrected formula, so a dropped correction cannot pass.
int verify_corrected(const Model& m, const Factors& f, const std::string& label,
                     std::int32_t tokens, const std::vector<std::int32_t>& selectors,
                     std::int32_t rank, const std::array<bool, 2>& active, const Oracles& oracles,
                     const CallResult& out, const CallResult& base) {
    int failures = verify_exact((label + " h equals the uncorrected h").c_str(), out.h, base.h);
    const std::int32_t span = tokens / static_cast<std::int32_t>(selectors.size());
    const auto adapter_of   = [&](std::int32_t t) {
        return selectors[static_cast<std::size_t>(t / span)];
    };

    const std::array<const std::vector<std::uint32_t>*, 2> actual_bits{&out.g, &out.beta};
    const std::array<const std::vector<std::uint32_t>*, 2> base_bits{&base.g, &base.beta};
    for (std::int32_t site = 0; site < kSites; ++site) {
        const bool site_active = active[static_cast<std::size_t>(site)];
        for (std::int32_t t = 0; t < tokens; ++t) {
            if (site_active && adapter_of(t) >= 0) { continue; }
            const std::size_t begin = static_cast<std::size_t>(t) * kHeads;
            if (std::memcmp(actual_bits[static_cast<std::size_t>(site)]->data() + begin,
                            base_bits[static_cast<std::size_t>(site)]->data() + begin,
                            kHeads * sizeof(std::uint32_t)) != 0) {
                std::cerr << label << (site == 0 ? " g" : " beta") << ": uncorrected column " << t
                          << " differs from the uncorrected Op\n";
                ++failures;
                break;
            }
        }
    }
    const bool any_selected =
        std::any_of(selectors.begin(), selectors.end(), [](std::int32_t s) { return s >= 0; });
    if (!any_selected) { return failures; }

    for (std::int32_t site = 0; site < kSites; ++site) {
        if (!active[static_cast<std::size_t>(site)]) { continue; }
        std::vector<double> actual, reference, from_stored, uncorrected;
        for (std::size_t i = 0; i < oracles.sampled.size(); ++i) {
            const std::int32_t t       = oracles.sampled[i];
            const std::int32_t adapter = adapter_of(t);
            for (std::int32_t head = 0; head < kHeads; ++head) {
                const std::size_t index = static_cast<std::size_t>(t) * kHeads + head;
                float value;
                std::memcpy(&value, actual_bits[static_cast<std::size_t>(site)]->data() + index,
                            sizeof(value));
                actual.push_back(value);
                reference.push_back(activation(m, f, oracles.ideal[i], site, adapter, head, rank));
                from_stored.push_back(
                    activation(m, f, oracles.stored[i], site, adapter, head, rank));
                uncorrected.push_back(activation(m, f, oracles.ideal[i], site, -1, head, 0));
            }
        }
        const std::string output = label + (site == 0 ? " g" : " beta");
        failures += verify_reduction(output + " vs ideal", actual, reference, kIdealFp32);
        failures += verify_reduction(output + " vs stored h", actual, from_stored, kStoredFp32);
        const ReductionStats stats = compute_reduction_stats(
            actual.data(), uncorrected.data(), static_cast<std::int64_t>(actual.size()));
        if (reduction_passes(stats, static_cast<std::int64_t>(actual.size()), kIdealFp32)) {
            std::cerr << output << ": the output also matches the uncorrected formula\n";
            ++failures;
        }
    }
    return failures;
}

int run_tokens(const Model& m, const Factors& f, std::int32_t tokens, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(kHidden) * tokens);
    fill_uniform(x, seed, -1.0F, 1.0F);
    round_to_bf16(x);
    const DeviceBuffer device_x = to_device(bf16_bits(x));

    const std::size_t h_elements       = static_cast<std::size_t>(kHidden) * tokens;
    const std::size_t control_elements = static_cast<std::size_t>(kHeads) * tokens;
    const std::size_t base_capacity =
        ops::gdn_norm_gating_proj_workspace_capacity_bytes(kHeads, kHidden, tokens, tokens);
    const std::size_t lora_capacity = ops::gdn_norm_gating_proj_lora_workspace_capacity_bytes(
        kHeads, kHidden, kStoredRank, tokens, tokens);
    WorkspaceArena workspace(std::max<std::size_t>({256, base_capacity, lora_capacity}));

    const Weight weight_a = bf16_weight(m.device_a_weight.p);
    const Weight weight_b = bf16_weight(m.device_b_weight.p);
    const Tensor tensor_x(device_x.p, DType::BF16, {kHidden, tokens});
    const Tensor tensor_norm(m.device_norm_weight.p, DType::BF16, {kHidden});
    const Tensor tensor_a_log(m.device_a_log.p, DType::FP32, {kHeads});
    const Tensor tensor_dt_bias(m.device_dt_bias.p, DType::FP32, {kHeads});

    const std::string prefix = "gdn_norm_gating_proj lora T=" + std::to_string(tokens);
    int failures             = 0;

    // Runs one call; `lora` null is the uncorrected Op. Checks guards and the workspace high-water.
    const auto call = [&](const ops::GdnGatingLora* lora, std::size_t expected_peak,
                          const std::string& label, CallResult& out) {
        GuardedDeviceBuffer device_h(h_elements * sizeof(std::uint16_t));
        GuardedDeviceBuffer device_g(control_elements * sizeof(float));
        GuardedDeviceBuffer device_beta(control_elements * sizeof(float));
        device_h.fill(0xff);
        device_g.fill(0xff);
        device_beta.fill(0xff);
        Tensor tensor_h(device_h.data(), DType::BF16, {kHidden, tokens});
        Tensor tensor_g(device_g.data(), DType::FP32, {kHeads, tokens});
        Tensor tensor_beta(device_beta.data(), DType::FP32, {kHeads, tokens});
        workspace.reset();
        workspace.reset_peak();
        try {
            if (lora == nullptr) {
                ops::gdn_norm_gating_proj(tensor_x, tensor_norm, kEps, weight_a, weight_b,
                                          tensor_a_log, tensor_dt_bias, workspace, tensor_h,
                                          tensor_g, tensor_beta, nullptr);
            } else {
                ops::gdn_norm_gating_proj(tensor_x, tensor_norm, kEps, weight_a, weight_b, *lora,
                                          tensor_a_log, tensor_dt_bias, workspace, tensor_h,
                                          tensor_g, tensor_beta, nullptr);
            }
            cuda_synchronize();
        } catch (const std::exception& error) {
            std::cerr << label << ": unexpected exception: " << error.what() << '\n';
            ++failures;
            return false;
        }
        if (workspace.used() != 0 || workspace.peak_used() != expected_peak) {
            std::cerr << label << ": workspace high-water " << workspace.peak_used()
                      << " differs from the exact query " << expected_peak << '\n';
            ++failures;
        }
        failures += device_h.verify_guards((label + " h").c_str());
        failures += device_g.verify_guards((label + " g").c_str());
        failures += device_beta.verify_guards((label + " beta").c_str());
        out.h    = from_device<std::uint16_t>(device_h.data(), h_elements);
        out.g    = from_device<std::uint32_t>(device_g.data(), control_elements);
        out.beta = from_device<std::uint32_t>(device_beta.data(), control_elements);
        return true;
    };

    CallResult base;
    if (!call(nullptr, base_capacity, prefix + " uncorrected", base)) { return failures; }

    const Oracles oracles = make_oracles(m, f, x, base.h, tokens);

    for (const Scenario& scenario : kScenarios) {
        const std::string label                   = prefix + " " + scenario.name;
        const bool any                            = scenario.active[0] || scenario.active[1];
        const std::vector<std::int32_t> selectors = make_selectors(scenario.selectors, tokens);
        const DeviceBuffer device_selectors       = to_device(selectors);
        const ops::GdnGatingLora lora{
            .group         = make_group(f, scenario.rank, scenario.active),
            .adapter_index = Tensor(device_selectors.p, DType::I32,
                                    {static_cast<std::int32_t>(selectors.size())}),
        };
        const std::size_t expected_peak =
            any ? ops::gdn_norm_gating_proj_lora_workspace_capacity_bytes(
                      kHeads, kHidden, scenario.rank, tokens, tokens)
                : base_capacity;
        CallResult out;
        if (!call(&lora, expected_peak, label, out)) { continue; }

        failures += verify_corrected(m, f, label, tokens, selectors, scenario.rank, scenario.active,
                                     oracles, out, base);
    }
    return failures;
}

// A captured decode or verify graph replays across slot occupants: the selectors are read on
// device at every launch. Capture the corrected Op once with every column on adapter 0, rewrite
// the device selectors between replays, and check each replay against the oracle and the
// uncorrected Op.
int run_graph_replay(const Model& m, const Factors& f, std::int32_t tokens, std::uint32_t seed) {
    constexpr std::int32_t kRank = 32;
    constexpr std::array<bool, 2> kBoth{true, true};
    std::vector<float> x(static_cast<std::size_t>(kHidden) * tokens);
    fill_uniform(x, seed, -1.0F, 1.0F);
    round_to_bf16(x);
    const DeviceBuffer device_x = to_device(bf16_bits(x));

    const std::size_t h_elements       = static_cast<std::size_t>(kHidden) * tokens;
    const std::size_t control_elements = static_cast<std::size_t>(kHeads) * tokens;
    const std::size_t base_capacity =
        ops::gdn_norm_gating_proj_workspace_capacity_bytes(kHeads, kHidden, tokens, tokens);
    const std::size_t lora_capacity = ops::gdn_norm_gating_proj_lora_workspace_capacity_bytes(
        kHeads, kHidden, kRank, tokens, tokens);
    WorkspaceArena workspace(std::max<std::size_t>({256, base_capacity, lora_capacity}));

    GuardedDeviceBuffer device_h(h_elements * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_g(control_elements * sizeof(float));
    GuardedDeviceBuffer device_beta(control_elements * sizeof(float));
    const Weight weight_a = bf16_weight(m.device_a_weight.p);
    const Weight weight_b = bf16_weight(m.device_b_weight.p);
    const Tensor tensor_x(device_x.p, DType::BF16, {kHidden, tokens});
    const Tensor tensor_norm(m.device_norm_weight.p, DType::BF16, {kHidden});
    const Tensor tensor_a_log(m.device_a_log.p, DType::FP32, {kHeads});
    const Tensor tensor_dt_bias(m.device_dt_bias.p, DType::FP32, {kHeads});
    Tensor tensor_h(device_h.data(), DType::BF16, {kHidden, tokens});
    Tensor tensor_g(device_g.data(), DType::FP32, {kHeads, tokens});
    Tensor tensor_beta(device_beta.data(), DType::FP32, {kHeads, tokens});

    const auto clear = [&] {
        device_h.fill(0xff);
        device_g.fill(0xff);
        device_beta.fill(0xff);
    };
    const auto read = [&] {
        CallResult out;
        out.h    = from_device<std::uint16_t>(device_h.data(), h_elements);
        out.g    = from_device<std::uint32_t>(device_g.data(), control_elements);
        out.beta = from_device<std::uint32_t>(device_beta.data(), control_elements);
        return out;
    };

    const std::string prefix = "gdn_norm_gating_proj lora graph T=" + std::to_string(tokens);
    int failures             = 0;

    clear();
    workspace.reset();
    ops::gdn_norm_gating_proj(tensor_x, tensor_norm, kEps, weight_a, weight_b, tensor_a_log,
                              tensor_dt_bias, workspace, tensor_h, tensor_g, tensor_beta, nullptr);
    cuda_synchronize();
    const CallResult base = read();
    const Oracles oracles = make_oracles(m, f, x, base.h, tokens);

    std::vector<std::int32_t> selectors(static_cast<std::size_t>(tokens), 0);
    const DeviceBuffer device_selectors = to_device(selectors);
    const ops::GdnGatingLora lora{
        .group         = make_group(f, kRank, kBoth),
        .adapter_index = Tensor(device_selectors.p, DType::I32, {tokens}),
    };

    cudaStream_t stream  = nullptr;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    workspace.reset();
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCapture");
    ops::gdn_norm_gating_proj(tensor_x, tensor_norm, kEps, weight_a, weight_b, lora, tensor_a_log,
                              tensor_dt_bias, workspace, tensor_h, tensor_g, tensor_beta, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");

    // Each replay rewrites the captured selector buffer: the capture-time adapter, mixed adapters
    // with -1 columns, the other adapter alone, and every column on the base.
    const std::array<std::pair<const char*, std::array<std::int32_t, 3>>, 4> kPatterns{{
        {"adapter 0", {0, 0, 0}},
        {"mixed", {1, -1, 0}},
        {"adapter 1", {1, 1, 1}},
        {"all-negative", {-1, -1, -1}},
    }};
    for (const auto& [name, cycle] : kPatterns) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            selectors[static_cast<std::size_t>(t)] = cycle[static_cast<std::size_t>(t % 3)];
        }
        cuda_check(cudaMemcpy(device_selectors.p, selectors.data(),
                              selectors.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                   "selector rewrite");
        clear();
        cuda_synchronize();
        cuda_check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
        cuda_synchronize(stream);
        const std::string label = prefix + " replay " + name;
        failures += device_h.verify_guards((label + " h").c_str());
        failures += device_g.verify_guards((label + " g").c_str());
        failures += device_beta.verify_guards((label + " beta").c_str());
        failures +=
            verify_corrected(m, f, label, tokens, selectors, kRank, kBoth, oracles, read(), base);
    }

    cuda_check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return failures;
}

// The interval capacity bounds every exact call capacity inside it.
int verify_capacity_interval() {
    constexpr std::int32_t kLast = 3000;
    int failures                 = 0;
    for (const std::int32_t rank : {8, 64}) {
        const std::size_t interval = ops::gdn_norm_gating_proj_lora_workspace_capacity_bytes(
            kHeads, kHidden, rank, 1, kLast);
        for (const std::int32_t tokens : {1, 2, 8, 9, 1280, 1281, 2688, 2689, kLast}) {
            const std::size_t exact = ops::gdn_norm_gating_proj_lora_workspace_capacity_bytes(
                kHeads, kHidden, rank, tokens, tokens);
            if (exact > interval) {
                std::cerr << "LoRA capacity interval [1," << kLast << "] at rank " << rank
                          << " is below the exact capacity at T=" << tokens << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    const Model model = make_model(0x5100U);
    Factors factors   = make_factors(0x5200U);

    // B's power-of-two scale makes site a's correction match the a projection in RMS: large
    // enough that a dropped or misrouted correction fails, small enough to keep the activations
    // in the range the uncorrected criterion was set on.
    {
        std::vector<float> x(static_cast<std::size_t>(kHidden) * 16);
        fill_uniform(x, 0x5300U, -1.0F, 1.0F);
        round_to_bf16(x);
        std::vector<double> base_sample, delta_sample;
        for (std::int32_t t = 0; t < 16; ++t) {
            const TokenOracle o = oracle_token(model, factors, ideal_normalized(model, x, t));
            for (std::int32_t head = 0; head < kHeads; ++head) {
                base_sample.push_back(o.a[static_cast<std::size_t>(head)]);
                delta_sample.push_back(delta(factors, o, 0, 0, head, kStoredRank));
            }
        }
        const int exponent =
            static_cast<int>(std::lround(std::log2(rms(base_sample) / rms(delta_sample))));
        for (std::int32_t site = 0; site < kSites; ++site) {
            for (float& value : factors.b[static_cast<std::size_t>(site)]) {
                value = std::ldexp(value, exponent);
            }
            factors.device_a[static_cast<std::size_t>(site)] =
                to_device_bf16(factors.a[static_cast<std::size_t>(site)]);
            factors.device_b[static_cast<std::size_t>(site)] =
                to_device_bf16(factors.b[static_cast<std::size_t>(site)]);
        }
        std::cout << "gdn_norm_gating_proj lora: B scale 2^" << exponent << '\n';
    }

    int failures = verify_capacity_interval();
    // GEMV (1), small-T split10 (2-8), MMA split8 (9-1280), MMA split2 (1281-2688) and unsplit MMA
    // (2689 on). The MMA routes run full 128-token tiles at 128, 1280, 2688 and 2816 and a
    // predicated last tile at 9, 64, 1281, 2689 and 3000.
    for (const std::int32_t tokens : {1, 2, 5, 8, 9, 64, 128, 1280, 1281, 2688, 2689, 2816, 3000}) {
        failures +=
            run_tokens(model, factors, tokens, 0x6000U + static_cast<std::uint32_t>(tokens));
    }
    // Decode (GEMV), a verify tile (small-T) and a wider captured call (MMA split8).
    for (const std::int32_t tokens : {1, 4, 64}) {
        failures +=
            run_graph_replay(model, factors, tokens, 0x7000U + static_cast<std::uint32_t>(tokens));
    }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " gdn_norm_gating_proj LoRA correctness\n";
    return failures == 0 ? 0 : 1;
}
