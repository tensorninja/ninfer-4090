// LinearSwiGLU's LoRA form on the registered Q4 profile against the FP64 oracle: the exact-decoded
// weight and BF16 factors evaluate SiLU(g + B_g A_g x) * (u + B_u A_u x) from the represented x.
// Every route of both catalogs is covered (GEMV at T=1, the small-T MMA through T=4096, the split-
// half MMA above it, and the INT8 route over every T under AllowA8, each across a token-slice
// boundary at T=4100) at every registered call rank over a rank-64 bank. Columns whose selector is
// negative, and calls without an active site, must equal the uncorrected Op bit for bit. A
// controlled cancellation holds each route to its own expansion error model.

#include "core/arena.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/linear_swiglu/linear_swiglu_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear_swiglu;

constexpr std::int32_t kHidden       = 5120;
constexpr std::int32_t kIntermediate = 17408;
constexpr std::int32_t kGateUp       = 34816;
constexpr std::int32_t kAdapters     = 2;
constexpr std::int32_t kStoredRank   = 64;
constexpr std::size_t kSites         = 2;

template <typename Body>
void parallel_rows(std::int32_t rows, const Body& body) {
    const auto threads = static_cast<std::int32_t>(
        std::min<unsigned>(std::max(1U, std::thread::hardware_concurrency()), 64U));
    std::vector<std::thread> workers;
    for (std::int32_t worker = 0; worker < threads; ++worker) {
        const std::int32_t begin = rows * worker / threads;
        const std::int32_t end   = rows * (worker + 1) / threads;
        workers.emplace_back([&body, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) { body(row); }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
}

// Banked BF16 factors of the gate (site 0) and up (site 1) corrections at their real shapes,
// stored at kStoredRank. Every stored element is nonzero, including those past a call's leading
// rank, so a route that reads beyond the rank it was given fails.
class Factors {
public:
    Factors(std::uint32_t seed, const std::vector<std::uint16_t>& activation, std::int32_t tokens)
        : tokens_(tokens) {
        for (std::size_t site = 0; site < kSites; ++site) {
            a_[site].resize(static_cast<std::size_t>(kAdapters) * kStoredRank * kHidden);
            b_[site].resize(static_cast<std::size_t>(kAdapters) * kIntermediate * kStoredRank);
            fill_uniform(a_[site], seed++, -1.0F, 1.0F);
            round_to_bf16(a_[site]);
            fill_uniform(b_[site], seed++, -1.0F, 1.0F);
            round_to_bf16(b_[site]);
        }
        // shrink_[site][(adapter * tokens + t) * kStoredRank + r] = A[site][adapter][r,:] . x[t].
        std::vector<std::vector<std::pair<std::int32_t, double>>> nonzero(
            static_cast<std::size_t>(tokens));
        for (std::int32_t t = 0; t < tokens; ++t) {
            for (std::int32_t k = 0; k < kHidden; ++k) {
                const std::uint16_t bits = activation[static_cast<std::size_t>(t) * kHidden + k];
                if ((bits & 0x7fffU) != 0U) {
                    nonzero[static_cast<std::size_t>(t)].emplace_back(
                        k, static_cast<double>(bf16_to_f32(bits)));
                }
            }
        }
        for (std::size_t site = 0; site < kSites; ++site) {
            shrink_[site].assign(static_cast<std::size_t>(kAdapters) * tokens * kStoredRank, 0.0);
            parallel_rows(tokens, [&](std::int32_t t) {
                for (std::int32_t adapter = 0; adapter < kAdapters; ++adapter) {
                    for (std::int32_t r = 0; r < kStoredRank; ++r) {
                        const float* a =
                            a_[site].data() +
                            (static_cast<std::size_t>(adapter) * kStoredRank + r) * kHidden;
                        double sum = 0.0;
                        for (const auto& [k, value] : nonzero[static_cast<std::size_t>(t)]) {
                            sum += static_cast<double>(a[k]) * value;
                        }
                        shrink_[site][shrink_index(adapter, t, r)] = sum;
                    }
                }
            });
        }
    }

    // Scales B by 2^exponent, which is exact on BF16 values, and uploads both factors.
    void upload(int exponent) {
        for (std::size_t site = 0; site < kSites; ++site) {
            for (float& value : b_[site]) { value = std::ldexp(value, exponent); }
            device_a_[site] = to_device_bf16(a_[site]);
            device_b_[site] = to_device_bf16(b_[site]);
        }
    }

    [[nodiscard]] ops::LoraSite site(std::size_t site) const {
        return ops::LoraSite{
            .a                = device_a_[site].p,
            .b                = device_b_[site].p,
            .n                = kIntermediate,
            .k                = kHidden,
            .a_adapter_stride = static_cast<std::size_t>(kStoredRank) * kHidden * 2U,
            .b_adapter_stride = static_cast<std::size_t>(kIntermediate) * kStoredRank * 2U,
        };
    }

    // The FP64 correction of `site`'s output row `row` at token `t` over the leading `rank`.
    [[nodiscard]] double delta(std::size_t site, std::int32_t adapter, std::int32_t row,
                               std::int32_t t, std::int32_t rank) const {
        const float* b = b_[site].data() + (static_cast<std::size_t>(adapter) * kIntermediate +
                                            static_cast<std::size_t>(row)) *
                                               kStoredRank;
        const double* u = shrink_[site].data() + shrink_index(adapter, t, 0);
        double sum      = 0.0;
        for (std::int32_t r = 0; r < rank; ++r) { sum += static_cast<double>(b[r]) * u[r]; }
        return sum;
    }

private:
    [[nodiscard]] std::size_t shrink_index(std::int32_t adapter, std::int32_t t,
                                           std::int32_t r) const {
        return (static_cast<std::size_t>(adapter) * tokens_ + static_cast<std::size_t>(t)) *
                   kStoredRank +
               static_cast<std::size_t>(r);
    }

    std::int32_t tokens_;
    std::array<std::vector<float>, kSites> a_;
    std::array<std::vector<float>, kSites> b_;
    std::array<std::vector<double>, kSites> shrink_;
    std::array<DeviceBuffer, kSites> device_a_;
    std::array<DeviceBuffer, kSites> device_b_;
};

double root_mean_square(std::span<const double> values) {
    long double sum = 0.0L;
    for (const double value : values) { sum += static_cast<long double>(value) * value; }
    return std::sqrt(static_cast<double>(sum / static_cast<long double>(values.size())));
}

// Chooses B's power-of-two scale so adapter 0's gate correction matches the base gate in RMS:
// large enough that a dropped or misrouted correction fails, small enough to keep the output in
// the range the uncorrected criterion was set on.
int matched_exponent(const Factors& factors, const GateUpFp64& base, std::int32_t tokens) {
    std::vector<double> sample;
    for (std::int32_t t = 0; t < tokens; t += std::max(1, tokens / 64)) {
        for (std::int32_t row = 0; row < kIntermediate; row += 61) {
            sample.push_back(factors.delta(0, 0, row, t, kStoredRank));
        }
    }
    const double ratio = root_mean_square(base.gate) / root_mean_square(sample);
    return static_cast<int>(std::lround(std::log2(ratio)));
}

enum class Selectors : std::uint8_t {
    PerColumn,   // one entry per column cycling adapter 1, adapter 0, uncorrected
    Runs,        // one entry per equal run of columns
    AllNegative, // a single negative entry for the whole call
};

struct Scenario {
    const char* name;
    std::int32_t rank;
    std::array<bool, kSites> active;
    Selectors selectors;
};

constexpr std::array<Scenario, 7> kScenarios{{
    {"mixed r64", 64, {true, true}, Selectors::PerColumn},
    {"mixed r32<stored", 32, {true, true}, Selectors::PerColumn},
    {"runs r16<stored", 16, {true, true}, Selectors::Runs},
    {"gate-only r32", 32, {true, false}, Selectors::PerColumn},
    {"up-only r8<stored", 8, {false, true}, Selectors::PerColumn},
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

bool any_active(const Scenario& scenario) { return scenario.active[0] || scenario.active[1]; }

std::vector<std::uint16_t> read_bits(const GuardedDeviceBuffer& buffer, std::size_t elements) {
    std::vector<std::uint16_t> bits(elements);
    buffer.copy_to_host(bits.data(), elements * sizeof(std::uint16_t));
    return bits;
}

std::vector<double> widen(const std::vector<std::uint16_t>& bits) {
    std::vector<double> values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        values[i] = static_cast<double>(bf16_to_f32(bits[i]));
    }
    return values;
}

struct ProfileCase {
    const char* label;
    ActivationCompute compute;
    ops::LinearPolicy policy;
    std::uint32_t seed;
    std::vector<std::int32_t> tokens;
};

int run_case(const ProfileCase& profile_case) {
    const Profile profile{QType::Q4G64_F16S, kGateUp,           kHidden,
                          kIntermediate,     profile_case.seed, profile_case.compute};
    const std::int32_t max_tokens = profile_case.tokens.back();

    const quantized_weight::PackedWeight host_weight =
        quantized_weight::make_patterned_weight(QType::Q4G64_F16S, kGateUp, kHidden, profile.seed);
    const std::vector<std::uint16_t> activation = make_activation(profile, max_tokens);
    const GateUpFp64 base = gate_up_oracle_fp64(profile, host_weight, activation, max_tokens);

    Factors factors(profile.seed * 7U + 11U, activation, max_tokens);
    const int exponent = matched_exponent(factors, base, max_tokens);
    factors.upload(exponent);

    GuardedDeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = host_weight.device_weight(device_weight.data());
    GuardedDeviceBuffer device_x(activation.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(activation.data(), activation.size() * sizeof(std::uint16_t));

    const std::size_t capacity = ops::linear_swiglu_lora_workspace_capacity_bytes(
        QType::Q4G64_F16S, kGateUp, kHidden, profile_case.policy, kStoredRank, 1, max_tokens);
    WorkspaceArena workspace(capacity);
    const ReductionCriterion criterion = tolerance_for(profile_case.compute);

    int failures = 0;
    for (const std::int32_t tokens : profile_case.tokens) {
        const std::size_t elements = static_cast<std::size_t>(kIntermediate) * tokens;
        Tensor x(device_x.data(), DType::BF16, {kHidden, tokens});

        GuardedDeviceBuffer base_out(elements * sizeof(std::uint16_t));
        Tensor base_tensor(base_out.data(), DType::BF16, {kIntermediate, tokens});
        workspace.reset();
        ops::linear_swiglu(x, weight, base_tensor, profile_case.policy, workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "uncorrected LinearSwiGLU");
        const std::vector<std::uint16_t> base_bits = read_bits(base_out, elements);

        for (const Scenario& scenario : kScenarios) {
            const std::string label = std::string(profile_case.label) + " " + scenario.name +
                                      " T=" + std::to_string(tokens);
            const std::vector<std::int32_t> selectors = make_selectors(scenario.selectors, tokens);
            const DeviceBuffer device_selectors       = to_device(selectors);

            ops::LinearSwiGluLora lora;
            lora.group.rank          = scenario.rank;
            lora.group.stored_rank   = kStoredRank;
            lora.group.adapter_count = kAdapters;
            lora.group.site_count    = 2;
            for (std::size_t site = 0; site < kSites; ++site) {
                if (scenario.active[site]) { lora.group.sites[site] = factors.site(site); }
            }
            lora.adapter_index = Tensor(device_selectors.p, DType::I32,
                                        {static_cast<std::int32_t>(selectors.size())});

            GuardedDeviceBuffer out(elements * sizeof(std::uint16_t));
            out.fill(0xff);
            Tensor out_tensor(out.data(), DType::BF16, {kIntermediate, tokens});
            workspace.reset();
            workspace.reset_peak();
            try {
                ops::linear_swiglu(x, weight, lora, out_tensor, profile_case.policy, workspace,
                                   nullptr);
                cuda_check(cudaDeviceSynchronize(), "LinearSwiGLU LoRA");
            } catch (const std::exception& error) {
                std::cerr << label << ": unexpected exception: " << error.what() << '\n';
                ++failures;
                continue;
            }
            failures += out.verify_guards(label);

            const std::size_t expected_peak =
                any_active(scenario)
                    ? ops::linear_swiglu_lora_workspace_capacity_bytes(
                          QType::Q4G64_F16S, kGateUp, kHidden, profile_case.policy, scenario.rank,
                          tokens, tokens)
                    : ops::linear_swiglu_workspace_capacity_bytes(
                          QType::Q4G64_F16S, kGateUp, kHidden, profile_case.policy, tokens, tokens);
            if (workspace.used() != 0 || workspace.peak_used() != expected_peak) {
                std::cerr << label << ": workspace high-water " << workspace.peak_used()
                          << " differs from the exact query " << expected_peak << '\n';
                ++failures;
            }

            const std::vector<std::uint16_t> bits = read_bits(out, elements);
            const std::int32_t span = tokens / static_cast<std::int32_t>(selectors.size());
            const auto adapter_of   = [&](std::int32_t t) {
                return any_active(scenario) ? selectors[static_cast<std::size_t>(t / span)] : -1;
            };

            // Uncorrected columns are the uncorrected Op, bit for bit.
            for (std::int32_t t = 0; t < tokens; ++t) {
                if (adapter_of(t) >= 0) { continue; }
                const std::size_t begin = static_cast<std::size_t>(t) * kIntermediate;
                if (std::memcmp(bits.data() + begin, base_bits.data() + begin,
                                kIntermediate * sizeof(std::uint16_t)) != 0) {
                    std::cerr << label << ": uncorrected column " << t
                              << " differs from the uncorrected Op\n";
                    ++failures;
                    break;
                }
            }
            if (!any_active(scenario) || scenario.selectors == Selectors::AllNegative) { continue; }

            std::vector<double> reference(elements);
            std::vector<double> uncorrected(elements);
            parallel_rows(kIntermediate, [&](std::int32_t row) {
                for (std::int32_t t = 0; t < tokens; ++t) {
                    const std::size_t index    = static_cast<std::size_t>(t) * kIntermediate + row;
                    double gate                = base.gate[index];
                    double up                  = base.up[index];
                    uncorrected[index]         = silu_fp64(gate) * up;
                    const std::int32_t adapter = adapter_of(t);
                    if (adapter >= 0) {
                        if (scenario.active[0]) {
                            gate += factors.delta(0, adapter, row, t, scenario.rank);
                        }
                        if (scenario.active[1]) {
                            up += factors.delta(1, adapter, row, t, scenario.rank);
                        }
                    }
                    reference[index] = silu_fp64(gate) * up;
                }
            });
            const std::vector<double> actual = widen(bits);
            failures += verify_reduction(label, actual, reference, criterion);

            // The correction must be visible to the criterion: the uncorrected formula has to fail
            // it whenever some column is corrected.
            const ReductionStats stats = compute_reduction_stats(
                actual.data(), uncorrected.data(), static_cast<std::int64_t>(elements));
            if (reduction_passes(stats, static_cast<std::int64_t>(elements), criterion)) {
                std::cerr << label << ": the uncorrected formula also passes the criterion\n";
                ++failures;
            }
        }
    }
    failures += device_x.verify_guards(std::string(profile_case.label) + " x");
    failures += device_weight.verify_guards(std::string(profile_case.label) + " weight");
    std::cout << profile_case.label << ": B scale 2^" << exponent << ", "
              << (failures == 0 ? "OK" : "FAIL") << '\n';
    return failures;
}

// A controlled cancellation that separates the expansion profiles. The base weight is exactly zero
// (every group scale is zero), and every column of x holds 1, 2^-10 and 2^-20 at k = 0, 1, 2. The
// gate factors give the shrink u0 = 1 + 2^-10 + 2^-20 and u1 = 1 + 2^-10, and every gate B row is
// (s, -s) for a power of two s, so the exact gate correction is s 2^-20. The up correction is
// exactly 1. Each output is then SiLU(gate correction).
//
// The GEMV expands the FP32 shrink, so it keeps s 2^-20. The tensor-core routes split each shrink
// value into BF16 hi + lo: u0 loses its 2^-20 and the gate correction cancels to zero. Both are
// accepted: each route is held to its own error model, an FP32 dot over the two nonzero products
// for the GEMV and a 2^-16 relative shrink representation for the MMA routes, and the routes are
// never compared with each other. On the GEMV the dropped correction must fail its model, so the
// case proves the GEMV really expands in FP32.
int run_cancellation(const char* label, ops::LinearPolicy policy, std::int32_t tokens) {
    const bool gemv = tokens == 1;
    // |u - (hi + lo)| <= 2^-18 |u|, plus FP32 accumulation; 2^-16 leaves margin. The GEMV's two
    // nonzero FP32 products accumulate with at most 2 u = 2^-23 relative error.
    const double route_relative  = gemv ? std::ldexp(1.0, -23) : std::ldexp(1.0, -16);
    constexpr std::int32_t kRank = 16;

    quantized_weight::PackedWeight host_weight =
        quantized_weight::make_patterned_weight(QType::Q4G64_F16S, kGateUp, kHidden, 1701U);
    std::fill_n(host_weight.payload.begin() +
                    static_cast<std::ptrdiff_t>(host_weight.scale_plane_offset),
                host_weight.scale_plane_bytes, std::uint8_t{0});
    GuardedDeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = host_weight.device_weight(device_weight.data());

    const double x1 = std::ldexp(1.0, -10);
    const double x2 = std::ldexp(1.0, -20);
    std::vector<float> x(static_cast<std::size_t>(tokens) * kHidden, 0.0F);
    for (std::int32_t t = 0; t < tokens; ++t) {
        float* column = x.data() + static_cast<std::size_t>(t) * kHidden;
        column[0]     = 1.0F;
        column[1]     = static_cast<float>(x1);
        column[2]     = static_cast<float>(x2);
    }
    const DeviceBuffer device_x = to_device_bf16(x);

    // A is [stored rank][K]; B is [N][stored rank].
    std::vector<float> gate_a(static_cast<std::size_t>(kStoredRank) * kHidden, 0.0F);
    std::vector<float> up_a(gate_a.size(), 0.0F);
    gate_a[0] = gate_a[1] = gate_a[2] = 1.0F;
    gate_a[kHidden] = gate_a[kHidden + 1] = 1.0F;
    up_a[0]                               = 1.0F;
    std::vector<float> gate_b(static_cast<std::size_t>(kIntermediate) * kStoredRank, 0.0F);
    std::vector<float> up_b(gate_b.size(), 0.0F);
    const auto scale_of = [](std::int32_t row) {
        return std::ldexp((row & 1) != 0 ? -1.0 : 1.0, row % 13 - 6);
    };
    for (std::int32_t row = 0; row < kIntermediate; ++row) {
        const std::size_t at = static_cast<std::size_t>(row) * kStoredRank;
        gate_b[at]           = static_cast<float>(scale_of(row));
        gate_b[at + 1]       = static_cast<float>(-scale_of(row));
        up_b[at]             = 1.0F;
    }
    const DeviceBuffer device_gate_a = to_device_bf16(gate_a);
    const DeviceBuffer device_gate_b = to_device_bf16(gate_b);
    const DeviceBuffer device_up_a   = to_device_bf16(up_a);
    const DeviceBuffer device_up_b   = to_device_bf16(up_b);
    const DeviceBuffer selector      = to_device(std::vector<std::int32_t>{0});

    ops::LinearSwiGluLora lora;
    lora.group.rank          = kRank;
    lora.group.stored_rank   = kStoredRank;
    lora.group.adapter_count = 1;
    lora.group.site_count    = 2;
    lora.group.sites[0] =
        ops::LoraSite{.a = device_gate_a.p, .b = device_gate_b.p, .n = kIntermediate, .k = kHidden};
    lora.group.sites[1] =
        ops::LoraSite{.a = device_up_a.p, .b = device_up_b.p, .n = kIntermediate, .k = kHidden};
    lora.adapter_index = Tensor(selector.p, DType::I32, {1});

    WorkspaceArena workspace(ops::linear_swiglu_lora_workspace_capacity_bytes(
        QType::Q4G64_F16S, kGateUp, kHidden, policy, kRank, tokens, tokens));
    const std::size_t elements = static_cast<std::size_t>(kIntermediate) * tokens;
    GuardedDeviceBuffer out(elements * sizeof(std::uint16_t));
    Tensor x_tensor(device_x.p, DType::BF16, {kHidden, tokens});
    Tensor out_tensor(out.data(), DType::BF16, {kIntermediate, tokens});
    ops::linear_swiglu(x_tensor, weight, lora, out_tensor, policy, workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "LinearSwiGLU LoRA cancellation");
    int failures                          = out.verify_guards(label);
    const std::vector<std::uint16_t> bits = read_bits(out, elements);

    const double u0 = 1.0 + x1 + x2;
    const double u1 = 1.0 + x1;
    double largest  = 0.0;
    int violations  = 0;
    int dropped_ok  = 0;
    for (std::int32_t row = 0; row < kIntermediate; ++row) {
        const double s        = scale_of(row);
        const double expected = silu_fp64(s * x2);
        // |gate| <= 2^-14, where SiLU's slope is within 0.6; the output rounds once to BF16.
        const double bound =
            0.6 * route_relative * std::fabs(s) * (u0 + u1) + std::ldexp(std::fabs(expected), -8);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const double actual = bf16_to_f32(
                bits[static_cast<std::size_t>(t) * kIntermediate + static_cast<std::size_t>(row)]);
            largest = std::max(largest, std::fabs(actual) / std::fabs(expected));
            violations += std::fabs(actual - expected) > bound ? 1 : 0;
            dropped_ok += std::fabs(expected) <= bound ? 1 : 0;
        }
    }
    if (violations != 0) {
        std::cerr << label << ": " << violations << " outputs exceed the route's error model\n";
        ++failures;
    }
    if (gemv && dropped_ok != 0) {
        std::cerr << label << ": a dropped correction passes the GEMV error model\n";
        ++failures;
    }
    failures += device_weight.verify_guards(std::string(label) + " weight");
    std::cout << label << ": max |output / exact| " << largest << ", "
              << (failures == 0 ? "OK" : "FAIL") << '\n';
    return failures;
}

// Call invariance at batched-decode widths under A16Only: an 8-token call, then 2-, 3- and 4-token
// windows of it as calls of their own, every column bit for bit. A decode round runs each lane's
// token as one column of a call as wide as the round. T = 1 takes the GEMV route and is not
// invariant against wider calls; from T = 2 the small-T route contracts every column on its own.
// Selectors cycle adapter 1, adapter 0, uncorrected.
int run_decode_invariance(std::uint32_t seed) {
    constexpr std::int32_t kWidth = 8;
    constexpr std::int32_t kRank  = 16;
    constexpr std::array<std::pair<std::int32_t, std::int32_t>, 7> kWindows{
        {{0, 2}, {1, 2}, {6, 2}, {0, 3}, {2, 3}, {0, 4}, {4, 4}}};

    const quantized_weight::PackedWeight host_weight =
        quantized_weight::make_patterned_weight(QType::Q4G64_F16S, kGateUp, kHidden, seed);
    GuardedDeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = host_weight.device_weight(device_weight.data());

    std::vector<float> x(static_cast<std::size_t>(kWidth) * kHidden);
    fill_uniform(x, seed + 1U, -1.0F, 1.0F);
    round_to_bf16(x);
    std::vector<std::uint16_t> x_bits(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) { x_bits[i] = f32_to_bf16(x[i]); }
    const DeviceBuffer device_x = to_device_bf16(x);
    Factors factors(seed + 2U, x_bits, kWidth);
    factors.upload(-6);

    std::vector<std::int32_t> selectors(kWidth);
    for (std::int32_t t = 0; t < kWidth; ++t) { selectors[static_cast<std::size_t>(t)] = 1 - t % 3; }
    const DeviceBuffer device_selectors = to_device(selectors);

    ops::LinearSwiGluLora lora;
    lora.group.rank          = kRank;
    lora.group.stored_rank   = kStoredRank;
    lora.group.adapter_count = kAdapters;
    lora.group.site_count    = 2;
    lora.group.sites[0]      = factors.site(0);
    lora.group.sites[1]      = factors.site(1);

    WorkspaceArena workspace(ops::linear_swiglu_lora_workspace_capacity_bytes(
        QType::Q4G64_F16S, kGateUp, kHidden, ops::LinearPolicy::A16Only, kRank, 1, kWidth));
    GuardedDeviceBuffer out(static_cast<std::size_t>(kIntermediate) * kWidth * sizeof(std::uint16_t));
    const auto run_window = [&](std::int32_t offset, std::int32_t count) {
        out.fill(0xff);
        const Tensor input(static_cast<std::uint8_t*>(device_x.p) +
                               static_cast<std::size_t>(kHidden) * offset * 2U,
                           DType::BF16, {kHidden, count});
        lora.adapter_index =
            Tensor(static_cast<std::int32_t*>(device_selectors.p) + offset, DType::I32, {count});
        Tensor output(out.data(), DType::BF16, {kIntermediate, count});
        workspace.reset();
        ops::linear_swiglu(input, weight, lora, output, ops::LinearPolicy::A16Only, workspace,
                           nullptr);
        cuda_check(cudaDeviceSynchronize(), "LinearSwiGLU LoRA decode invariance");
        return read_bits(out, static_cast<std::size_t>(kIntermediate) * count);
    };

    const std::vector<std::uint16_t> full = run_window(0, kWidth);
    int failures                          = 0;
    for (const auto& [offset, count] : kWindows) {
        const std::vector<std::uint16_t> part = run_window(offset, count);
        std::size_t differing                 = 0;
        for (std::size_t element = 0; element < part.size(); ++element) {
            differing += part[element] !=
                                 full[static_cast<std::size_t>(kIntermediate) * offset + element]
                             ? 1U
                             : 0U;
        }
        if (differing != 0) {
            std::cerr << "LinearSwiGLU Q4 LoRA decode invariance: tokens " << offset << ".."
                      << offset + count - 1 << " as a " << count << "-token call differ from the "
                      << kWidth << "-token call in " << differing << " of " << part.size()
                      << " values\n";
            ++failures;
        }
    }
    failures += out.verify_guards("LinearSwiGLU Q4 LoRA decode invariance");
    std::cout << "LinearSwiGLU Q4 LoRA decode invariance: " << (failures == 0 ? "OK" : "FAIL")
              << '\n';
    return failures;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        int failures = 0;
        // GEMV at T=1; the small-T MMA (64-column tiles) through 4096; the split-half MMA above.
        failures += run_case({"LinearSwiGLU Q4 LoRA A16",
                              ActivationCompute::A16,
                              ops::LinearPolicy::A16Only,
                              1501U,
                              {1, 2, 7, 33, 64, 65, 129, 4100}});
        // AllowA8 is one INT8 route over every T, in 32-, 64- and 128-column tiles (partial ones
        // here). T=4100 runs as two token slices, so the second slice's selectors and shrink rows
        // are found only through its token offset.
        failures += run_case({"LinearSwiGLU Q4 LoRA A8",
                              ActivationCompute::A8,
                              ops::LinearPolicy::AllowA8,
                              1601U,
                              {1, 2, 33, 129, 300, 513, 4100}});
        // Cancellation on each route: GEMV, small-T MMA, split-half MMA and INT8 (at a narrow and
        // a wide tile).
        failures += run_cancellation("LoRA cancellation GEMV T=1", ops::LinearPolicy::A16Only, 1);
        failures +=
            run_cancellation("LoRA cancellation small-T T=64", ops::LinearPolicy::A16Only, 64);
        failures += run_cancellation("LoRA cancellation split-half T=4100",
                                     ops::LinearPolicy::A16Only, 4100);
        failures += run_cancellation("LoRA cancellation INT8 T=17", ops::LinearPolicy::AllowA8, 17);
        failures +=
            run_cancellation("LoRA cancellation INT8 T=300", ops::LinearPolicy::AllowA8, 300);
        failures += run_decode_invariance(1801U);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearSwiGLU Q4 LoRA correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearSwiGLU Q4 LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
