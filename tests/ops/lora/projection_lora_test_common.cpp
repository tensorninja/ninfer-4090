#include "ops/lora/projection_lora_test_common.h"

#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer::test::projection_lora {
namespace {

constexpr std::int32_t kAdapters   = 2;
constexpr std::int32_t kStoredRank = 64;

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

std::uint64_t mix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// BF16 [tokens][k]: token 0 dense, later tokens eight nonzeros each, so the full-formula oracle
// stays practical at the largest route boundaries.
std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t tokens,
                                           std::uint32_t seed) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * tokens, 0);
    for (std::int32_t column = 0; column < k; ++column) {
        const std::uint64_t mixed = mix64((static_cast<std::uint64_t>(seed) << 32) | column);
        int numerator             = static_cast<int>((mixed >> 48) % 63U) - 31;
        if (numerator == 0) { numerator = 1; }
        x[static_cast<std::size_t>(column)] = f32_to_bf16(static_cast<float>(numerator) * 1.0e-3F);
    }
    for (std::int32_t token = 1; token < tokens; ++token) {
        for (std::int32_t lane = 0; lane < 8; ++lane) {
            const std::uint64_t mixed = mix64((static_cast<std::uint64_t>(seed + 1U) << 32) |
                                              static_cast<std::uint32_t>(token * 8 + lane));
            const auto column = static_cast<std::int32_t>(mixed % static_cast<std::uint64_t>(k));
            int numerator     = static_cast<int>((mixed >> 48) % 31U) - 15;
            if (numerator == 0) { numerator = -1; }
            x[static_cast<std::size_t>(token) * k + column] =
                f32_to_bf16(static_cast<float>(numerator) * 2.0e-2F);
        }
    }
    return x;
}

struct Active {
    std::int32_t token;
    double value;
};

std::vector<std::vector<Active>> by_column(const std::vector<std::uint16_t>& x, std::int32_t k,
                                           std::int32_t tokens) {
    std::vector<std::vector<Active>> columns(static_cast<std::size_t>(k));
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < k; ++c) {
            const std::uint16_t bits = x[static_cast<std::size_t>(t) * k + c];
            if ((bits & 0x7fffU) != 0U) {
                columns[static_cast<std::size_t>(c)].push_back({t, bf16_to_f32(bits)});
            }
        }
    }
    return columns;
}

double rms(std::span<const double> values) {
    long double sum = 0.0L;
    for (const double value : values) { sum += static_cast<long double>(value) * value; }
    return std::sqrt(static_cast<double>(sum / static_cast<long double>(values.size())));
}

// Banked BF16 factors stored at kStoredRank: one A per shrink slot, one B per site. Every stored
// element is nonzero, so a route reading past the call's leading rank fails.
struct Factors {
    std::vector<std::vector<float>> a;  // [slot][adapter][stored][k]
    std::vector<std::vector<float>> b;  // [site][adapter][rows][stored]
    std::vector<std::vector<double>> u; // [slot][adapter][t][stored]
    std::vector<DeviceBuffer> device_a;
    std::vector<DeviceBuffer> device_b;
    std::int32_t tokens = 0;

    [[nodiscard]] double delta(const OpSpec& op, std::int32_t site, std::int32_t adapter,
                               std::int32_t row, std::int32_t t, std::int32_t rank) const {
        const std::int32_t rows = op.sites[static_cast<std::size_t>(site)].rows;
        const float* bp         = b[static_cast<std::size_t>(site)].data() +
                          (static_cast<std::size_t>(adapter) * rows + row) * kStoredRank;
        const double* up =
            u[static_cast<std::size_t>(op.sites[static_cast<std::size_t>(site)].shrink_slot)]
                .data() +
            (static_cast<std::size_t>(adapter) * tokens + t) * kStoredRank;
        double sum = 0.0;
        for (std::int32_t r = 0; r < rank; ++r) { sum += static_cast<double>(bp[r]) * up[r]; }
        return sum;
    }
};

std::int32_t slot_count(const OpSpec& op) {
    std::int32_t slots = 0;
    for (const SiteSpec& site : op.sites) { slots = std::max(slots, site.shrink_slot + 1); }
    return slots;
}

Factors make_factors(const OpSpec& op, const std::vector<std::vector<Active>>& columns,
                     std::int32_t tokens, std::uint32_t seed) {
    Factors f;
    f.tokens                 = tokens;
    const std::int32_t k     = op.input_rows;
    const std::int32_t slots = slot_count(op);
    for (std::int32_t slot = 0; slot < slots; ++slot) {
        std::vector<float> a(static_cast<std::size_t>(kAdapters) * kStoredRank * k);
        fill_uniform(a, seed++, -1.0F, 1.0F);
        round_to_bf16(a);
        std::vector<double> u(static_cast<std::size_t>(kAdapters) * tokens * kStoredRank, 0.0);
        parallel_for(kAdapters * kStoredRank, [&](std::int32_t index) {
            const std::int32_t adapter = index / kStoredRank;
            const std::int32_t r       = index % kStoredRank;
            const float* row = a.data() + (static_cast<std::size_t>(adapter) * kStoredRank + r) * k;
            for (std::int32_t c = 0; c < k; ++c) {
                for (const Active& active : columns[static_cast<std::size_t>(c)]) {
                    u[(static_cast<std::size_t>(adapter) * tokens + active.token) * kStoredRank +
                      r] += static_cast<double>(row[c]) * active.value;
                }
            }
        });
        f.a.push_back(std::move(a));
        f.u.push_back(std::move(u));
    }
    for (const SiteSpec& site : op.sites) {
        std::vector<float> b(static_cast<std::size_t>(kAdapters) * site.rows * kStoredRank);
        fill_uniform(b, seed++, -1.0F, 1.0F);
        round_to_bf16(b);
        f.b.push_back(std::move(b));
    }
    return f;
}

// FP64 base projection of every plane, [plane][t][row].
std::vector<std::vector<double>>
base_oracle(const OpSpec& op, std::span<const quantized_weight::PackedWeight> parents,
            const std::vector<std::vector<Active>>& columns, std::int32_t tokens) {
    std::vector<std::vector<double>> base;
    for (const PlaneSpec& plane : op.planes) {
        std::vector<double> values(static_cast<std::size_t>(plane.rows) * tokens, 0.0);
        const quantized_weight::PackedWeight& weight =
            parents[static_cast<std::size_t>(plane.parent)];
        parallel_for(plane.rows, [&](std::int32_t row) {
            for (std::int32_t c = 0; c < op.input_rows; ++c) {
                const auto& active = columns[static_cast<std::size_t>(c)];
                if (active.empty()) { continue; }
                const double w =
                    quantized_weight::logical_weight_fp64(weight, plane.parent_row + row, c);
                for (const Active& entry : active) {
                    values[static_cast<std::size_t>(entry.token) * plane.rows + row] +=
                        w * entry.value;
                }
            }
        });
        base.push_back(std::move(values));
    }
    return base;
}

enum class Selectors : std::uint8_t { PerColumn, Runs, AllNegative };

struct Scenario {
    std::string name;
    std::int32_t rank;
    std::vector<bool> active;
    Selectors selectors;
};

std::vector<Scenario> scenarios(const OpSpec& op) {
    const std::size_t n = op.sites.size();
    std::vector<Scenario> out{
        {"mixed r64", 64, std::vector<bool>(n, true), Selectors::PerColumn},
        {"mixed r32<stored", 32, std::vector<bool>(n, true), Selectors::PerColumn},
        {"runs r16<stored", 16, std::vector<bool>(n, true), Selectors::Runs},
    };
    if (n > 1) {
        for (std::size_t site = 0; site < n; ++site) {
            std::vector<bool> active(n, false);
            active[site] = true;
            out.push_back({"site " + std::to_string(site) + " only r8<stored", 8, active,
                           Selectors::PerColumn});
        }
    } else {
        out.push_back({"r8<stored", 8, {true}, Selectors::PerColumn});
    }
    out.push_back({"all-negative", 32, std::vector<bool>(n, true), Selectors::AllNegative});
    out.push_back({"no-bank", 32, std::vector<bool>(n, false), Selectors::PerColumn});
    return out;
}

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
        return {1};
    case Selectors::AllNegative:
        return {-1};
    }
    return {};
}

std::vector<std::uint16_t> read_bits(const GuardedDeviceBuffer& buffer, std::size_t elements) {
    std::vector<std::uint16_t> bits(elements);
    buffer.copy_to_host(bits.data(), elements * sizeof(std::uint16_t));
    return bits;
}

// Plane `plane`'s values as FP64 [t][row] from its output's bits.
std::vector<double> plane_values(const OpSpec& op, const PlaneSpec& plane,
                                 const std::vector<std::uint16_t>& bits, std::int32_t tokens) {
    const std::int32_t ld = op.outputs[static_cast<std::size_t>(plane.output)];
    std::vector<double> values(static_cast<std::size_t>(plane.rows) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t row = 0; row < plane.rows; ++row) {
            values[static_cast<std::size_t>(t) * plane.rows + row] =
                bf16_to_f32(bits[static_cast<std::size_t>(t) * ld + plane.output_row + row]);
        }
    }
    return values;
}

bool plane_column_equal(const OpSpec& op, const PlaneSpec& plane,
                        const std::vector<std::uint16_t>& lhs,
                        const std::vector<std::uint16_t>& rhs, std::int32_t t) {
    const std::int32_t ld   = op.outputs[static_cast<std::size_t>(plane.output)];
    const std::size_t begin = static_cast<std::size_t>(t) * ld + plane.output_row;
    return std::memcmp(lhs.data() + begin, rhs.data() + begin,
                       static_cast<std::size_t>(plane.rows) * sizeof(std::uint16_t)) == 0;
}

struct Outputs {
    std::vector<GuardedDeviceBuffer> buffers;
    std::vector<Tensor> tensors;
};

Outputs make_outputs(const OpSpec& op, std::int32_t tokens,
                     const std::vector<std::vector<std::uint16_t>>& residual) {
    Outputs out;
    out.buffers.reserve(op.outputs.size());
    for (std::size_t index = 0; index < op.outputs.size(); ++index) {
        const std::size_t elements = static_cast<std::size_t>(op.outputs[index]) * tokens;
        out.buffers.emplace_back(elements * sizeof(std::uint16_t));
        if (op.residual) {
            out.buffers.back().copy_from_host(residual[index].data(),
                                              elements * sizeof(std::uint16_t));
        } else {
            out.buffers.back().fill(0xff);
        }
        out.tensors.push_back(
            Tensor(out.buffers.back().data(), DType::BF16, {op.outputs[index], tokens}));
    }
    return out;
}

ops::LoraGroup make_group(const OpSpec& op, const Factors& factors, std::int32_t rank,
                          const std::vector<bool>& active) {
    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = kStoredRank;
    group.adapter_count = kAdapters;
    group.site_count    = static_cast<std::int32_t>(op.sites.size());
    for (std::size_t site = 0; site < op.sites.size(); ++site) {
        if (!active[site]) { continue; }
        const SiteSpec& spec = op.sites[site];
        group.sites[site]    = ops::LoraSite{
               .a                = factors.device_a[static_cast<std::size_t>(spec.shrink_slot)].p,
               .b                = factors.device_b[site].p,
               .n                = spec.rows,
               .k                = op.input_rows,
               .a_adapter_stride = static_cast<std::size_t>(kStoredRank) * op.input_rows * 2U,
               .b_adapter_stride = static_cast<std::size_t>(spec.rows) * kStoredRank * 2U,
        };
    }
    return group;
}

// The cancellation scenario of a residual Op at `tokens`: rank 16, per-column selectors, and a
// residual of minus the BF16-rounded oracle output, so a corrected column's exact result is the
// rounding residue of its corrected projection. Corrected columns are held to the criterion (and
// the uncorrected formula must fail it); uncorrected columns are the uncorrected Op bit for bit.
int run_cancellation(const OpSpec& op, std::span<const Weight> device_parents,
                     const ProfileCase& profile, const Tensor& x, std::int32_t tokens,
                     const std::vector<std::vector<double>>& base, const Factors& factors,
                     WorkspaceArena& workspace) {
    constexpr std::int32_t kRank              = 16;
    const std::string label                   = profile.label + " T=" + std::to_string(tokens);
    const std::vector<std::int32_t> selectors = make_selectors(Selectors::PerColumn, tokens);
    const auto adapter_of = [&](std::int32_t t) { return selectors[static_cast<std::size_t>(t)]; };

    // Exact corrected output of every element, and the residual that cancels it.
    std::vector<std::vector<double>> exact(op.planes.size());
    std::vector<std::vector<std::uint16_t>> residual;
    for (const std::int32_t rows : op.outputs) {
        residual.emplace_back(static_cast<std::size_t>(rows) * tokens, 0);
    }
    for (std::size_t p = 0; p < op.planes.size(); ++p) {
        const PlaneSpec& plane = op.planes[p];
        const std::int32_t ld  = op.outputs[static_cast<std::size_t>(plane.output)];
        exact[p].resize(static_cast<std::size_t>(plane.rows) * tokens);
        parallel_for(plane.rows, [&](std::int32_t row) {
            for (std::int32_t t = 0; t < tokens; ++t) {
                const std::size_t index = static_cast<std::size_t>(t) * plane.rows + row;
                double value            = base[p][index];
                if (adapter_of(t) >= 0) {
                    value += factors.delta(op, plane.site, adapter_of(t), plane.site_row_of(row), t,
                                           kRank);
                }
                exact[p][index] = value;
                residual[static_cast<std::size_t>(plane.output)]
                        [static_cast<std::size_t>(t) * ld + plane.output_row + row] =
                            f32_to_bf16(static_cast<float>(-value));
            }
        });
    }

    Outputs base_out = make_outputs(op, tokens, residual);
    workspace.reset();
    op.run(x, device_parents, nullptr, Tensor{}, base_out.tensors, profile.policy, workspace);
    const DeviceBuffer device_selectors = to_device(selectors);
    const ops::LoraGroup group =
        make_group(op, factors, kRank, std::vector<bool>(op.sites.size(), true));
    const Tensor adapter_index(device_selectors.p, DType::I32, {tokens});
    Outputs out = make_outputs(op, tokens, residual);
    workspace.reset();
    op.run(x, device_parents, &group, adapter_index, out.tensors, profile.policy, workspace);
    cuda_check(cudaDeviceSynchronize(), "cancellation Op");

    int failures = 0;
    std::vector<double> actual;
    std::vector<double> reference;
    std::vector<double> uncorrected;
    for (std::size_t p = 0; p < op.planes.size(); ++p) {
        const PlaneSpec& plane = op.planes[p];
        const std::int32_t ld  = op.outputs[static_cast<std::size_t>(plane.output)];
        const auto output      = static_cast<std::size_t>(plane.output);
        const std::vector<std::uint16_t> bits =
            read_bits(out.buffers[output], static_cast<std::size_t>(ld) * tokens);
        const std::vector<std::uint16_t> base_bits =
            read_bits(base_out.buffers[output], static_cast<std::size_t>(ld) * tokens);
        for (std::int32_t t = 0; t < tokens; ++t) {
            if (adapter_of(t) < 0) {
                if (!plane_column_equal(op, plane, bits, base_bits, t)) {
                    std::cerr << label << ": uncorrected column " << t
                              << " differs from the uncorrected Op\n";
                    ++failures;
                }
                continue;
            }
            for (std::int32_t row = 0; row < plane.rows; ++row) {
                const std::size_t element =
                    static_cast<std::size_t>(t) * ld + plane.output_row + row;
                const double r = bf16_to_f32(residual[output][element]);
                const double e = exact[p][static_cast<std::size_t>(t) * plane.rows + row];
                actual.push_back(bf16_to_f32(bits[element]));
                reference.push_back(e + r);
                uncorrected.push_back(base[p][static_cast<std::size_t>(t) * plane.rows + row] + r);
            }
        }
    }
    failures += verify_reduction(label + " cancellation", actual, reference, profile.criterion);
    const ReductionStats stats = compute_reduction_stats(actual.data(), uncorrected.data(),
                                                         static_cast<std::int64_t>(actual.size()));
    if (reduction_passes(stats, static_cast<std::int64_t>(actual.size()), profile.criterion)) {
        std::cerr << label << ": the uncorrected formula also passes the criterion\n";
        ++failures;
    }
    return failures;
}

// A captured decode or verify graph replays across slot occupants: its selectors are device
// resident. Capture the corrected Op at the bank rank with every column on adapter 0, rewrite the
// selectors between replays (mixed adapters and skips, then all negative), and check each replay:
// corrected columns against the oracle, negative columns against the uncorrected Op bit for bit.
int run_graph_replay(const OpSpec& op, std::span<const Weight> device_parents,
                     const ProfileCase& profile, const Tensor& x, std::int32_t tokens,
                     const std::vector<std::vector<double>>& base, const Factors& factors,
                     const std::vector<std::vector<std::uint16_t>>& base_bits,
                     WorkspaceArena& workspace) {
    const std::string label = profile.label + " graph replay T=" + std::to_string(tokens);
    std::vector<std::int32_t> selectors(static_cast<std::size_t>(tokens), 0);
    const DeviceBuffer device_selectors = to_device(selectors);
    const ops::LoraGroup group =
        make_group(op, factors, kStoredRank, std::vector<bool>(op.sites.size(), true));
    const Tensor adapter_index(device_selectors.p, DType::I32, {tokens});
    Outputs out = make_outputs(op, tokens, {});

    cudaStream_t stream  = nullptr;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    workspace.reset();
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCapture");
    op.graph_run(x, device_parents, group, adapter_index, out.tensors, workspace, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");

    int failures = 0;
    const std::array<std::array<std::int32_t, 3>, 3> cycles{{{0, 0, 0}, {1, 0, -1}, {-1, -1, -1}}};
    for (const auto& cycle : cycles) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            selectors[static_cast<std::size_t>(t)] = cycle[static_cast<std::size_t>(t % 3)];
        }
        cuda_check(cudaMemcpy(device_selectors.p, selectors.data(),
                              selectors.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                   "selector rewrite");
        cuda_check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
        cuda_check(cudaStreamSynchronize(stream), "graph replay");
        const std::string replay = label + " selectors {" + std::to_string(cycle[0]) + "," +
                                   std::to_string(cycle[1]) + "," + std::to_string(cycle[2]) + "}";
        std::vector<std::vector<std::uint16_t>> bits;
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            failures += out.buffers[index].verify_guards(replay);
            bits.push_back(read_bits(out.buffers[index],
                                     static_cast<std::size_t>(op.outputs[index]) * tokens));
        }
        std::vector<double> actual;
        std::vector<double> reference;
        std::vector<double> uncorrected;
        for (std::size_t p = 0; p < op.planes.size(); ++p) {
            const PlaneSpec& plane           = op.planes[p];
            const auto output                = static_cast<std::size_t>(plane.output);
            const std::vector<double> values = plane_values(op, plane, bits[output], tokens);
            for (std::int32_t t = 0; t < tokens; ++t) {
                const std::int32_t adapter = selectors[static_cast<std::size_t>(t)];
                if (adapter < 0) {
                    if (!plane_column_equal(op, plane, bits[output], base_bits[output], t)) {
                        std::cerr << replay << ": uncorrected column " << t
                                  << " differs from the uncorrected Op\n";
                        ++failures;
                    }
                    continue;
                }
                for (std::int32_t row = 0; row < plane.rows; ++row) {
                    const std::size_t index = static_cast<std::size_t>(t) * plane.rows + row;
                    actual.push_back(values[index]);
                    uncorrected.push_back(base[p][index]);
                    reference.push_back(base[p][index] + factors.delta(op, plane.site, adapter,
                                                                       plane.site_row_of(row), t,
                                                                       kStoredRank));
                }
            }
        }
        if (actual.empty()) { continue; }
        failures += verify_reduction(replay, actual, reference, profile.criterion);
        const ReductionStats stats = compute_reduction_stats(
            actual.data(), uncorrected.data(), static_cast<std::int64_t>(actual.size()));
        if (reduction_passes(stats, static_cast<std::int64_t>(actual.size()), profile.criterion)) {
            std::cerr << replay << ": the uncorrected formula also passes the criterion\n";
            ++failures;
        }
    }
    cuda_check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return failures;
}

int run_case(const OpSpec& op, std::span<const Weight> device_parents, const ProfileCase& profile,
             const DeviceBuffer& device_x, const std::vector<std::vector<double>>& base,
             const Factors& factors, const std::vector<std::vector<std::uint16_t>>& residual) {
    if (profile.cancellation && !op.residual) {
        throw std::invalid_argument(op.name + ": cancellation needs a residual Op");
    }
    WorkspaceArena workspace(std::max<std::size_t>(
        op.capacity(profile.policy, kStoredRank, 1, profile.tokens.back()), 256));
    int failures = 0;
    for (const std::int32_t tokens : profile.tokens) {
        Tensor x(device_x.p, DType::BF16, {op.input_rows, tokens});
        if (profile.cancellation) {
            failures +=
                run_cancellation(op, device_parents, profile, x, tokens, base, factors, workspace);
            continue;
        }
        // Residual inputs are the per-token prefix of the max-T residual.
        std::vector<std::vector<std::uint16_t>> call_residual;
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            const std::size_t elements = static_cast<std::size_t>(op.outputs[index]) * tokens;
            call_residual.emplace_back(
                residual.empty()
                    ? std::vector<std::uint16_t>{}
                    : std::vector<std::uint16_t>(residual[index].begin(),
                                                 residual[index].begin() +
                                                     static_cast<std::ptrdiff_t>(elements)));
        }

        Outputs base_out = make_outputs(op, tokens, call_residual);
        workspace.reset();
        op.run(x, device_parents, nullptr, Tensor{}, base_out.tensors, profile.policy, workspace);
        cuda_check(cudaDeviceSynchronize(), "uncorrected Op");
        std::vector<std::vector<std::uint16_t>> base_bits;
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            base_bits.push_back(read_bits(base_out.buffers[index],
                                          static_cast<std::size_t>(op.outputs[index]) * tokens));
        }

        for (const Scenario& scenario : scenarios(op)) {
            const std::string label =
                profile.label + " " + scenario.name + " T=" + std::to_string(tokens);
            const bool any = std::any_of(scenario.active.begin(), scenario.active.end(),
                                         [](bool value) { return value; });
            const std::vector<std::int32_t> selectors = make_selectors(scenario.selectors, tokens);
            const DeviceBuffer device_selectors       = to_device(selectors);
            const ops::LoraGroup group = make_group(op, factors, scenario.rank, scenario.active);
            const Tensor adapter_index(device_selectors.p, DType::I32,
                                       {static_cast<std::int32_t>(selectors.size())});

            Outputs out = make_outputs(op, tokens, call_residual);
            workspace.reset();
            workspace.reset_peak();
            try {
                op.run(x, device_parents, &group, adapter_index, out.tensors, profile.policy,
                       workspace);
                cuda_check(cudaDeviceSynchronize(), "corrected Op");
            } catch (const std::exception& error) {
                std::cerr << label << ": unexpected exception: " << error.what() << '\n';
                ++failures;
                continue;
            }
            const std::size_t expected_peak =
                op.capacity(profile.policy, any ? scenario.rank : 0, tokens, tokens);
            if (workspace.used() != 0 || workspace.peak_used() != expected_peak) {
                std::cerr << label << ": workspace high-water " << workspace.peak_used()
                          << " differs from the exact query " << expected_peak << '\n';
                ++failures;
            }
            std::vector<std::vector<std::uint16_t>> bits;
            for (std::size_t index = 0; index < op.outputs.size(); ++index) {
                failures += out.buffers[index].verify_guards(label);
                bits.push_back(read_bits(out.buffers[index],
                                         static_cast<std::size_t>(op.outputs[index]) * tokens));
            }

            const std::int32_t span = tokens / static_cast<std::int32_t>(selectors.size());
            const auto adapter_of   = [&](std::int32_t t) {
                return selectors[static_cast<std::size_t>(t / span)];
            };

            // Uncorrected columns, and planes whose site is inactive, are the uncorrected Op bit
            // for bit.
            for (const PlaneSpec& plane : op.planes) {
                const bool corrected = scenario.active[static_cast<std::size_t>(plane.site)];
                for (std::int32_t t = 0; t < tokens; ++t) {
                    if (corrected && adapter_of(t) >= 0) { continue; }
                    if (!plane_column_equal(op, plane, bits[static_cast<std::size_t>(plane.output)],
                                            base_bits[static_cast<std::size_t>(plane.output)], t)) {
                        std::cerr << label << ": uncorrected column " << t << " of plane at output "
                                  << plane.output << " row " << plane.output_row
                                  << " differs from the uncorrected Op\n";
                        ++failures;
                        break;
                    }
                }
            }
            if (!any || scenario.selectors == Selectors::AllNegative) { continue; }

            std::vector<double> actual_all;
            std::vector<double> uncorrected_all;
            for (std::size_t p = 0; p < op.planes.size(); ++p) {
                const PlaneSpec& plane = op.planes[p];
                if (!scenario.active[static_cast<std::size_t>(plane.site)]) { continue; }
                const std::size_t elements = static_cast<std::size_t>(plane.rows) * tokens;
                std::vector<double> reference(elements);
                std::vector<double> uncorrected(elements);
                const std::int32_t ld = op.outputs[static_cast<std::size_t>(plane.output)];
                parallel_for(plane.rows, [&](std::int32_t row) {
                    for (std::int32_t t = 0; t < tokens; ++t) {
                        const std::size_t index = static_cast<std::size_t>(t) * plane.rows + row;
                        double value            = base[p][index];
                        if (op.residual) {
                            value +=
                                bf16_to_f32(call_residual[static_cast<std::size_t>(plane.output)]
                                                         [static_cast<std::size_t>(t) * ld +
                                                          plane.output_row + row]);
                        }
                        uncorrected[index]         = value;
                        const std::int32_t adapter = adapter_of(t);
                        if (adapter >= 0) {
                            value += factors.delta(op, plane.site, adapter, plane.site_row_of(row),
                                                   t, scenario.rank);
                        }
                        reference[index] = value;
                    }
                });
                const std::vector<double> actual =
                    plane_values(op, plane, bits[static_cast<std::size_t>(plane.output)], tokens);
                failures += verify_reduction(label + " plane " + std::to_string(p), actual,
                                             reference, profile.criterion);
                actual_all.insert(actual_all.end(), actual.begin(), actual.end());
                uncorrected_all.insert(uncorrected_all.end(), uncorrected.begin(),
                                       uncorrected.end());
            }
            // The correction must be visible to the criterion.
            const ReductionStats stats =
                compute_reduction_stats(actual_all.data(), uncorrected_all.data(),
                                        static_cast<std::int64_t>(actual_all.size()));
            if (reduction_passes(stats, static_cast<std::int64_t>(actual_all.size()),
                                 profile.criterion)) {
                std::cerr << label << ": the uncorrected formula also passes the criterion\n";
                ++failures;
            }
        }
        if (op.graph_run && !op.residual) {
            failures += run_graph_replay(op, device_parents, profile, x, tokens, base, factors,
                                         base_bits, workspace);
        }
    }
    std::cout << profile.label << ": " << (failures == 0 ? "OK" : "FAIL") << '\n';
    return failures;
}

} // namespace

int run(const OpSpec& op, std::span<const ParentSpec> parent_specs,
        std::span<const ProfileCase> cases, std::uint32_t seed) {
    std::int32_t max_tokens = 1;
    for (const ProfileCase& profile : cases) {
        max_tokens = std::max(max_tokens, profile.tokens.back());
    }

    std::vector<quantized_weight::PackedWeight> parents;
    std::vector<GuardedDeviceBuffer> parent_buffers;
    std::vector<Weight> device_parents;
    parent_buffers.reserve(parent_specs.size());
    for (const ParentSpec& spec : parent_specs) {
        parents.push_back(quantized_weight::make_patterned_weight(spec.qtype, spec.rows,
                                                                  op.input_rows, spec.seed));
        parent_buffers.emplace_back(parents.back().payload.size());
        parent_buffers.back().copy_from_host(parents.back().payload.data(),
                                             parents.back().payload.size());
        device_parents.push_back(parents.back().device_weight(parent_buffers.back().data()));
    }

    const std::vector<std::uint16_t> activation = make_activation(op.input_rows, max_tokens, seed);
    const auto columns                          = by_column(activation, op.input_rows, max_tokens);
    const std::vector<std::vector<double>> base = base_oracle(op, parents, columns, max_tokens);
    Factors factors = make_factors(op, columns, max_tokens, seed * 7U + 11U);

    // B's power-of-two scale makes site 0's correction match its planes' base projection in RMS:
    // large enough that a dropped or misrouted correction fails, small enough to keep the outputs
    // in the range the uncorrected criterion was set on.
    std::vector<double> base_sample;
    std::vector<double> delta_sample;
    for (std::size_t p = 0; p < op.planes.size(); ++p) {
        const PlaneSpec& plane = op.planes[p];
        if (plane.site != 0) { continue; }
        for (std::int32_t t = 0; t < max_tokens; t += std::max(1, max_tokens / 64)) {
            for (std::int32_t row = 0; row < plane.rows; row += 61) {
                base_sample.push_back(base[p][static_cast<std::size_t>(t) * plane.rows + row]);
                delta_sample.push_back(
                    factors.delta(op, 0, 0, plane.site_row_of(row), t, kStoredRank));
            }
        }
    }
    const double base_rms = rms(base_sample);
    const int exponent    = static_cast<int>(std::lround(std::log2(base_rms / rms(delta_sample))));
    for (std::size_t site = 0; site < factors.b.size(); ++site) {
        for (float& value : factors.b[site]) { value = std::ldexp(value, exponent); }
        factors.device_b.push_back(to_device_bf16(factors.b[site]));
    }
    for (const std::vector<float>& a : factors.a) { factors.device_a.push_back(to_device_bf16(a)); }
    const DeviceBuffer device_x = to_device(activation);

    // Residual inputs at the base projection's scale.
    std::vector<std::vector<std::uint16_t>> residual;
    if (op.residual) {
        const int residual_exponent = static_cast<int>(std::lround(std::log2(base_rms)));
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            std::vector<float> values(static_cast<std::size_t>(op.outputs[index]) * max_tokens);
            fill_uniform(values, seed + 97U + static_cast<std::uint32_t>(index), -1.0F, 1.0F);
            std::vector<std::uint16_t> bits(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                bits[i] = f32_to_bf16(std::ldexp(values[i], residual_exponent));
            }
            residual.push_back(std::move(bits));
        }
    }

    int failures = 0;
    for (const ProfileCase& profile : cases) {
        failures += run_case(op, device_parents, profile, device_x, base, factors, residual);
    }
    for (std::size_t index = 0; index < parent_buffers.size(); ++index) {
        failures += parent_buffers[index].verify_guards(op.name + " parent");
    }
    std::cout << op.name << ": B scale 2^" << exponent << ", " << (failures == 0 ? "OK" : "FAIL")
              << '\n';
    return failures;
}

int run_call_invariance(const OpSpec& op, std::span<const ParentSpec> parent_specs,
                        ops::LinearPolicy policy, std::int32_t width,
                        std::span<const Window> windows, bool corrected, std::uint32_t seed) {
    constexpr std::int32_t kRank = 16;
    const std::int32_t k         = op.input_rows;

    std::vector<GuardedDeviceBuffer> parent_buffers;
    std::vector<Weight> parents;
    parent_buffers.reserve(parent_specs.size());
    for (const ParentSpec& spec : parent_specs) {
        const auto packed =
            quantized_weight::make_patterned_weight(spec.qtype, spec.rows, k, spec.seed);
        parent_buffers.emplace_back(packed.payload.size());
        parent_buffers.back().copy_from_host(packed.payload.data(), packed.payload.size());
        parents.push_back(packed.device_weight(parent_buffers.back().data()));
    }

    std::vector<float> x(static_cast<std::size_t>(k) * width);
    fill_uniform(x, seed, -1.0F, 1.0F);
    const DeviceBuffer device_x = to_device_bf16(x);

    // Factors scaled so a correction is a visible fraction of the projection.
    std::vector<DeviceBuffer> device_a;
    std::vector<DeviceBuffer> device_b;
    for (std::int32_t slot = 0; slot < slot_count(op); ++slot) {
        std::vector<float> a(static_cast<std::size_t>(kAdapters) * kStoredRank * k);
        fill_uniform(a, seed + 1U + static_cast<std::uint32_t>(slot), -0.02F, 0.02F);
        device_a.push_back(to_device_bf16(a));
    }
    for (std::size_t site = 0; site < op.sites.size(); ++site) {
        std::vector<float> b(static_cast<std::size_t>(kAdapters) * op.sites[site].rows *
                             kStoredRank);
        fill_uniform(b, seed + 17U + static_cast<std::uint32_t>(site), -0.5F, 0.5F);
        device_b.push_back(to_device_bf16(b));
    }
    ops::LoraGroup group;
    group.rank          = kRank;
    group.stored_rank   = kStoredRank;
    group.adapter_count = kAdapters;
    group.site_count    = static_cast<std::int32_t>(op.sites.size());
    for (std::size_t site = 0; site < op.sites.size(); ++site) {
        const SiteSpec& spec = op.sites[site];
        group.sites[site]    = ops::LoraSite{
               .a                = device_a[static_cast<std::size_t>(spec.shrink_slot)].p,
               .b                = device_b[site].p,
               .n                = spec.rows,
               .k                = k,
               .a_adapter_stride = static_cast<std::size_t>(kStoredRank) * k * 2U,
               .b_adapter_stride = static_cast<std::size_t>(spec.rows) * kStoredRank * 2U,
        };
    }
    const DeviceBuffer device_selectors = to_device(make_selectors(Selectors::PerColumn, width));

    WorkspaceArena workspace(
        std::max<std::size_t>(op.capacity(policy, corrected ? kRank : 0, 1, width), 256));
    std::vector<GuardedDeviceBuffer> buffers;
    buffers.reserve(op.outputs.size());
    // A residual Op accumulates into its output: every call starts each column from the same
    // BF16 residual, so a window's columns start where the full call's did.
    std::vector<std::vector<std::uint16_t>> residuals;
    for (std::size_t index = 0; index < op.outputs.size(); ++index) {
        const std::size_t elements = static_cast<std::size_t>(op.outputs[index]) * width;
        buffers.emplace_back(elements * sizeof(std::uint16_t));
        if (op.residual) {
            std::vector<float> values(elements);
            fill_uniform(values, seed + 97U + static_cast<std::uint32_t>(index), -1.0F, 1.0F);
            std::vector<std::uint16_t> bits(elements);
            for (std::size_t element = 0; element < elements; ++element) {
                bits[element] = f32_to_bf16(values[element]);
            }
            residuals.push_back(std::move(bits));
        }
    }

    // Runs tokens [offset, offset + count) as one call; returns every output's bits.
    const auto run_window = [&](std::int32_t offset, std::int32_t count) {
        std::vector<Tensor> outputs;
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            if (op.residual) {
                const std::size_t rows = static_cast<std::size_t>(op.outputs[index]);
                buffers[index].copy_from_host(residuals[index].data() + rows * offset,
                                              rows * count * sizeof(std::uint16_t));
            } else {
                buffers[index].fill(0xff);
            }
            outputs.push_back(
                Tensor(buffers[index].data(), DType::BF16, {op.outputs[index], count}));
        }
        const Tensor input(static_cast<std::uint8_t*>(device_x.p) +
                               static_cast<std::size_t>(k) * offset * 2U,
                           DType::BF16, {k, count});
        const Tensor adapter_index(static_cast<std::int32_t*>(device_selectors.p) + offset,
                                   DType::I32, {count});
        workspace.reset();
        op.run(input, parents, corrected ? &group : nullptr, adapter_index, outputs, policy,
               workspace);
        cuda_check(cudaDeviceSynchronize(), "invariance Op");
        std::vector<std::vector<std::uint16_t>> bits;
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            bits.push_back(
                read_bits(buffers[index], static_cast<std::size_t>(op.outputs[index]) * count));
        }
        return bits;
    };

    const std::string label = op.name + (corrected ? " corrected" : "") + " call invariance";
    const std::vector<std::vector<std::uint16_t>> full = run_window(0, width);
    int failures                                       = 0;
    for (const Window& window : windows) {
        const std::vector<std::vector<std::uint16_t>> part =
            run_window(window.offset, window.width);
        for (std::size_t index = 0; index < op.outputs.size(); ++index) {
            const std::size_t rows = static_cast<std::size_t>(op.outputs[index]);
            const std::uint16_t* expected =
                full[index].data() + rows * static_cast<std::size_t>(window.offset);
            std::size_t differing = 0;
            for (std::size_t element = 0; element < part[index].size(); ++element) {
                differing += part[index][element] != expected[element] ? 1U : 0U;
            }
            if (differing != 0) {
                std::cerr << label << ": output " << index << " tokens " << window.offset << ".."
                          << window.offset + window.width - 1 << " as a " << window.width
                          << "-token call differ from the " << width << "-token call in "
                          << differing << " of " << part[index].size() << " values\n";
                ++failures;
            }
        }
    }
    for (std::size_t index = 0; index < buffers.size(); ++index) {
        failures += buffers[index].verify_guards(label + " output");
    }
    std::cout << label << ": " << (failures == 0 ? "OK" : "FAIL") << '\n';
    return failures;
}

} // namespace ninfer::test::projection_lora
