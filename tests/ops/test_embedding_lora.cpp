// Embedding's LoRA form on the registered W8 table [248320,5120] against the FP64 oracle
// decode(row)[d] + B[a][d, :r] . A[a][:r, id], from exactly decoded codes and BF16 factors stored
// at rank 64 with every element nonzero (a kernel reading past the leading rank fails). Checks:
// corrected tokens meet the quantized embedding criterion and the uncorrected formula fails it;
// negative selectors and no-bank calls are the uncorrected embedding bit for bit; every token's
// bits equal a one-token call with the same id and selector (call width and column invariance);
// a graph captured with every token on adapter 0 replays across selector rewrites.

#include "ninfer/ops/embedding.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kVocab      = 248320;
constexpr std::int32_t kD          = 5120;
constexpr std::int32_t kAdapters   = 2;
constexpr std::int32_t kStoredRank = 64;

struct Fixture {
    quantized_weight::PackedWeight packed;
    std::unique_ptr<GuardedDeviceBuffer> payload;
    Weight table;
    std::vector<float> a; // [adapter][stored][vocab]
    std::vector<float> b; // [adapter][d][stored]
    DeviceBuffer device_a;
    DeviceBuffer device_b;
    PointwiseCriterion criterion{};

    [[nodiscard]] double base(std::int32_t id, std::int32_t d) const {
        return quantized_weight::logical_weight_fp64(packed, id, d);
    }

    [[nodiscard]] double delta(std::int32_t adapter, std::int32_t id, std::int32_t d,
                               std::int32_t rank) const {
        double sum = 0.0;
        for (std::int32_t r = 0; r < rank; ++r) {
            sum += static_cast<double>(
                       b[(static_cast<std::size_t>(adapter) * kD + d) * kStoredRank + r]) *
                   a[(static_cast<std::size_t>(adapter) * kStoredRank + r) * kVocab + id];
        }
        return sum;
    }

    [[nodiscard]] ops::LoraGroup group(std::int32_t rank, bool active) const {
        ops::LoraGroup g;
        g.rank          = rank;
        g.stored_rank   = kStoredRank;
        g.adapter_count = kAdapters;
        g.site_count    = 1;
        if (active) {
            g.sites[0] = ops::LoraSite{
                .a                = device_a.p,
                .b                = device_b.p,
                .n                = kD,
                .k                = kVocab,
                .a_adapter_stride = static_cast<std::size_t>(kStoredRank) * kVocab * 2U,
                .b_adapter_stride = static_cast<std::size_t>(kD) * kStoredRank * 2U,
            };
        }
        return g;
    }
};

std::vector<std::uint16_t> guarded_to_host(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<std::uint16_t> result(count);
    buffer.copy_to_host(result.data(), count * sizeof(std::uint16_t));
    return result;
}

std::vector<std::int32_t> make_ids(std::int32_t tokens) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        ids[static_cast<std::size_t>(t)] =
            t == 0 ? kVocab - 1
                   : (t == 1 ? 0 : static_cast<std::int32_t>((t * 104729LL + 17) % kVocab));
    }
    if (tokens > 4) { ids[3] = ids[2]; } // a repeated id under a different selector
    return ids;
}

std::vector<std::uint16_t> run(const Fixture& f, const std::vector<std::int32_t>& ids,
                               const ops::LoraGroup* group,
                               const std::vector<std::int32_t>& selectors) {
    const auto tokens               = static_cast<std::int32_t>(ids.size());
    const DeviceBuffer device_ids   = to_device(ids);
    const DeviceBuffer device_index = to_device(selectors);
    GuardedDeviceBuffer out(static_cast<std::size_t>(kD) * tokens * 2U);
    out.fill(0xff);
    Tensor ids_tensor(device_ids.p, DType::I32, {tokens});
    Tensor out_tensor(out.data(), DType::BF16, {kD, tokens});
    if (group == nullptr) {
        ops::embedding(ids_tensor, f.table, out_tensor, nullptr);
    } else {
        const Tensor index(device_index.p, DType::I32,
                           {static_cast<std::int32_t>(selectors.size())});
        ops::embedding(ids_tensor, f.table, ops::EmbeddingLora{*group, index}, out_tensor, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "embedding");
    if (out.verify_guards("embedding LoRA output") != 0) {
        throw std::runtime_error("embedding LoRA wrote outside its output");
    }
    return guarded_to_host(out, static_cast<std::size_t>(kD) * tokens);
}

// Corrected tokens against the oracle (and the uncorrected formula must fail); negative tokens
// against the base bits.
int verify(const Fixture& f, const std::string& label, const std::vector<std::int32_t>& ids,
           const std::vector<std::int32_t>& selectors, std::int32_t rank,
           const std::vector<std::uint16_t>& bits, const std::vector<std::uint16_t>& base_bits) {
    const auto tokens       = static_cast<std::int32_t>(ids.size());
    const std::int32_t span = tokens / static_cast<std::int32_t>(selectors.size());
    int failures            = 0;
    std::vector<double> actual;
    std::vector<double> reference;
    std::vector<double> uncorrected;
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::int32_t adapter = selectors[static_cast<std::size_t>(t / span)];
        const std::size_t begin    = static_cast<std::size_t>(t) * kD;
        if (adapter < 0) {
            if (std::memcmp(bits.data() + begin, base_bits.data() + begin, kD * 2U) != 0) {
                std::cerr << label << ": uncorrected token " << t << " differs from the base\n";
                ++failures;
            }
            continue;
        }
        const std::int32_t id = ids[static_cast<std::size_t>(t)];
        for (std::int32_t d = 0; d < kD; ++d) {
            const double base = f.base(id, d);
            actual.push_back(bf16_to_f32(bits[begin + d]));
            uncorrected.push_back(base);
            reference.push_back(base + f.delta(adapter, id, d, rank));
        }
    }
    if (actual.empty()) { return failures; }
    failures += verify_pointwise(label, actual, reference, f.criterion);
    const PointwiseStats stats = compute_pointwise_stats(
        actual.data(), uncorrected.data(), static_cast<std::int64_t>(actual.size()), f.criterion);
    if (pointwise_passes(stats, static_cast<std::int64_t>(actual.size()))) {
        std::cerr << label << ": the uncorrected formula also passes the criterion\n";
        ++failures;
    }
    return failures;
}

std::vector<std::int32_t> cycle(std::int32_t tokens) {
    std::vector<std::int32_t> selectors(static_cast<std::size_t>(tokens));
    constexpr std::array<std::int32_t, 3> kCycle{1, 0, -1};
    for (std::int32_t t = 0; t < tokens; ++t) {
        selectors[static_cast<std::size_t>(t)] = kCycle[static_cast<std::size_t>(t % 3)];
    }
    return selectors;
}

int run_tokens(const Fixture& f, std::int32_t tokens) {
    const std::vector<std::int32_t> ids        = make_ids(tokens);
    const std::vector<std::uint16_t> base_bits = run(f, ids, nullptr, {});
    int failures                               = 0;

    struct Scenario {
        const char* name;
        std::int32_t rank;
        bool active;
        std::vector<std::int32_t> selectors;
    };

    const std::vector<Scenario> scenarios{
        {"mixed r64", 64, true, cycle(tokens)},
        {"mixed r32<stored", 32, true, cycle(tokens)},
        {"uniform r16<stored", 16, true, {1}},
        {"r8<stored", 8, true,
         tokens % 2 == 0 ? std::vector<std::int32_t>{-1, 0} : std::vector<std::int32_t>{0}},
        {"all-negative", 32, true, {-1}},
        {"no-bank", 32, false, cycle(tokens)},
    };
    for (const Scenario& scenario : scenarios) {
        const std::string label =
            std::string("embedding W8 LoRA ") + scenario.name + " T=" + std::to_string(tokens);
        const ops::LoraGroup group            = f.group(scenario.rank, scenario.active);
        const std::vector<std::uint16_t> bits = run(f, ids, &group, scenario.selectors);
        if (!scenario.active) {
            if (bits != base_bits) {
                std::cerr << label << ": a no-bank call differs from the base\n";
                ++failures;
            }
            continue;
        }
        failures += verify(f, label, ids, scenario.selectors, scenario.rank, bits, base_bits);

        // Every token equals a one-token call with its id and selector.
        if (scenario.selectors.size() == static_cast<std::size_t>(tokens)) {
            for (std::int32_t t = 0; t < tokens; ++t) {
                const std::vector<std::uint16_t> single =
                    run(f, {ids[static_cast<std::size_t>(t)]}, &group,
                        {scenario.selectors[static_cast<std::size_t>(t)]});
                if (std::memcmp(single.data(), bits.data() + static_cast<std::size_t>(t) * kD,
                                kD * 2U) != 0) {
                    std::cerr << label << ": token " << t << " differs from its one-token call\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    return failures;
}

// Capture with every token on adapter 0, then rewrite the selectors between replays.
int run_graph(const Fixture& f, std::int32_t tokens) {
    const std::vector<std::int32_t> ids        = make_ids(tokens);
    const std::vector<std::uint16_t> base_bits = run(f, ids, nullptr, {});
    std::vector<std::int32_t> selectors(static_cast<std::size_t>(tokens), 0);
    const DeviceBuffer device_ids   = to_device(ids);
    const DeviceBuffer device_index = to_device(selectors);
    GuardedDeviceBuffer out(static_cast<std::size_t>(kD) * tokens * 2U);
    Tensor ids_tensor(device_ids.p, DType::I32, {tokens});
    Tensor out_tensor(out.data(), DType::BF16, {kD, tokens});
    const Tensor index(device_index.p, DType::I32, {tokens});
    const ops::LoraGroup group = f.group(kStoredRank, true);

    cudaStream_t stream  = nullptr;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    ops::embedding(ids_tensor, f.table, ops::EmbeddingLora{group, index}, out_tensor, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    int failures = 0;
    for (const std::vector<std::int32_t>& replay :
         {std::vector<std::int32_t>(static_cast<std::size_t>(tokens), 0), cycle(tokens),
          std::vector<std::int32_t>(static_cast<std::size_t>(tokens), -1)}) {
        cuda_check(
            cudaMemcpy(device_index.p, replay.data(), replay.size() * 4U, cudaMemcpyHostToDevice),
            "selector rewrite");
        cuda_check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
        cuda_check(cudaStreamSynchronize(stream), "graph replay");
        failures += out.verify_guards("embedding LoRA graph");
        const std::vector<std::uint16_t> bits =
            guarded_to_host(out, static_cast<std::size_t>(kD) * tokens);
        failures += verify(f, "embedding W8 LoRA graph replay T=" + std::to_string(tokens), ids,
                           replay, kStoredRank, bits, base_bits);
    }
    cuda_check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return failures;
}

// Both W8 routes refuse an output that is not 16-byte aligned before launching.
int run_misaligned(const Fixture& f) {
    const std::vector<std::int32_t> ids{0, 1};
    const std::vector<std::int32_t> selectors{0};
    const DeviceBuffer device_ids   = to_device(ids);
    const DeviceBuffer device_index = to_device(selectors);
    GuardedDeviceBuffer out((static_cast<std::size_t>(kD) * 2U + 1U) * 2U);
    Tensor ids_tensor(device_ids.p, DType::I32, {2});
    Tensor out_tensor(static_cast<std::uint16_t*>(out.data()) + 1, DType::BF16, {kD, 2});
    const Tensor index(device_index.p, DType::I32, {1});
    const ops::LoraGroup group = f.group(kStoredRank, true);
    int failures               = 0;
    for (const bool adapted : {false, true}) {
        bool rejected = false;
        try {
            if (adapted) {
                ops::embedding(ids_tensor, f.table, ops::EmbeddingLora{group, index}, out_tensor,
                               nullptr);
            } else {
                ops::embedding(ids_tensor, f.table, out_tensor, nullptr);
            }
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) {
            std::cerr << "embedding W8 " << (adapted ? "LoRA" : "base")
                      << ": a misaligned output was accepted\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    try {
        if (test::cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        Fixture f;
        f.packed  = quantized_weight::make_patterned_weight(QType::W8G32_F16S, kVocab, kD, 811U);
        f.payload = std::make_unique<GuardedDeviceBuffer>(f.packed.payload.size());
        f.payload->copy_from_host(f.packed.payload.data(), f.packed.payload.size());
        f.table = f.packed.device_weight(f.payload->data());

        f.a.resize(static_cast<std::size_t>(kAdapters) * kStoredRank * kVocab);
        f.b.resize(static_cast<std::size_t>(kAdapters) * kD * kStoredRank);
        fill_uniform(f.a, 813U, -1.0F, 1.0F);
        fill_uniform(f.b, 817U, -1.0F, 1.0F);
        for (float& value : f.a) {
            if (value == 0.0F) { value = 0.5F; }
        }
        for (float& value : f.b) {
            if (value == 0.0F) { value = 0.5F; }
        }
        round_to_bf16(f.a);
        round_to_bf16(f.b);

        // Scale B by a power of two so the correction matches the rows in RMS: a dropped or
        // misrouted correction fails, and the outputs stay in the table's range.
        const std::vector<std::int32_t> sample = make_ids(64);
        long double base_sq                    = 0.0L;
        long double delta_sq                   = 0.0L;
        for (const std::int32_t id : sample) {
            for (std::int32_t d = 0; d < kD; d += 37) {
                base_sq += std::pow(static_cast<long double>(f.base(id, d)), 2);
                delta_sq += std::pow(static_cast<long double>(f.delta(0, id, d, kStoredRank)), 2);
            }
        }
        const double base_rms = std::sqrt(static_cast<double>(base_sq));
        const int exponent    = static_cast<int>(
            std::lround(std::log2(base_rms / std::sqrt(static_cast<double>(delta_sq)))));
        for (float& value : f.b) { value = std::ldexp(value, exponent); }
        f.device_a = to_device_bf16(f.a);
        f.device_b = to_device_bf16(f.b);
        // A corrected value is an arbitrary FP32 sum rounded once to BF16, so its relative error
        // reaches half a BF16 step, 2^-8 (row values alone, code * scale, stay below the 3.8e-3 of
        // the uncorrected criterion). The absolute floor, 1e-4 of the rows' RMS, covers the FP32
        // dot's rounding where a correction cancels its row; a dropped correction, as large as
        // the row, exceeds it by orders of magnitude.
        const double row_rms =
            base_rms / std::sqrt(static_cast<double>(sample.size() * (kD / 37 + 1)));
        f.criterion = PointwiseCriterion{1.0e-4 * row_rms, 1.0 / 256.0};

        int failures = 0;
        for (const std::int32_t tokens : {1, 5, 48, 300}) { failures += run_tokens(f, tokens); }
        failures += run_graph(f, 8);
        failures += run_graph(f, 48);
        failures += run_misaligned(f);
        failures += f.payload->verify_guards("embedding LoRA table");
        std::cout << "embedding W8 LoRA: B scale 2^" << exponent << ", "
                  << (failures == 0 ? "OK" : "FAIL") << '\n';
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "embedding LoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
