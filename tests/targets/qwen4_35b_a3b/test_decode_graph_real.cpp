// Qwen4-35B-A3B decode rounds on the real artifact, driven through the family Program:
//
//   graph == eager  Greedy decode of one lane replayed from CUDA Graphs reproduces the eager
//                   rounds bit for bit (tokens and every step's logits) over 300 steps whose
//                   frontier crosses the 2,048-position profile boundary, on rk4v4 and BF16 KV.
//   lane isolation  A lane's greedy decode does not depend on its lane index, on which other
//                   lanes are active or what they hold, or on a neighbour prefilling mid-decode:
//                   bitwise within one batch width. Across widths (B=1 vs B=8) the routes differ,
//                   so on a shared context their mean KL must stay within the checkpoint's
//                   BF16 noise floor; the first token difference and its top-1 margin are
//                   reported.
//
//   ninfer_qwen4_35b_a3b_decode_graph_real_test [isolation | bench CONTEXT STEPS [eager]]
//
// The bench mode times decode rounds (graphs, or eager with `eager`) at B = 1, 2, 4, 6 and 8 with
// every lane at CONTEXT prompt tokens (rk4v4) and prints tokens/s per round size; it asserts
// nothing.
//
// Reads NINFER_QWEN4_35B_A3B_WEIGHTS; skips (77) without it.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "targets/qwen4/impl/runtime/api_impl.h"
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::TokenId;
using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;
namespace family = ninfer::targets::qwen4;
using Program    = family::detail::ProgramImpl<Variant>;

constexpr int kSkip   = 77;
constexpr int kDomain = TextConfig::token_domain;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Deterministic prompt ids in the ordinary-text vocabulary range.
std::vector<TokenId> prompt(std::uint32_t seed, std::size_t length) {
    std::vector<TokenId> out(length);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL * (seed + 1U);
    for (TokenId& id : out) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        id    = static_cast<TokenId>((state >> 33) % 150000U) + 1000;
    }
    return out;
}

struct Model {
    ninfer::DeviceContext device{0};
    ninfer::artifact::Reader reader;
    std::unique_ptr<Package::LoadedModel> loaded;

    explicit Model(const std::filesystem::path& path) : reader(path) {
        ninfer::EngineOptions options;
        options.max_context     = 4096;
        options.max_concurrency = 1;
        options.prefill_chunk   = 2048;
        options.vision_mode     = ninfer::VisionMode::Off;
        ninfer::artifact::Binder binder(reader);
        auto plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
        auto materialized =
            ninfer::artifact::materialize(reader, plan.materialization(), device, nullptr);
        loaded = Package::construct_loaded_model(std::move(plan), std::move(materialized));
    }

    // A Program with every KV page group the planner allows.
    std::unique_ptr<Program> program(ninfer::KvCacheStorage kv, std::uint32_t lanes,
                                     std::uint32_t context, bool graphs) {
        ninfer::EngineOptions options;
        options.max_context     = context;
        options.max_concurrency = lanes;
        options.prefill_chunk   = 2048;
        options.kv_cache        = kv;
        options.vision_mode     = ninfer::VisionMode::Off;
        options.use_cuda_graph  = graphs;
        auto planner = family::make_sequence_planner<Variant>(device, options);
        const std::uint32_t groups = planner.capacity_curve().maximum_main_page_groups;
        auto plan                  = std::move(planner).finalize(groups);
        return std::make_unique<Program>(loaded->impl().data.runtime, *plan.impl_, device,
                                         Package::model_id, "groupwise-int",
                                         std::span<const std::uint8_t>{});
    }
};

// One lane's record: greedy tokens and an FNV-1a digest of each step's domain logits.
struct Trace {
    std::vector<TokenId> tokens;
    std::vector<std::uint64_t> digests;
    std::vector<std::vector<std::uint16_t>> logits; // kept only when requested
};

// Drives Program lanes directly: prefill to the first token, then whole-batch greedy rounds.
class Driver {
public:
    explicit Driver(Program& program) : program_(program) {}

    void admit(std::uint32_t lane, const std::vector<TokenId>& ids, std::uint32_t outputs) {
        family::PreparedPrompt prepared{
            .token_ids = ids, .reasoning = {}, .tools_json = {}, .reusable = false};
        ninfer::runtime::ResolvedExecutionOptions execution;
        execution.requested_output_tokens = outputs;
        execution.allow_prefix_reuse      = false;
        execution.sampling.temperature    = 0.0F;
        auto base = program_.plan_request_base(prepared, execution);
        auto plan = program_.plan_request_for_lane(lane, prepared, base, {});
        auto step = program_.start_prefill_lane(lane, std::move(prepared), std::move(plan));
        while (!step.complete) { step = program_.advance_prefill_lane(lane); }
        traces_[lane].tokens.push_back(step.round.tokens[0]);
        program_.resolve_prefill_lane(lane, false);
        active_.push_back(lane);
    }

    // One round over every admitted lane, recording `keep` lanes' logits. Without `digest` it
    // reads back only the tokens, as the Engine does.
    void round(const std::vector<std::uint32_t>& keep = {}, bool digest = true) {
        std::vector<ninfer::runtime::RoundBudget> budgets(active_.size(), {1U << 20});
        const auto result = program_.decode_batch(active_, budgets);
        std::vector<std::uint32_t> sorted = active_;
        std::sort(sorted.begin(), sorted.end());
        const ninfer::Tensor& logits = program_.decode_logits[active_.size() - 1];
        std::vector<std::uint16_t> column(kDomain);
        for (std::size_t row = 0; row < active_.size(); ++row) {
            const std::uint32_t lane = active_[row];
            traces_[lane].tokens.push_back(result.tokens[row]);
            if (!digest) { continue; }
            const auto c = static_cast<std::size_t>(
                std::find(sorted.begin(), sorted.end(), lane) - sorted.begin());
            check(cudaMemcpy(column.data(),
                             static_cast<const std::uint16_t*>(logits.data) + c * logits.ne[0],
                             kDomain * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                  "logits copy");
            std::uint64_t digest = 1469598103934665603ULL;
            for (const std::uint16_t word : column) { digest = (digest ^ word) * 1099511628211ULL; }
            traces_[lane].digests.push_back(digest);
            if (std::find(keep.begin(), keep.end(), lane) != keep.end()) {
                traces_[lane].logits.push_back(column);
            }
        }
        const std::vector<std::uint32_t> accepted(active_.size(), 1U);
        const std::vector<std::uint8_t> zero(active_.size(), 0U);
        program_.resolve_pending_batch(active_, accepted, zero, zero);
    }

    Trace finish(std::uint32_t lane) { return traces_[lane]; }

    void retire_all() {
        for (const std::uint32_t lane : active_) { program_.retire_lane(lane); }
        active_.clear();
    }

private:
    Program& program_;
    std::vector<std::uint32_t> active_;
    Trace traces_[8];
};

// The last prefill column's token-domain logits.
class LastLogits final : public family::detail::SpanObserver {
public:
    void readout(std::uint32_t, const ninfer::Tensor&, const ninfer::Tensor& logits) override {
        column.resize(kDomain);
        check(cudaDeviceSynchronize(), "readout synchronize");
        check(cudaMemcpy(column.data(), logits.data, kDomain * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "readout copy");
    }
    std::vector<std::uint16_t> column;
};

double bf16(std::uint16_t word) {
    const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
    float value              = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// First step at which two traces differ in tokens or logits, or -1.
long first_difference(const Trace& a, const Trace& b, bool logits) {
    const std::size_t steps = std::min(a.tokens.size(), b.tokens.size());
    for (std::size_t i = 0; i < steps; ++i) {
        if (a.tokens[i] != b.tokens[i]) { return static_cast<long>(i); }
        if (logits && i > 0 && a.digests[i - 1] != b.digests[i - 1]) { return static_cast<long>(i); }
    }
    return a.tokens.size() == b.tokens.size() ? -1 : static_cast<long>(steps);
}

Trace solo(Program& program, std::uint32_t lane, const std::vector<TokenId>& ids,
           std::uint32_t steps, bool keep = false) {
    Driver driver(program);
    driver.admit(lane, ids, steps + 1);
    for (std::uint32_t step = 0; step < steps; ++step) {
        driver.round(keep ? std::vector<std::uint32_t>{lane} : std::vector<std::uint32_t>{});
    }
    driver.retire_all();
    return driver.finish(lane);
}

void graph_equals_eager(Model& model, ninfer::KvCacheStorage kv, const char* name) {
    constexpr std::uint32_t kSteps = 300;
    const std::vector<TokenId> ids = prompt(1, 1900); // frontier 1900 -> 2200 crosses 2047
    Trace eager, graph;
    {
        auto program = model.program(kv, 1, 4096, false);
        eager        = solo(*program, 0, ids, kSteps);
    }
    {
        auto program = model.program(kv, 1, 4096, true);
        graph        = solo(*program, 0, ids, kSteps);
        const auto memory = program->memory_summary();
        std::cout << "graphs (" << name << ", 1 lane): allowance "
                  << memory.cuda_graph_allowance_bytes / 1048576.0 << " MiB, observed "
                  << memory.cuda_graph_observed_bytes / 1048576.0 << " MiB\n";
    }
    const long diff = first_difference(eager, graph, true);
    std::cout << "graph == eager (" << name << "): " << graph.tokens.size() - 1
              << " decode steps, first difference " << diff << '\n';
    expect(diff < 0, std::string("graph replay differs from eager decode on ") + name);
}

void lane_isolation(Model& model) {
    constexpr std::uint32_t kSteps = 128;
    const std::vector<TokenId> ids = prompt(7, 700);
    auto program                   = model.program(ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
                                                    8, 4096, true);
    std::vector<std::vector<TokenId>> others;
    for (std::uint32_t i = 0; i < 8; ++i) { others.push_back(prompt(100 + i, 300 + 211 * i)); }

    const Trace alone0 = solo(*program, 0, ids, kSteps, true);
    const Trace alone5 = solo(*program, 5, ids, kSteps);

    // All eight lanes: the probe in lane 0, then in lane 5 with other neighbours.
    const auto crowd = [&](std::uint32_t probe, std::uint32_t shift, bool keep) {
        Driver driver(*program);
        for (std::uint32_t lane = 0; lane < 8; ++lane) {
            if (lane == probe) {
                driver.admit(lane, ids, kSteps + 1);
            } else {
                driver.admit(lane, others[(lane + shift) % 8], kSteps + 1);
            }
        }
        for (std::uint32_t step = 0; step < kSteps; ++step) {
            driver.round(keep ? std::vector<std::uint32_t>{probe} : std::vector<std::uint32_t>{});
        }
        driver.retire_all();
        return driver.finish(probe);
    };
    const Trace crowd0 = crowd(0, 0, true);
    const Trace crowd5 = crowd(5, 3, false);

    // The probe joins seven lanes that have already decoded 16 rounds.
    Trace joined;
    {
        Driver driver(*program);
        for (std::uint32_t lane = 1; lane < 8; ++lane) {
            driver.admit(lane, others[lane], kSteps + 17);
        }
        for (int step = 0; step < 16; ++step) { driver.round(); }
        driver.admit(0, ids, kSteps + 1);
        for (std::uint32_t step = 0; step < kSteps; ++step) { driver.round(); }
        driver.retire_all();
        joined = driver.finish(0);
    }

    const long lane_index = first_difference(alone0, alone5, true);
    const long neighbours = first_difference(crowd0, crowd5, true);
    const long join       = first_difference(crowd0, joined, true);
    const long width_tok  = first_difference(alone0, crowd0, false);
    const long width_bits = first_difference(alone0, crowd0, true);
    std::cout << "lane isolation over " << kSteps << " steps (first difference, -1 = none):\n"
              << "  lane 0 vs lane 5, B=1:              " << lane_index << '\n'
              << "  B=8 neighbours permuted, lane 0/5:  " << neighbours << '\n'
              << "  B=8 joined after 16 rounds:         " << join << '\n'
              << "  B=1 vs B=8 tokens:                  " << width_tok << '\n'
              << "  B=1 vs B=8 logits:                  " << width_bits << '\n';
    expect(lane_index < 0, "a lane's decode depends on its lane index");
    expect(neighbours < 0, "a lane's decode depends on its neighbours in one batch width");
    expect(join < 0, "a lane's decode depends on a neighbour's earlier rounds");

    // Across widths the decode routes differ (T=1 vs T=8 linear/MoE tiles), so logits are
    // compared numerically while both lanes still hold the same context: logits[s] produced
    // token s+1, so steps below the first token difference saw identical inputs.
    const std::size_t shared =
        std::min({width_tok < 0 ? alone0.logits.size() : static_cast<std::size_t>(width_tok),
                  alone0.logits.size(), crowd0.logits.size()});
    // KL(B=1 || B=8) of the softmax distributions, in FP64.
    const auto kl = [](const std::vector<std::uint16_t>& p_logits,
                       const std::vector<std::uint16_t>& q_logits) {
        const auto log_partition = [](const std::vector<std::uint16_t>& column) {
            double peak = -1e30;
            for (const std::uint16_t word : column) { peak = std::max(peak, bf16(word)); }
            double sum = 0.0;
            for (const std::uint16_t word : column) { sum += std::exp(bf16(word) - peak); }
            return peak + std::log(sum);
        };
        const double zp = log_partition(p_logits);
        const double zq = log_partition(q_logits);
        double out      = 0.0;
        for (std::size_t v = 0; v < p_logits.size(); ++v) {
            const double lp = bf16(p_logits[v]) - zp;
            const double lq = bf16(q_logits[v]) - zq;
            out += std::exp(lp) * (lp - lq);
        }
        return out;
    };
    double kl_sum = 0.0;
    for (std::size_t step = 0; step < shared; ++step) {
        double max_abs = 0.0, scale = 0.0;
        for (std::size_t v = 0; v < alone0.logits[step].size(); ++v) {
            const double a = bf16(alone0.logits[step][v]);
            max_abs = std::max(max_abs, std::fabs(a - bf16(crowd0.logits[step][v])));
            scale   = std::max(scale, std::fabs(a));
        }
        const double divergence = kl(alone0.logits[step], crowd0.logits[step]);
        kl_sum += divergence;
        std::cout << "    step " << step << ": KL(B=1||B=8) " << divergence << " nats, max |d| "
                  << max_abs << " (max |logit| " << scale << ")\n";
    }
    const double kl_mean = shared == 0 ? 0.0 : kl_sum / static_cast<double>(shared);
    if (width_tok > 0 && static_cast<std::size_t>(width_tok) <= alone0.logits.size()) {
        // The diverging step: top-1/top-2 margin of each width's logits.
        const auto margin = [](const std::vector<std::uint16_t>& column) {
            double first = -1e30, second = -1e30;
            for (const std::uint16_t word : column) {
                const double x = bf16(word);
                if (x > first) {
                    second = first;
                    first  = x;
                } else if (x > second) {
                    second = x;
                }
            }
            return first - second;
        };
        const std::size_t step = static_cast<std::size_t>(width_tok) - 1;
        std::cout << "    divergence at step " << step << ": top-1 margin B=1 "
                  << margin(alone0.logits[step]) << ", B=8 " << margin(crowd0.logits[step])
                  << '\n';
    }
    std::cout << "    mean KL(B=1||B=8) over " << shared << " shared steps: " << kl_mean << " nats\n";

    // Width-dependent rounding is expected, and this MoE amplifies it through top-8 routing flips;
    // a width-dependent defect is not. A third, independent A16 route separates the two: the
    // prefill of the same sequence (T ~ 700 columns, its own linear/MoE tiles). Rounding leaves
    // B=8 no farther from prefill than B=1 is; a defect in the batched route would not.
    double p1_sum = 0.0, p8_sum = 0.0;
    LastLogits capture;
    program->observer = &capture;
    for (std::size_t step = 0; step < shared; ++step) {
        std::vector<TokenId> sequence = ids;
        sequence.insert(sequence.end(), alone0.tokens.begin(),
                        alone0.tokens.begin() + static_cast<std::ptrdiff_t>(step) + 1);
        Driver driver(*program);
        driver.admit(0, sequence, 2);
        driver.retire_all();
        const double p1 = kl(capture.column, alone0.logits[step]);
        const double p8 = kl(capture.column, crowd0.logits[step]);
        p1_sum += p1;
        p8_sum += p8;
        std::cout << "    step " << step << ": KL(prefill||B=1) " << p1 << ", KL(prefill||B=8) "
                  << p8 << '\n';
    }
    program->observer = nullptr;
    const double p1_mean = shared == 0 ? 0.0 : p1_sum / static_cast<double>(shared);
    const double p8_mean = shared == 0 ? 0.0 : p8_sum / static_cast<double>(shared);
    std::cout << "    mean KL(prefill||B=1) " << p1_mean << ", KL(prefill||B=8) " << p8_mean
              << " nats\n";
    expect(p8_mean <= 2.0 * p1_mean + 0.01,
           "B=8 decode is farther from prefill than B=1 beyond route rounding");
}

void bench(Model& model, std::uint32_t context, std::uint32_t steps, bool graphs) {
    auto program = model.program(ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, 8,
                                 std::max(context + steps + 64, 4096U), graphs);
    std::cout << (graphs ? "graphs\n" : "eager\n");
    for (const std::uint32_t lanes : {1U, 2U, 4U, 6U, 8U}) {
        Driver driver(*program);
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            driver.admit(lane, prompt(200 + lane, context), steps + 9);
        }
        for (int warm = 0; warm < 8; ++warm) { driver.round({}, false); }
        // NINFER_PROFILE_LANES=B opens a cudaProfilerApi capture range around B's timed rounds.
        const char* profile = std::getenv("NINFER_PROFILE_LANES");
        const bool profiled = profile != nullptr && std::stoul(profile) == lanes;
        if (profiled) { check(cudaProfilerStart(), "cudaProfilerStart"); }
        const auto start = std::chrono::steady_clock::now();
        for (std::uint32_t step = 0; step < steps; ++step) { driver.round({}, false); }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (profiled) { check(cudaProfilerStop(), "cudaProfilerStop"); }
        driver.retire_all();
        std::cout << "decode B=" << lanes << " context " << context << ": "
                  << 1000.0 * seconds / steps << " ms/round, "
                  << static_cast<double>(steps) * lanes / seconds << " tok/s aggregate, "
                  << static_cast<double>(steps) / seconds << " tok/s per lane\n"
                  << std::flush;
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        Model model{std::filesystem::path(weights)};
        if ((argc == 4 || argc == 5) && std::string(argv[1]) == "bench") {
            bench(model, static_cast<std::uint32_t>(std::stoul(argv[2])),
                  static_cast<std::uint32_t>(std::stoul(argv[3])),
                  argc == 4 || std::string(argv[4]) != "eager");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "isolation") {
            lane_isolation(model);
            std::cout << (failures == 0 ? "PASS\n" : "FAIL\n");
            return failures == 0 ? 0 : 1;
        }
        graph_equals_eager(model, ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, "rk4v4");
        graph_equals_eager(model, ninfer::KvCacheStorage::BFloat16, "bf16");
        lane_isolation(model);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
