// Qualification of the Inkling2 DSpark round in the Program on the real artifact, without CUDA
// Graphs, one lane and K=7:
//
// - The first round's draft logits against the drafter oracle's fixture
//   (`python -m tools.reference.inkling2_mini.dspark a4.safetensors DIR/dspark`): the oracle drafts
//   from the a4 fixture's 24 positions with the fixture's anchor and feeds each argmax back. The
//   Program drafts from its own target taps, so the criterion is distributional on every step
//   whose history matches the oracle's: KL(oracle || program) of the softcapped logits is small,
//   and the proposal agrees wherever the oracle is confident.
// - Call invariance: each column of the W=8 verify span yields bitwise the logits a W=1 decode
//   step of a Program without DSpark yields at that position, teacher-forced on the same tokens,
//   for BF16 and rk4v4 KV.
//
// Needs NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_FIXTURES (with its dspark/
// subdirectory) and about 20 GB of free device memory; skips otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/inkling2_mini/impl/load/bindings.h"
#include "targets/inkling2_mini/impl/variant.h"

#include "targets/inkling2/impl/runtime/api_impl.h"
#include <ninfer/targets/inkling2_mini/package.h>

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::Tensor;
using ninfer::targets::inkling2_mini::Package;
using namespace ninfer::targets::inkling2_mini::detail;
namespace family = ninfer::targets::inkling2;

constexpr int kSkip       = 77;
constexpr int kDomain     = TextConfig::token_domain;
constexpr int kVocabRows  = TextConfig::vocab_rows;
constexpr int kChunk      = 12;
constexpr int kDrafts     = 7;
constexpr int kVerifyCols = kDrafts + 1;

// The Program drafts from its own target taps, which carry the target route's noise. Running the
// oracle on the a16 fixture's taps instead of a4's shows that noise's reach: step KL up to 0.14 and
// one flipped proposal where the oracle's top token has p=0.66. The Program measured (RTX 4090,
// 2026-11-21, BF16 KV) the same: KL 4.5e-2, 1.9e-3, 2.8e-3, 0.15 and the same flip at step 3.
// A comparable step's KL must stay below kDraftKlMax, and a proposal may differ only where the
// oracle is not confident.
constexpr double kDraftKlMax = 0.5;
constexpr double kConfident  = 0.9;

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

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
    float out                = 0.0F;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

// One safetensors file's tensors as raw bytes.
struct SafeTensors {
    struct Entry {
        std::vector<std::int64_t> shape;
        std::vector<std::byte> bytes;
    };

    std::map<std::string, Entry> tensors;

    explicit SafeTensors(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { throw std::runtime_error("cannot open " + path.string()); }
        std::uint64_t header_bytes = 0;
        in.read(reinterpret_cast<char*>(&header_bytes), sizeof(header_bytes));
        std::string header(header_bytes, '\0');
        in.read(header.data(), static_cast<std::streamsize>(header_bytes));
        const auto begin = static_cast<std::size_t>(in.tellg());
        in.seekg(0, std::ios::end);
        std::vector<std::byte> data(static_cast<std::size_t>(in.tellg()) - begin);
        in.seekg(static_cast<std::streamoff>(begin));
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        const nlohmann::json index = nlohmann::json::parse(header);
        for (const auto& [name, info] : index.items()) {
            if (name == "__metadata__") { continue; }
            Entry entry;
            entry.shape       = info.at("shape").get<std::vector<std::int64_t>>();
            const auto offset = info.at("data_offsets").get<std::vector<std::size_t>>();
            entry.bytes.assign(data.begin() + static_cast<std::ptrdiff_t>(offset[0]),
                               data.begin() + static_cast<std::ptrdiff_t>(offset[1]));
            tensors.emplace(name, std::move(entry));
        }
    }

    [[nodiscard]] const Entry& at(const std::string& name) const { return tensors.at(name); }

    [[nodiscard]] std::vector<ninfer::TokenId> ids(const std::string& name) const {
        const Entry& entry = at(name);
        const auto* raw    = reinterpret_cast<const std::int64_t*>(entry.bytes.data());
        return {raw, raw + entry.bytes.size() / sizeof(std::int64_t)};
    }
};

// Keeps every readout column's FP32 logits and the first round's drafts.
class Capture final : public family::detail::SpanObserver {
public:
    void visit_output(int, const Tensor&) override {}

    void readout(const Tensor&, const Tensor& logits) override {
        check(cudaDeviceSynchronize(), "readout sync");
        const auto columns = static_cast<std::size_t>(logits.ne[1]);
        std::vector<float> all(columns * kVocabRows);
        check(
            cudaMemcpy(all.data(), logits.data, all.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "logits copy");
        for (std::size_t column = 0; column < columns; ++column) {
            readouts.emplace_back(all.begin() + static_cast<std::ptrdiff_t>(column * kVocabRows),
                                  all.begin() +
                                      static_cast<std::ptrdiff_t>(column * kVocabRows + kDomain));
        }
    }

    void draft(const Tensor& tokens, const Tensor& logits) override {
        if (!drafts.empty()) { return; }
        check(cudaDeviceSynchronize(), "draft sync");
        drafts.resize(kDrafts);
        check(cudaMemcpy(drafts.data(), tokens.data, kDrafts * sizeof(std::int32_t),
                         cudaMemcpyDeviceToHost),
              "draft copy");
        draft_logits.resize(static_cast<std::size_t>(kDrafts) * kVocabRows);
        check(cudaMemcpy(draft_logits.data(), logits.data,
                         draft_logits.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              "draft logits copy");
    }

    std::vector<std::vector<float>> readouts;
    std::vector<std::int32_t> drafts;
    std::vector<std::uint16_t> draft_logits; // [K][vocab_rows]
};

double kl(const float* p_logits, const float* q_logits) {
    const double pm = *std::max_element(p_logits, p_logits + kDomain);
    const double qm = *std::max_element(q_logits, q_logits + kDomain);
    double pz = 0.0, qz = 0.0;
    for (int i = 0; i < kDomain; ++i) {
        pz += std::exp(p_logits[i] - pm);
        qz += std::exp(q_logits[i] - qm);
    }
    const double plz = std::log(pz), qlz = std::log(qz);
    double out = 0.0;
    for (int i = 0; i < kDomain; ++i) {
        const double lp = p_logits[i] - pm - plz;
        const double lq = q_logits[i] - qm - qlz;
        out += std::exp(lp) * (lp - lq);
    }
    return out;
}

double top_probability(const float* logits) {
    const double top = *std::max_element(logits, logits + kDomain);
    double z         = 0.0;
    for (int i = 0; i < kDomain; ++i) { z += std::exp(logits[i] - top); }
    return 1.0 / z;
}

std::vector<float> widen(const std::uint16_t* bf16) {
    std::vector<float> out(kDomain);
    for (int i = 0; i < kDomain; ++i) { out[static_cast<std::size_t>(i)] = bf16_to_float(bf16[i]); }
    return out;
}

// One Program lane with or without DSpark: prefills `prompt` in 12-token chunks, then forces
// `forced[0]` as the token at the prompt's end. With DSpark it runs one round; without, one W=1
// decode step per forced token, teacher-forced on `forced`.
Capture run(const RuntimeModelView& model, ninfer::DeviceContext& device,
            ninfer::KvCacheStorage codec, bool dspark, const std::vector<ninfer::TokenId>& prompt,
            const std::vector<ninfer::TokenId>& forced) {
    ninfer::EngineOptions options;
    options.max_context     = 64;
    options.max_concurrency = 1;
    options.prefill_chunk   = kChunk;
    options.kv_cache        = codec;
    options.use_cuda_graph  = false;
    options.vision_mode     = ninfer::VisionMode::Off;
    if (dspark) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
        options.speculative.draft_tokens = kDrafts;
    }
    auto planner               = family::make_sequence_planner<Variant>(device, options, {});
    const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
    auto plan                  = std::move(planner).finalize(groups);
    family::detail::ProgramImpl<Variant> program(model, *plan.impl_, device, Package::model_id,
                                                 "native", {});
    Capture capture;
    program.observer = &capture;

    family::PreparedPrompt prepared{.token_ids = prompt, .boundaries = {}, .reusable = false};
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = 16;
    execution.allow_prefix_reuse      = false;
    auto base                         = program.plan_request_base(prepared, execution);
    auto lane_plan                    = program.plan_request_for_lane(0, prepared, base, {});
    auto step = program.start_prefill_lane(0, std::move(prepared), std::move(lane_plan), {});
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    program.lanes[0].ledger.back() = forced.front();
    program.resolve_prefill_lane(0, false);
    capture.readouts.clear();

    const std::uint32_t lanes[1]                  = {0};
    const ninfer::runtime::RoundBudget budgets[1] = {{.generated_tokens_remaining = 16}};
    const std::uint8_t no[1]                      = {0};
    const std::size_t steps                       = dspark ? 1 : forced.size();
    for (std::size_t index = 0; index < steps; ++index) {
        const auto round = program.decode_batch(lanes, budgets);
        if (!dspark && index + 1 < forced.size()) {
            program.lanes[0].ledger.back() = forced[index + 1];
        }
        // An ordinary round produces one token per row and reports no counts.
        const std::uint32_t accepted[1] = {
            round.row_counts.empty() ? 1U : static_cast<std::uint32_t>(round.row_counts[0])};
        program.resolve_pending_batch(lanes, accepted, no, no);
    }
    program.retire_lane(0);
    device.synchronize();
    return capture;
}

} // namespace

int main() {
    const char* weights  = std::getenv("NINFER_INKLING2_MINI_WEIGHTS");
    const char* fixtures = std::getenv("NINFER_INKLING2_MINI_FIXTURES");
    if (weights == nullptr || fixtures == nullptr || !std::filesystem::exists(weights) ||
        !std::filesystem::exists(std::filesystem::path(fixtures) / "dspark" / "a4.safetensors")) {
        std::cout << "SKIP: NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_FIXTURES must "
                     "name the artifact and a fixture directory with dspark/a4.safetensors\n";
        return kSkip;
    }
    try {
        const std::filesystem::path directory(fixtures);
        const SafeTensors target(directory / "a4.safetensors");
        const SafeTensors oracle(directory / "dspark" / "a4.safetensors");
        const std::vector<ninfer::TokenId> context     = target.ids("token_ids");
        const ninfer::TokenId anchor                   = oracle.ids("anchor").front();
        const std::vector<ninfer::TokenId> predictions = oracle.ids("predictions");
        const auto* oracle_logits =
            reinterpret_cast<const std::uint16_t*>(oracle.at("logits").bytes.data());

        ninfer::artifact::Reader reader{std::filesystem::path(weights)};
        ninfer::DeviceContext device(0);
        ninfer::artifact::Binder binder(reader);
        auto load_plan = Package::plan_load(
            binder, family::StartupFeatures{.dspark = true, .dspark_draft_tokens = kDrafts},
            WeightsProfile::Native);
        auto materialized =
            ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
        const auto model =
            Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
        device.synchronize();
        const RuntimeModelView& view = model->impl().data.runtime;

        for (const auto codec : {ninfer::KvCacheStorage::BFloat16,
                                 ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64}) {
            const bool bf16        = codec == ninfer::KvCacheStorage::BFloat16;
            const std::string name = bf16 ? "bf16" : "rk4v4";
            const Capture round    = run(view, device, codec, true, context, {anchor});
            expect(round.drafts.size() == kDrafts && round.readouts.size() == kVerifyCols,
                   name + ": the round did not draft and verify");
            if (failures != 0) { break; }

            if (bf16) {
                // The oracle feeds back its argmax, the Program its greedy sample, so a step is
                // comparable while every earlier proposal agrees.
                for (int step = 0; step < kDrafts; ++step) {
                    const auto ours = widen(round.draft_logits.data() +
                                            static_cast<std::size_t>(step) * kVocabRows);
                    const auto ref =
                        widen(oracle_logits + static_cast<std::size_t>(step) * kDomain);
                    const double divergence = kl(ref.data(), ours.data());
                    const double top        = top_probability(ref.data());
                    const bool agree        = round.drafts[static_cast<std::size_t>(step)] ==
                                       predictions[static_cast<std::size_t>(step)];
                    std::printf("draft step %d: proposal %d, oracle %d (p %.3f), KL %.3e\n", step,
                                round.drafts[static_cast<std::size_t>(step)],
                                predictions[static_cast<std::size_t>(step)], top, divergence);
                    expect(divergence < kDraftKlMax,
                           "draft step " + std::to_string(step) + " diverges from the oracle");
                    expect(agree || top < kConfident, "draft step " + std::to_string(step) +
                                                          " flips a confident oracle proposal");
                    if (!agree) { break; }
                }
            }

            std::vector<ninfer::TokenId> forced{anchor};
            forced.insert(forced.end(), round.drafts.begin(), round.drafts.end());
            const Capture decode = run(view, device, codec, false, context, forced);
            expect(decode.readouts.size() == kVerifyCols, name + ": decode readout count");
            int identical = 0;
            for (std::size_t column = 0;
                 column < std::min(decode.readouts.size(), round.readouts.size()); ++column) {
                identical += decode.readouts[column] == round.readouts[column] ? 1 : 0;
            }
            std::printf("%s: %d/%d verify columns bitwise equal to W=1 decode\n", name.c_str(),
                        identical, kVerifyCols);
            expect(identical == kVerifyCols,
                   name + ": verify logits differ from W=1 decode (call invariance)");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
