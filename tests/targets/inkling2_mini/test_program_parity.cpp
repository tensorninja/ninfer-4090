// Qualification of the Inkling2 Program against the reference oracle's fixtures
// (`python -m tools.reference.inkling2_mini.fixtures DIR`): the prompt runs as 12-token prefill
// chunks followed by single-token decode steps, teacher-forced on the fixture tokens, exactly as
// the oracle ran it. Criteria are distributional on the readout positions (the last prompt token
// and every decode step): top-1 agreement and KL(reference || program) of the softcapped logits
// over the 200058-token domain. Per-visit output and final-hidden relative errors are reported and
// bounded loosely; they localize a regression rather than define correctness.
//
// Profile a4 is the oracle's quantized-activation MoE route, the Program's route; a16 (BF16
// activations) is reported for context. Runs for the BF16 and rk4v4 KV codecs.
//
// Needs NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_FIXTURES and about 20 GB of free
// device memory; skips otherwise.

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

constexpr int kSkip   = 77;
constexpr int kHidden = TextConfig::hidden;
constexpr int kDomain = TextConfig::token_domain;
constexpr int kVisits = 48;
constexpr int kChunk  = 12;

// a4 criteria per KV codec. Measured on RTX 4090 (2026-11-21): BF16 KV KL mean 7.8e-5, max
// 3.3e-4; rk4v4 mean 4.1e-3, max 2.0e-2; top-1 5/5 for both.
struct Bounds {
    double kl_mean, kl_max;
};

constexpr Bounds kBf16Bounds{1.0e-3, 5.0e-3};
constexpr Bounds kRk4v4Bounds{2.0e-2, 1.0e-1};
// A visit's relative error against a4 may not exceed this multiple of the oracle's own a4-vs-a16
// spread at that visit. Activation quantization turns tiny input differences into code flips, so
// two runs of the right route differ by about sqrt(2) times one route's quantization noise, which
// is the a4-vs-a16 spread (measured: 1.33 for both codecs).
constexpr double kVisitSpreadRatio = 2.0;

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
        std::string dtype;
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
            entry.dtype       = info.at("dtype").get<std::string>();
            entry.shape       = info.at("shape").get<std::vector<std::int64_t>>();
            const auto offset = info.at("data_offsets").get<std::vector<std::size_t>>();
            entry.bytes.assign(data.begin() + static_cast<std::ptrdiff_t>(offset[0]),
                               data.begin() + static_cast<std::ptrdiff_t>(offset[1]));
            tensors.emplace(name, std::move(entry));
        }
    }

    [[nodiscard]] const Entry& at(const std::string& name) const { return tensors.at(name); }
};

// Copies each visit's output and each readout to host, in position order. One lane, so a span's
// columns are consecutive positions.
class Capture final : public family::detail::SpanObserver {
public:
    explicit Capture(std::size_t positions)
        : visits(static_cast<std::size_t>(kVisits) * positions * kHidden), positions_(positions) {}

    void visit_output(int visit, const Tensor& partial) override {
        const auto width = static_cast<std::size_t>(partial.ne[1]);
        if (visit == 0) { span_begin_ = cursor_; }
        if (span_begin_ + width > positions_) { throw std::logic_error("capture overflow"); }
        check(cudaDeviceSynchronize(), "visit sync");
        check(cudaMemcpy(visits.data() +
                             (static_cast<std::size_t>(visit) * positions_ + span_begin_) * kHidden,
                         partial.data, width * kHidden * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "visit copy");
        if (visit == kVisits - 1) { cursor_ = span_begin_ + width; }
    }

    void readout(const Tensor& hidden_view, const Tensor& logits_view) override {
        check(cudaDeviceSynchronize(), "readout sync");
        Readout out;
        out.position = cursor_ - 1;
        out.hidden.resize(kHidden);
        out.logits.resize(kDomain);
        check(cudaMemcpy(out.hidden.data(), hidden_view.data, kHidden * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "hidden copy");
        check(cudaMemcpy(out.logits.data(), logits_view.data, kDomain * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "logits copy");
        readouts.push_back(std::move(out));
    }

    struct Readout {
        std::size_t position = 0;
        std::vector<std::uint16_t> hidden;
        std::vector<float> logits;
    };

    std::vector<std::uint16_t> visits; // [48][positions][hidden]
    std::vector<Readout> readouts;

private:
    std::size_t positions_;
    std::size_t cursor_     = 0;
    std::size_t span_begin_ = 0;
};

struct Metrics {
    int top1_agree         = 0;
    int readouts           = 0;
    double kl_mean         = 0.0;
    double kl_max          = 0.0;
    double visit_rel_max   = 0.0;
    int visit_rel_argmax   = -1;
    double visit_ratio_max = 0.0;
    double hidden_rel_max  = 0.0;
};

int argmax(const float* logits) {
    return static_cast<int>(std::max_element(logits, logits + kDomain) - logits);
}

// KL(p || q) of softmax(p_logits) and softmax(q_logits), in FP64.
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

double rel_err(const std::uint16_t* ours, const std::uint16_t* ref, std::size_t count) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double r = bf16_to_float(ref[i]);
        const double d = bf16_to_float(ours[i]) - r;
        num += d * d;
        den += r * r;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// Aggregate relative error of each visit's output between two fixtures (or a capture).
std::vector<double> visit_errors(const std::uint16_t* ours, const SafeTensors& reference,
                                 std::size_t positions) {
    const auto* ref = reinterpret_cast<const std::uint16_t*>(reference.at("visits").bytes.data());
    std::vector<double> out(kVisits);
    for (int visit = 0; visit < kVisits; ++visit) {
        const std::size_t base = static_cast<std::size_t>(visit) * positions * kHidden;
        out[static_cast<std::size_t>(visit)] =
            rel_err(ours + base, ref + base, positions * kHidden);
    }
    return out;
}

Metrics compare(const Capture& capture, const SafeTensors& fixture,
                const std::vector<double>& spread, std::size_t positions) {
    Metrics m;
    const auto& hidden               = fixture.at("hidden");
    const auto& logits               = fixture.at("logits");
    const auto* ref_hidden           = reinterpret_cast<const std::uint16_t*>(hidden.bytes.data());
    const auto* ref_logits           = reinterpret_cast<const float*>(logits.bytes.data());
    const std::vector<double> errors = visit_errors(capture.visits.data(), fixture, positions);
    for (int visit = 0; visit < kVisits; ++visit) {
        const double err = errors[static_cast<std::size_t>(visit)];
        if (err > m.visit_rel_max) {
            m.visit_rel_max    = err;
            m.visit_rel_argmax = visit;
        }
        m.visit_ratio_max =
            std::max(m.visit_ratio_max, err / spread[static_cast<std::size_t>(visit)]);
    }
    for (const auto& readout : capture.readouts) {
        const float* ref = ref_logits + readout.position * kDomain;
        m.top1_agree += argmax(readout.logits.data()) == argmax(ref) ? 1 : 0;
        const double divergence = kl(ref, readout.logits.data());
        m.kl_mean += divergence;
        m.kl_max = std::max(m.kl_max, divergence);
        m.hidden_rel_max =
            std::max(m.hidden_rel_max, rel_err(readout.hidden.data(),
                                               ref_hidden + readout.position * kHidden, kHidden));
        ++m.readouts;
    }
    m.kl_mean /= std::max(m.readouts, 1);
    return m;
}

// Runs the fixture's chunked prefill and teacher-forced decode through one Program lane.
Capture run(const RuntimeModelView& model, ninfer::DeviceContext& device,
            ninfer::KvCacheStorage codec, const std::vector<ninfer::TokenId>& prompt_ids,
            const std::vector<ninfer::TokenId>& all_ids, unsigned chunk = kChunk) {
    ninfer::EngineOptions options;
    options.max_context        = std::max(64U, static_cast<unsigned>(all_ids.size()) + 16U);
    options.max_concurrency    = 1;
    options.prefill_chunk      = chunk;
    options.kv_cache           = codec;
    options.use_cuda_graph     = false;
    options.vision_mode        = ninfer::VisionMode::Off;
    auto planner               = family::make_sequence_planner<Variant>(device, options, {});
    const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
    auto plan                  = std::move(planner).finalize(groups);
    family::detail::ProgramImpl<Variant> program(model, *plan.impl_, device, Package::model_id,
                                                 "native", {});
    Capture capture(all_ids.size());
    program.observer = &capture;

    family::PreparedPrompt prompt{.token_ids = prompt_ids, .boundaries = {}, .reusable = false};
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = 16;
    execution.allow_prefix_reuse      = false;
    auto base                         = program.plan_request_base(prompt, execution);
    auto lane_plan                    = program.plan_request_for_lane(0, prompt, base, {});
    auto step = program.start_prefill_lane(0, std::move(prompt), std::move(lane_plan), {});
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    // Teacher forcing: the next input is the fixture's token, whatever the Program sampled.
    program.lanes[0].ledger.back() = all_ids[prompt_ids.size()];
    program.resolve_prefill_lane(0, false);
    const std::uint32_t lanes[1]                  = {0};
    const ninfer::runtime::RoundBudget budgets[1] = {{.generated_tokens_remaining = 16}};
    for (std::size_t position = prompt_ids.size(); position < all_ids.size(); ++position) {
        (void)program.decode_batch(lanes, budgets);
        if (position + 1 < all_ids.size()) {
            program.lanes[0].ledger.back() = all_ids[position + 1];
        }
        const std::uint32_t accepted[1] = {1};
        const std::uint8_t no[1]        = {0};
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
        !std::filesystem::exists(std::filesystem::path(fixtures) / "manifest.json")) {
        std::cout << "SKIP: NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_FIXTURES must "
                     "name the artifact and a fixture directory\n";
        return kSkip;
    }
    try {
        const std::filesystem::path directory(fixtures);
        std::ifstream manifest_file(directory / "manifest.json");
        const auto manifest = nlohmann::json::parse(manifest_file);
        const char* capture_path = std::getenv("NINFER_INKLING2_MINI_CAPTURE");
        if (!capture_path && manifest.at("chunk").get<int>() != kChunk) {
            throw std::runtime_error("fixtures were not written with 12-token chunks");
        }
        const auto prompt_ids = manifest.at("prompt_ids").get<std::vector<ninfer::TokenId>>();

        ninfer::artifact::Reader reader{std::filesystem::path(weights)};
        ninfer::DeviceContext device(0);
        ninfer::artifact::Binder binder(reader);
        auto load_plan =
            Package::plan_load(binder, family::StartupFeatures{}, WeightsProfile::Native);
        auto materialized =
            ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
        const auto model =
            Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
        device.synchronize();
        const RuntimeModelView& view = model->impl().data.runtime;

        if (capture_path) {
            const auto forced = manifest.at("continuation_ids").get<std::vector<ninfer::TokenId>>();
            if (forced.empty()) { throw std::runtime_error("expected teacher-forced tokens"); }
            auto ids = prompt_ids;
            ids.insert(ids.end(), forced.begin(), forced.end());
            const auto capture =
                run(view, device, ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
                    prompt_ids, ids, manifest.at("chunk").get<unsigned>());
            if (capture.readouts.size() != forced.size() + 1) {
                throw std::runtime_error("missing continuation readouts");
            }
            const std::filesystem::path dir(capture_path);
            std::filesystem::create_directories(dir);
            std::ofstream visits(dir / "visits.bin", std::ios::binary);
            std::ofstream logits(dir / "logits.bin", std::ios::binary);
            for (int v = 0; v < kVisits; ++v) {
                for (const auto& row : capture.readouts) {
                    visits.write(
                        reinterpret_cast<const char*>(capture.visits.data() +
                                                      (v * ids.size() + row.position) * kHidden),
                        kHidden * sizeof(std::uint16_t));
                }
            }
            for (const auto& row : capture.readouts) {
                logits.write(reinterpret_cast<const char*>(row.logits.data()),
                             kDomain * sizeof(float));
            }
            visits.close();
            logits.close();
            if (!visits || !logits) {
                throw std::runtime_error("cannot write qualification capture");
            }
            return 0;
        }

        const SafeTensors a4(directory / "a4.safetensors");
        const SafeTensors a16(directory / "a16.safetensors");
        const auto& ids_entry = a4.at("token_ids");
        std::vector<ninfer::TokenId> all_ids(static_cast<std::size_t>(ids_entry.shape[0]));
        const auto* raw = reinterpret_cast<const std::int64_t*>(ids_entry.bytes.data());
        for (std::size_t i = 0; i < all_ids.size(); ++i) {
            all_ids[i] = static_cast<ninfer::TokenId>(raw[i]);
        }
        const std::vector<double> spread =
            visit_errors(reinterpret_cast<const std::uint16_t*>(a16.at("visits").bytes.data()), a4,
                         all_ids.size());
        std::printf("oracle a16 vs a4 visit spread max %.3e\n",
                    *std::max_element(spread.begin(), spread.end()));

        for (const auto codec : {ninfer::KvCacheStorage::BFloat16,
                                 ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64}) {
            const bool bf16        = codec == ninfer::KvCacheStorage::BFloat16;
            const char* codec_name = bf16 ? "bf16" : "rk4v4";
            const Bounds bounds    = bf16 ? kBf16Bounds : kRk4v4Bounds;
            const Capture capture  = run(view, device, codec, prompt_ids, all_ids);
            for (const auto* fixture : {&a4, &a16}) {
                const bool route      = fixture == &a4;
                const Metrics m       = compare(capture, *fixture, spread, all_ids.size());
                const std::string tag = std::string(route ? "a4/" : "a16/") + codec_name;
                std::printf("%s: top-1 %d/%d, KL mean %.3e max %.3e, hidden rel max %.3e, visit "
                            "rel max %.3e (visit %d), max visit error / oracle spread %.2f\n",
                            tag.c_str(), m.top1_agree, m.readouts, m.kl_mean, m.kl_max,
                            m.hidden_rel_max, m.visit_rel_max, m.visit_rel_argmax,
                            m.visit_ratio_max);
                expect(m.readouts == static_cast<int>(all_ids.size() - prompt_ids.size()) + 1,
                       tag + ": unexpected readout count");
                if (!route) { continue; }
                expect(m.top1_agree == m.readouts, tag + ": top-1 disagrees");
                expect(m.kl_mean < bounds.kl_mean && m.kl_max < bounds.kl_max,
                       tag + ": KL out of bounds");
                expect(m.visit_ratio_max < kVisitSpreadRatio,
                       tag + ": a visit output exceeds the route's quantization spread");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
