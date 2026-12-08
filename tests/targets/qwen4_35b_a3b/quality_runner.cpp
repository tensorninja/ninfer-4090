// Every-position logits of the Qwen4 Text Program for tools.parity.qwen4_35b_a3b.quality.
//
//   ninfer_qwen4_35b_a3b_quality_runner IDS.npy OUT_DIR KV [FIRST COUNT]
//
// IDS.npy is the quality gate's I64 [W,L] window matrix. Each window runs as one cold prefill of
// one lane (prefill chunk L) and writes OUT_DIR/logits-<w>.bin: BF16 [L, 248077], the head's
// logits over the token domain at every position. KV is bf16, int8, rk8v4, rk4v4 or rk2v4-e8. The
// first window then runs a second time and must reproduce every logit bit (cold prefill
// reproducibility).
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

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::Tensor;
using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;
namespace family = ninfer::targets::qwen4;

constexpr int kSkip   = 77;
constexpr int kDomain = TextConfig::token_domain;
constexpr int kRows   = TextConfig::vocab_rows;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// A little-endian I64 C-order .npy matrix.
std::vector<std::int64_t> read_npy(const std::filesystem::path& path, std::size_t& rows,
                                   std::size_t& columns) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path.string()); }
    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { throw std::runtime_error("not an npy file"); }
    std::uint32_t header_bytes = 0;
    if (magic[6] == 1) {
        std::uint16_t short_bytes = 0;
        in.read(reinterpret_cast<char*>(&short_bytes), 2);
        header_bytes = short_bytes;
    } else {
        in.read(reinterpret_cast<char*>(&header_bytes), 4);
    }
    std::string header(header_bytes, '\0');
    in.read(header.data(), header_bytes);
    if (header.find("'<i8'") == std::string::npos ||
        header.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error("ids must be a C-order little-endian int64 matrix");
    }
    const auto shape = header.substr(header.find('(') + 1);
    rows             = std::stoull(shape);
    columns          = std::stoull(shape.substr(shape.find(',') + 1));
    std::vector<std::int64_t> values(rows * columns);
    in.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(std::int64_t)));
    if (!in) { throw std::runtime_error("truncated npy payload"); }
    return values;
}

// Copies the readout logits of every position, token domain only, in position order.
class Capture final : public family::detail::SpanObserver {
public:
    explicit Capture(std::size_t positions)
        : logits(positions * static_cast<std::size_t>(kDomain)) {}

    void readout(std::uint32_t first, const Tensor&, const Tensor& block) override {
        const auto count = static_cast<std::size_t>(block.ne[1]);
        if ((first + count) * kDomain > logits.size()) {
            throw std::logic_error("capture overflow");
        }
        check(cudaDeviceSynchronize(), "readout sync");
        check(cudaMemcpy2D(logits.data() + static_cast<std::size_t>(first) * kDomain,
                           kDomain * sizeof(std::uint16_t), block.data,
                           kRows * sizeof(std::uint16_t), kDomain * sizeof(std::uint16_t), count,
                           cudaMemcpyDeviceToHost),
              "readout copy");
    }

    [[nodiscard]] bool every_position() const override { return true; }

    std::vector<std::uint16_t> logits;
};

ninfer::KvCacheStorage parse_kv(const std::string& name) {
    if (name == "bf16") { return ninfer::KvCacheStorage::BFloat16; }
    if (name == "int8") { return ninfer::KvCacheStorage::Int8Group64; }
    if (name == "rk8v4") { return ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64; }
    if (name == "rk4v4") { return ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64; }
    if (name == "rk2v4-e8") { return ninfer::KvCacheStorage::RK2V4E8; }
    throw std::invalid_argument("KV must be bf16|int8|rk8v4|rk4v4|rk2v4-e8");
}

std::vector<std::uint16_t> run_window(family::detail::ProgramImpl<Variant>& program,
                                      const std::vector<ninfer::TokenId>& ids) {
    Capture capture(ids.size());
    program.observer = &capture;
    family::PreparedPrompt prompt{.token_ids = ids, .reasoning = {}, .tools_json = {},
                                  .reusable = false};
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = 1;
    execution.allow_prefix_reuse      = false;
    execution.sampling.temperature    = 0.0F;
    auto base = program.plan_request_base(prompt, execution);
    auto plan = program.plan_request_for_lane(0, prompt, base, {});
    auto step = program.start_prefill_lane(0, std::move(prompt), std::move(plan));
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    program.resolve_prefill_lane(0, true);
    program.observer = nullptr;
    return std::move(capture.logits);
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    if (argc != 4 && argc != 6) {
        std::cerr << "usage: " << argv[0]
                  << " IDS.npy OUT_DIR bf16|int8|rk8v4|rk4v4|rk2v4-e8 [FIRST COUNT]\n";
        return 2;
    }
    try {
        std::size_t windows = 0, length = 0;
        const auto ids = read_npy(argv[1], windows, length);
        const std::filesystem::path out_dir(argv[2]);
        std::filesystem::create_directories(out_dir);
        const auto kv           = parse_kv(argv[3]);
        const std::size_t first = argc == 6 ? std::stoull(argv[4]) : 0;
        const std::size_t count = argc == 6 ? std::stoull(argv[5]) : windows - first;
        if (first + count > windows) { throw std::invalid_argument("window range out of bounds"); }

        ninfer::artifact::Reader reader{std::filesystem::path(weights)};
        ninfer::DeviceContext device(0);
        ninfer::EngineOptions options;
        options.max_context     = static_cast<std::uint32_t>(length) + 256U;
        options.max_concurrency = 1;
        options.prefill_chunk   = static_cast<std::uint32_t>(length);
        options.kv_cache        = kv;
        options.vision_mode     = ninfer::VisionMode::Off;

        ninfer::artifact::Binder binder(reader);
        auto load_plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
        auto materialized =
            ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
        const auto model =
            Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
        auto planner               = family::make_sequence_planner<Variant>(device, options);
        const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
        auto plan                  = std::move(planner).finalize(groups);
        family::detail::ProgramImpl<Variant> program(model->impl().data.runtime, *plan.impl_,
                                                     device, Package::model_id, "groupwise-int",
                                                     {});

        std::vector<std::uint16_t> first_logits;
        for (std::size_t w = first; w < first + count; ++w) {
            std::vector<ninfer::TokenId> window(length);
            for (std::size_t t = 0; t < length; ++t) {
                window[t] = static_cast<ninfer::TokenId>(ids[w * length + t]);
            }
            const auto started = std::chrono::steady_clock::now();
            auto logits        = run_window(program, window);
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            const auto path = out_dir / ("logits-" + std::to_string(w) + ".bin");
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(std::uint16_t)));
            if (!out) { throw std::runtime_error("cannot write " + path.string()); }
            std::cout << "window " << w << ": " << length << " tokens, " << seconds
                      << " s with every-position readout\n"
                      << std::flush;
            if (w == first) { first_logits = std::move(logits); }
        }

        const auto window0 = std::vector<ninfer::TokenId>(ids.begin() + first * length,
                                                          ids.begin() + (first + 1) * length);
        const auto again   = run_window(program, window0);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < again.size(); ++i) {
            differing += again[i] != first_logits[i] ? 1U : 0U;
        }
        std::cout << "reproducibility: window " << first << " rerun differs in " << differing
                  << " of " << again.size() << " logits\n";
        return differing == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
