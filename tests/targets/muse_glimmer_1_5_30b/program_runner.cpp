// Teacher-forced logits of the Muse Glimmer Program for the frozen oracle corpus, in the scorer's
// format (tools/parity/muse_glimmer_1_5_30b/score.py --logits DIR): one FP32 [T, 202048]
// `<case>.logits.bin` per case, row t predicting token t+1.
//
//   ninfer_muse_glimmer_1_5_30b_program_runner ARTIFACT CORPUS OUT
//       [--kv fq4g32|bf16] [--chunk N] [--decode-tail N] [--cases a,b] [--layers DIR]
//       [--lora-dir DIR --adapter NAME]
//
// Rows [0, T-D) come from one cold chunked prefill: the runner reads each chunk's final residual
// through the Program's span observer and applies the family's readout Ops (plain final RMSNorm
// into the token codec, the W4A8 output head, the scaled softcap). Rows [T-D, T) come from D eager
// teacher-forced decode rounds, read from the Program's own readout. `--layers` writes the
// residual after every layer for the prefill rows as BF16 [52, T, 6656] `<case>.layers.bin`.
// A case may carry `first_row`; the file then holds only rows [first_row, T). `--adapter` runs
// every case under the named adapter of the `--lora-dir` pool, staged into a one-slot bank.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "ninfer/ops/affine_linear.h"
#include "ninfer/ops/softcap.h"
#include "runtime/lora/bank.h"
#include "targets/muse_glimmer/impl/runtime/api_impl.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"
#include "targets/muse_glimmer_1_5_30b/impl/variant.h"
#include <ninfer/targets/muse_glimmer_1_5_30b/package.h>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace family = ninfer::targets::muse_glimmer;
using ninfer::DType;
using ninfer::Tensor;
using ninfer::targets::muse_glimmer_1_5_30b::Package;
using ninfer::targets::muse_glimmer_1_5_30b::detail::RuntimeModelView;
using ninfer::targets::muse_glimmer_1_5_30b::detail::TextConfig;
using ninfer::targets::muse_glimmer_1_5_30b::detail::Variant;
using ninfer::targets::muse_glimmer_1_5_30b::detail::WeightsProfile;

constexpr std::int32_t kD     = TextConfig::hidden;
constexpr std::int32_t kVocab = TextConfig::vocab_rows;
constexpr std::int32_t kBlock = 128; // readout columns per head call

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc(&data, bytes), "cudaMalloc"); }

    ~DeviceBuffer() { cudaFree(data); }

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data                                   = nullptr;
};

// Receives the Program's spans and writes the case file row by row.
class Capture final : public family::detail::SpanObserver {
public:
    Capture(const RuntimeModelView& model, cudaStream_t stream, std::ofstream& out,
            std::ofstream* layers, std::size_t positions, std::size_t first_row)
        : model_(model), stream_(stream), out_(out), layers_(layers), positions_(positions),
          first_row_(first_row), codes_(static_cast<std::size_t>(kD) * kBlock),
          scales_(sizeof(std::uint16_t) * kBlock),
          sums_(sizeof(std::int32_t) * kBlock * (kD / TextConfig::weight_group)),
          head_(sizeof(std::uint16_t) * static_cast<std::size_t>(kVocab) * kBlock),
          logits_(sizeof(float) * static_cast<std::size_t>(kVocab) * kBlock),
          host_(static_cast<std::size_t>(kVocab) * kBlock) {
        if (layers_ != nullptr) {
            layer_rows_.resize(static_cast<std::size_t>(TextConfig::layers));
        }
    }

    bool decoding            = false;
    std::size_t rows_seen    = 0;

    void layer_output(int layer, const Tensor& residual) override {
        if (decoding) { return; }
        const std::int32_t columns = static_cast<std::int32_t>(residual.ne[1]);
        if (layers_ != nullptr) {
            std::vector<std::uint16_t>& rows = layer_rows_[static_cast<std::size_t>(layer)];
            const std::size_t first          = rows.size();
            rows.resize(first + static_cast<std::size_t>(columns) * kD);
            check(cudaMemcpyAsync(rows.data() + first, residual.data,
                                  sizeof(std::uint16_t) * static_cast<std::size_t>(columns) * kD,
                                  cudaMemcpyDeviceToHost, stream_),
                  "layer copy");
        }
        if (layer != TextConfig::layers - 1) { return; }
        for (std::int32_t begin = 0; begin < columns; begin += kBlock) {
            const std::int32_t n = std::min(kBlock, columns - begin);
            const Tensor hidden(static_cast<std::uint16_t*>(residual.data) +
                                    static_cast<std::size_t>(begin) * kD,
                                DType::BF16, {kD, n});
            const ninfer::ops::TokenInt8 x{
                .codes  = Tensor(codes_.data, DType::I8, {kD, n}),
                .scales = Tensor(scales_.data, DType::FP16, {n}),
                .sums   = Tensor(sums_.data, DType::I32, {n, kD / TextConfig::weight_group})};
            ninfer::ops::rmsnorm_token_int8(hidden, model_.final_norm, TextConfig::rms_epsilon,
                                            false, x, nullptr, stream_);
            const std::array<ninfer::ops::AffineProjection, 1> head{ninfer::ops::AffineProjection{
                .weight = model_.output_head, .out = Tensor(head_.data, DType::BF16, {kVocab, n})}};
            ninfer::ops::fractional_linear(x, head, stream_);
            Tensor logits(logits_.data, DType::FP32, {kVocab, n});
            ninfer::ops::scaled_tanh_softcap(Tensor(head_.data, DType::BF16, {kVocab, n}),
                                             TextConfig::output_multiplier,
                                             TextConfig::logit_softcap, logits, stream_);
            write_rows(logits, n);
        }
    }

    void readout(const Tensor& logits) override {
        if (decoding) { write_rows(logits, static_cast<std::int32_t>(logits.ne[1])); }
    }

    void flush_layers() {
        if (layers_ == nullptr) { return; }
        check(cudaStreamSynchronize(stream_), "layer sync");
        for (const auto& rows : layer_rows_) {
            layers_->write(reinterpret_cast<const char*>(rows.data()),
                           static_cast<std::streamsize>(rows.size() * sizeof(std::uint16_t)));
        }
    }

private:
    void write_rows(const Tensor& logits, std::int32_t n) {
        const std::size_t first = rows_seen;
        rows_seen += static_cast<std::size_t>(n);
        if (rows_seen > positions_) { throw std::logic_error("runner wrote too many rows"); }
        if (rows_seen <= first_row_) { return; }
        const std::size_t skip  = first_row_ > first ? first_row_ - first : 0;
        const std::size_t bytes = sizeof(float) * static_cast<std::size_t>(kVocab) * (n - skip);
        check(cudaMemcpyAsync(host_.data(),
                              static_cast<const float*>(logits.data) +
                                  skip * static_cast<std::size_t>(kVocab),
                              bytes, cudaMemcpyDeviceToHost, stream_),
              "logits copy");
        check(cudaStreamSynchronize(stream_), "logits sync");
        out_.write(reinterpret_cast<const char*>(host_.data()),
                   static_cast<std::streamsize>(bytes));
    }

    const RuntimeModelView& model_;
    cudaStream_t stream_;
    std::ofstream& out_;
    std::ofstream* layers_;
    std::size_t positions_;
    std::size_t first_row_;
    DeviceBuffer codes_, scales_, sums_, head_, logits_;
    std::vector<float> host_;
    std::vector<std::vector<std::uint16_t>> layer_rows_;
};

struct Arguments {
    std::filesystem::path artifact, corpus, out, layers, lora_dir;
    std::string adapter;
    ninfer::KvCacheStorage kv = ninfer::KvCacheStorage::FractionalQ4Group32;
    std::uint32_t chunk       = 2048;
    std::uint32_t decode_tail = 0;
    std::set<std::string> cases;
};

Arguments parse(int argc, char** argv) {
    if (argc < 4) {
        throw std::invalid_argument("usage: ARTIFACT CORPUS OUT [--kv fq4g32|bf16] [--chunk N] "
                                    "[--decode-tail N] [--cases a,b] [--layers DIR] "
                                    "[--lora-dir DIR --adapter NAME]");
    }
    Arguments a{.artifact = argv[1], .corpus = argv[2], .out = argv[3]};
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + arg); }
        const std::string value = argv[++i];
        if (arg == "--kv") {
            if (value == "fq4g32") {
                a.kv = ninfer::KvCacheStorage::FractionalQ4Group32;
            } else if (value == "bf16") {
                a.kv = ninfer::KvCacheStorage::BFloat16;
            } else {
                throw std::invalid_argument("--kv must be fq4g32 or bf16");
            }
        } else if (arg == "--chunk") {
            a.chunk = static_cast<std::uint32_t>(std::stoul(value));
        } else if (arg == "--decode-tail") {
            a.decode_tail = static_cast<std::uint32_t>(std::stoul(value));
        } else if (arg == "--layers") {
            a.layers = value;
        } else if (arg == "--lora-dir") {
            a.lora_dir = value;
        } else if (arg == "--adapter") {
            a.adapter = value;
        } else if (arg == "--cases") {
            std::stringstream list(value);
            for (std::string name; std::getline(list, name, ',');) { a.cases.insert(name); }
        } else {
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    if (a.lora_dir.empty() != a.adapter.empty()) {
        throw std::invalid_argument("--lora-dir and --adapter go together");
    }
    return a;
}

// The bank of a `--lora-dir` pool and the pool index of `--adapter`; slots zero without a pool.
struct Lora {
    ninfer::runtime::lora::StartupSlots slots;
    std::int32_t adapter = -1;
};

void run_case(const RuntimeModelView& model, ninfer::DeviceContext& device, const Arguments& args,
              const Lora& lora, const std::string& name, const std::vector<ninfer::TokenId>& ids,
              std::uint32_t first_row, const nlohmann::json& media) {
    const auto total                  = static_cast<std::uint32_t>(ids.size());
    const std::uint32_t tail          = std::min(args.decode_tail, total - 1U);
    const std::uint32_t prompt_tokens = total - tail;

    ninfer::EngineOptions options;
    options.max_context        = ((total + 16U + 63U) / 64U) * 64U;
    options.max_concurrency    = 1;
    options.prefill_chunk      = args.chunk;
    options.kv_cache           = args.kv;
    options.use_cuda_graph     = false;
    options.vision_mode        = model.vision ? ninfer::VisionMode::On : ninfer::VisionMode::Off;
    auto planner = family::make_sequence_planner<Variant>(device, options, lora.slots);
    const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
    auto plan                  = std::move(planner).finalize(groups);
    family::detail::ProgramImpl<Variant> program(model, *plan.impl_, device, Package::model_id,
                                                 Package::weights_id, {});

    std::ofstream out(args.out / (name + ".logits.bin"), std::ios::binary);
    std::ofstream layers;
    if (!args.layers.empty()) {
        layers.open(args.layers / (name + ".layers.bin"), std::ios::binary);
    }
    Capture capture(model, device.stream, out, args.layers.empty() ? nullptr : &layers, total,
                    first_row);
    program.observer = &capture;
    if (!program.ensure_adapter_resident(lora.adapter, [](std::uint32_t) {}, nullptr)) {
        throw std::runtime_error("the adapter could not be staged");
    }

    family::PreparedPrompt prompt{
        .token_ids = std::vector<ninfer::TokenId>(ids.begin(), ids.begin() + prompt_tokens),
        .reusable  = false};
    for (const auto& entry : media) {
        const auto source = args.corpus.parent_path() / entry.at("source").get<std::string>();
        const auto begin  = entry.at("begin").get<std::uint32_t>();
        const bool video  = ids.at(begin) == family::kVideo;
        std::ifstream file(source, std::ios::binary);
        if (!file) { throw std::runtime_error("cannot open fixture " + source.string()); }
        const std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
        auto& span = prompt.media.emplace_back();
        span.kind  = video ? ninfer::MediaKind::Video : ninfer::MediaKind::Image;
        span.item =
            ninfer::media::muse_glimmer::preprocess(bytes, video, options.vision_max_tokens);
        const auto rows = static_cast<std::uint32_t>(span.item.rows());
        if (span.item.groups.size() != 1 || begin + rows > prompt_tokens ||
            !std::all_of(ids.begin() + begin, ids.begin() + begin + rows, [video](const auto id) {
                return id == (video ? family::kVideo : family::kPatch);
            })) {
            throw std::invalid_argument("expected one complete visual group in the prefill");
        }
        span.first_token = begin;
        span.token_count = rows;
        span.runs.push_back({begin, rows, 0, 0});
    }
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = tail + 1U;
    execution.allow_prefix_reuse      = false;
    execution.adapter                 = lora.adapter;
    auto base                         = program.plan_request_base(prompt, execution);
    auto lane_plan                    = program.plan_request_for_lane(0, prompt, base, {});
    std::optional<DeviceBuffer> features;
    ninfer::runtime::TransientRegion transient;
    if (const auto size = lane_plan.summary().transient_bytes) {
        features.emplace(size);
        transient = {static_cast<std::byte*>(features->data), size, 256};
    }
    auto step = program.start_prefill_lane(0, std::move(prompt), std::move(lane_plan), transient);
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    capture.flush_layers();
    if (tail > 0) { program.lanes[0].ledger.back() = ids[prompt_tokens]; }
    program.resolve_prefill_lane(0, false);
    capture.decoding                              = true;
    const std::uint32_t lanes[1]                  = {0};
    const ninfer::runtime::RoundBudget budgets[1] = {{.generated_tokens_remaining = tail + 1U}};
    for (std::uint32_t position = prompt_tokens; position < total; ++position) {
        (void)program.decode_batch(lanes, budgets);
        if (position + 1 < total) { program.lanes[0].ledger.back() = ids[position + 1]; }
        const std::uint32_t accepted[1] = {1};
        const std::uint8_t no[1]        = {0};
        program.resolve_pending_batch(lanes, accepted, no, no);
    }
    program.retire_lane(0);
    device.synchronize();
    if (capture.rows_seen != total) {
        throw std::runtime_error(name + ": read " + std::to_string(capture.rows_seen) +
                                 " rows for " + std::to_string(total) + " positions");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Arguments args = parse(argc, argv);
        std::filesystem::create_directories(args.out);
        if (!args.layers.empty()) { std::filesystem::create_directories(args.layers); }
        std::ifstream corpus_file(args.corpus);
        const auto corpus = nlohmann::json::parse(corpus_file);

        ninfer::artifact::Reader reader{args.artifact};
        ninfer::DeviceContext device(0);
        ninfer::artifact::Binder binder(reader);
        family::StartupFeatures features;
        for (const auto& entry : corpus.at("cases")) { features.vision |= entry.contains("media"); }
        auto load_plan = Package::plan_load(binder, features, WeightsProfile::Int4);
        auto materialized =
            ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
        const auto model =
            Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
        device.synchronize();
        Lora lora;
        if (!args.lora_dir.empty()) {
            ninfer::EngineOptions options;
            options.lora.directory = args.lora_dir;
            options.lora.slots     = 1;
            auto discovery         = Package::discover_lora(options, WeightsProfile::Int4);
            lora.slots             = discovery.startup_slots();
            const auto attached    = Package::attach_lora(*model, std::move(discovery), device);
            device.synchronize();
            for (std::size_t i = 0; i < attached.adapters.size(); ++i) {
                if (attached.adapters[i].name == args.adapter) {
                    lora.adapter = static_cast<std::int32_t>(i);
                }
            }
            if (lora.adapter < 0) {
                throw std::invalid_argument("adapter " + args.adapter + " is not in the pool");
            }
        }
        const RuntimeModelView& view = model->impl().data.runtime;

        for (const auto& entry : corpus.at("cases")) {
            const auto name = entry.at("name").get<std::string>();
            if (!args.cases.empty() && args.cases.count(name) == 0) { continue; }
            const auto ids = entry.at("ids").get<std::vector<ninfer::TokenId>>();
            const auto first_row = entry.value("first_row", 0U);
            if (first_row >= ids.size()) { throw std::invalid_argument(name + ": first_row"); }
            run_case(view, device, args, lora, name, ids, first_row,
                     entry.value("media", nlohmann::json::array()));
            std::cout << name << " " << ids.size() << " positions\n" << std::flush;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
