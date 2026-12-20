// Head outputs and final-norm hidden vectors of the Muse Glimmer embedding route for
// tools.parity.muse_glimmer_1_5_30b.embedding.
//
//   ninfer_muse_glimmer_1_5_30b_embedding_runner OUT_DIR bf16|fq4g32 CHUNK
//
// One text embedding (the default instruction and forty items, one of them longer than a chunk at
// CHUNK 256) runs through the family Program with the embedding adapter in
// NINFER_MUSE_GLIMMER_LORA_EMBEDDING, every item packed and then each item alone. A qualification
// observer reads every column of every span through the final RMSNorm. As the control, each item's
// whole sequence state + item runs as one ordinary cold prefill with the same adapter; the runner
// applies the same final RMSNorm to its last-layer residual at every item position. OUT_DIR
// receives layout.json (the state and item tokens and the head width), per route (packed, alone,
// control) <route>.index.i32 [N, 2] (window: -1 for the state or the item index; position in
// state + item) and <route>.hidden.f32 [N, 6656], and for packed and alone
// <route>.embedding.f32 [items, D], the head outputs before normalization.
//
// Reads NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_EMBEDDING; skips (77) without.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "ninfer/ops/rmsnorm.h"
#include "runtime/lora/bank.h"
#include "targets/muse_glimmer/impl/runtime/api_impl.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"
#include "targets/muse_glimmer_1_5_30b/impl/variant.h"
#include <ninfer/targets/muse_glimmer_1_5_30b/package.h>

#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace family = ninfer::targets::muse_glimmer;
using ninfer::DType;
using ninfer::Tensor;
using ninfer::TokenId;
using ninfer::targets::muse_glimmer_1_5_30b::Package;
using ninfer::targets::muse_glimmer_1_5_30b::detail::RuntimeModelView;
using ninfer::targets::muse_glimmer_1_5_30b::detail::TextConfig;
using ninfer::targets::muse_glimmer_1_5_30b::detail::Variant;
using ninfer::targets::muse_glimmer_1_5_30b::detail::WeightsProfile;

constexpr int kSkip            = 77;
constexpr std::int32_t kHidden = TextConfig::hidden;
constexpr int kLastLayer       = TextConfig::layers - 1;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

float bf16(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
    float out                = 0.0F;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

struct Rows {
    std::vector<std::int32_t> index;
    std::vector<float> hidden;

    // Columns [first, first + count) of a BF16 [kHidden, W] device block.
    void append(std::span<const std::int32_t> windows, std::span<const std::int32_t> positions,
                const Tensor& block, int first) {
        std::vector<std::uint16_t> bits(windows.size() * kHidden);
        check(cudaMemcpy(bits.data(),
                         static_cast<const std::uint16_t*>(block.data) +
                             static_cast<std::size_t>(first) * kHidden,
                         bits.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              "hidden copy");
        for (std::size_t c = 0; c < windows.size(); ++c) {
            index.push_back(windows[c]);
            index.push_back(positions[c]);
        }
        for (const std::uint16_t b : bits) { hidden.push_back(bf16(b)); }
    }

    void write(const std::filesystem::path& dir, const std::string& route) const {
        std::ofstream(dir / (route + ".index.i32"), std::ios::binary)
            .write(reinterpret_cast<const char*>(index.data()),
                   static_cast<std::streamsize>(index.size() * sizeof(std::int32_t)));
        std::ofstream(dir / (route + ".hidden.f32"), std::ios::binary)
            .write(reinterpret_cast<const char*>(hidden.data()),
                   static_cast<std::streamsize>(hidden.size() * sizeof(float)));
    }
};

class Capture final : public family::detail::SpanObserver {
public:
    Capture(const RuntimeModelView& model, cudaStream_t stream, std::uint32_t chunk)
        : model_(model), stream_(stream) {
        check(cudaMalloc(&normed_, sizeof(std::uint16_t) * kHidden * chunk), "normed buffer");
    }

    ~Capture() override { cudaFree(normed_); }

    Capture(const Capture&)            = delete;
    Capture& operator=(const Capture&) = delete;

    Rows* rows = nullptr;
    // Embedding windows are mapped through this (an item embedded alone is window 0).
    std::vector<std::int32_t> window_of;
    // The control's window, the first position of its next span, and the first item position.
    std::int32_t control_window = -1;
    std::uint32_t control_next  = 0;
    std::uint32_t control_first = 0;

    void layer_output(int layer, const Tensor& residual) override {
        if (control_window < 0 || layer != kLastLayer) { return; }
        const auto width = static_cast<std::uint32_t>(residual.ne[1]);
        Tensor normed(normed_, DType::BF16, {kHidden, residual.ne[1]});
        ninfer::ops::rmsnorm(residual, model_.final_norm, TextConfig::rms_epsilon, false, normed,
                             stream_);
        check(cudaStreamSynchronize(stream_), "control sync");
        const std::uint32_t begin = std::max(control_next, control_first);
        if (begin < control_next + width) {
            std::vector<std::int32_t> windows, positions;
            for (std::uint32_t at = begin; at < control_next + width; ++at) {
                windows.push_back(control_window);
                positions.push_back(static_cast<std::int32_t>(at));
            }
            rows->append(windows, positions, normed, static_cast<int>(begin - control_next));
        }
        control_next += width;
    }

    void readout(const Tensor&) override {}

    [[nodiscard]] bool every_position() const override { return control_window < 0; }

    void decision_hidden(std::span<const std::int32_t> windows,
                         std::span<const std::int32_t> positions, const Tensor& normed) override {
        check(cudaStreamSynchronize(stream_), "embedding sync");
        std::vector<std::int32_t> mapped(windows.size());
        for (std::size_t c = 0; c < windows.size(); ++c) {
            mapped[c] = windows[c] < 0 ? -1 : window_of.at(static_cast<std::size_t>(windows[c]));
        }
        rows->append(mapped, positions, normed, 0);
    }

private:
    const RuntimeModelView& model_;
    cudaStream_t stream_;
    void* normed_ = nullptr;
};

std::string ticket_text(std::uint32_t sentences, std::uint32_t seed) {
    static constexpr const char* kSubjects[] = {"The customer", "Our courier", "The warehouse",
                                                "Support", "The card issuer"};
    static constexpr const char* kVerbs[]    = {"reported", "confirmed", "disputed", "escalated",
                                                "closed"};
    static constexpr const char* kObjects[]  = {"a late delivery", "two charges on one card",
                                                "a crushed box", "the wrong shoe size",
                                                "a missing invoice"};
    std::string text;
    for (std::uint32_t index = 0; index < sentences; ++index) {
        const std::uint32_t key = index * 7U + seed * 13U;
        if (index != 0) { text += ' '; }
        text += std::string(kSubjects[key % 5U]) + ' ' + kVerbs[(key / 5U) % 5U] + ' ' +
                kObjects[(key / 25U) % 5U] + " on day " + std::to_string(index + 1U) + '.';
    }
    return text;
}

ninfer::EmbeddingInput embedding_input() {
    ninfer::EmbeddingInput input{.instruction = "Represent this document for retrieval."};
    for (const std::string& text :
         {std::string("hello"), ticket_text(3, 1), ticket_text(10, 2), ticket_text(40, 3),
          std::string("a <|eot|> b <|end_of_text|> c"), ticket_text(1, 4), ticket_text(5, 5),
          std::string("Quarterly revenue grew 12% year over year."), ticket_text(20, 7),
          ticket_text(2, 6)}) {
        input.items.push_back({.parts = {{.text = text}}});
    }
    // Thirty more short tickets, so per-item medians are stable.
    for (std::uint32_t seed = 10; seed < 40; ++seed) {
        input.items.push_back({.parts = {{.text = ticket_text(1U + seed % 8U, seed)}}});
    }
    return input;
}

std::string json_array(std::span<const TokenId> ids) {
    std::string out = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out += (i == 0 ? "" : ",") + std::to_string(ids[i]);
    }
    return out + ']';
}

void write_embeddings(const std::filesystem::path& file,
                      const std::vector<std::vector<float>>& rows) {
    std::ofstream out(file, std::ios::binary);
    for (const std::vector<float>& row : rows) {
        out.write(reinterpret_cast<const char*>(row.data()),
                  static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
}

auto run_embedding(family::detail::ProgramImpl<Variant>& program, family::DecisionPrompt prompt,
                   std::int32_t adapter, std::uint32_t dimensions) {
    if (!program.ensure_adapter_resident(adapter, [](std::uint32_t) {}, nullptr)) {
        throw std::runtime_error("adapter could not be made resident");
    }
    const ninfer::runtime::ResolvedDecisionOptions options{
        .adapter              = adapter,
        .allow_prefix_reuse   = false,
        .readout              = ninfer::runtime::BranchReadout::Embedding,
        .embedding_dimensions = dimensions};
    auto base = program.plan_decision_base(prompt, options);
    auto plan = program.plan_decision_for_lane(0, prompt, base, {});
    auto step = program.start_decision_lane(0, std::move(prompt), std::move(plan), {});
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    auto outcome = program.take_decision_lane(0);
    program.evict_retained_lane(0);
    return outcome;
}

void run_prefill(family::detail::ProgramImpl<Variant>& program, const std::vector<TokenId>& ids,
                 std::int32_t adapter) {
    if (!program.ensure_adapter_resident(adapter, [](std::uint32_t) {}, nullptr)) {
        throw std::runtime_error("adapter could not be made resident");
    }
    family::PreparedPrompt prompt{.token_ids = ids, .reusable = false};
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.adapter                 = adapter;
    execution.requested_output_tokens = 1;
    execution.allow_prefix_reuse      = false;
    execution.sampling.temperature    = 0.0F;
    auto base                         = program.plan_request_base(prompt, execution);
    auto plan                         = program.plan_request_for_lane(0, prompt, base, {});
    auto step = program.start_prefill_lane(0, std::move(prompt), std::move(plan), {});
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    program.resolve_prefill_lane(0, true);
    program.evict_retained_lane(0);
}

} // namespace

int main(int argc, char** argv) {
    const char* weights  = std::getenv("NINFER_MUSE_GLIMMER_WEIGHTS");
    const char* embedder = std::getenv("NINFER_MUSE_GLIMMER_LORA_EMBEDDING");
    if (weights == nullptr || *weights == '\0' || embedder == nullptr || *embedder == '\0') {
        std::cout << "SKIP: NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_EMBEDDING "
                     "are required\n";
        return kSkip;
    }
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " OUT_DIR bf16|fq4g32 CHUNK\n";
        return 2;
    }
    const std::filesystem::path pool =
        std::filesystem::temp_directory_path() /
        ("ninfer_muse_glimmer_embedding_runner_" + std::to_string(::getpid()));
    try {
        const std::filesystem::path out_dir(argv[1]);
        std::filesystem::create_directories(out_dir);
        const std::string kv = argv[2];
        if (kv != "bf16" && kv != "fq4g32") {
            throw std::invalid_argument("the KV codec must be bf16 or fq4g32");
        }
        std::filesystem::remove_all(pool);
        std::filesystem::create_directories(pool);
        std::filesystem::create_symlink(std::filesystem::absolute(embedder),
                                        pool / "embedder.lora.ninfer");

        ninfer::artifact::Reader reader{std::filesystem::path(weights)};
        ninfer::DeviceContext device(0);
        ninfer::EngineOptions options;
        options.max_context     = 4096;
        options.max_concurrency = 1;
        options.prefill_chunk   = static_cast<std::uint32_t>(std::stoul(argv[3]));
        options.kv_cache        = kv == "fq4g32" ? ninfer::KvCacheStorage::FractionalQ4Group32
                                                 : ninfer::KvCacheStorage::BFloat16;
        options.vision_mode     = ninfer::VisionMode::Off;
        options.use_cuda_graph  = false;
        options.lora.directory  = pool;
        options.lora.slots      = 1;

        ninfer::artifact::Binder binder(reader);
        auto load_plan = Package::plan_load(binder, options, WeightsProfile::Int4);
        auto materialized =
            ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
        auto model = Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
        auto discovery        = Package::discover_lora(options, WeightsProfile::Int4);
        const auto slots      = discovery.startup_slots();
        const auto dimensions = static_cast<std::uint32_t>(discovery.pool.at(0).embedding.dim);
        (void)Package::attach_lora(*model, std::move(discovery), device);
        auto planner               = family::make_sequence_planner<Variant>(device, options, slots);
        const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
        auto plan                  = std::move(planner).finalize(groups);
        const RuntimeModelView& view = model->impl().data.runtime;
        family::detail::ProgramImpl<Variant> program(view, *plan.impl_, device, Package::model_id,
                                                     Package::weights_id, {});
        const Package::Frontend frontend =
            Package::make_frontend(*model, ninfer::PrefixCheckpointPolicy::StableTurn);

        const ninfer::EmbeddingInput input    = embedding_input();
        const family::DecisionPrompt prepared = frontend.prepare_embedding(input);
        const std::vector<TokenId> state(prepared.state.token_ids.begin(),
                                         prepared.state.token_ids.end());
        {
            std::string layout = "{\"state\":" + json_array(state) + ",\"items\":[";
            for (std::size_t b = 0; b < prepared.branches.size(); ++b) {
                const ninfer::DecisionBranch& branch = prepared.branches[b];
                layout +=
                    std::string(b == 0 ? "" : ",") +
                    json_array(
                        std::span(prepared.branch_tokens).subspan(branch.begin, branch.length));
            }
            std::ofstream(out_dir / "layout.json")
                << layout << "],\"dimensions\":" << dimensions << "}\n";
        }

        Capture capture(view, device.stream, options.prefill_chunk);
        program.observer = &capture;
        {
            Rows rows;
            capture.rows = &rows;
            capture.window_of.resize(input.items.size());
            std::iota(capture.window_of.begin(), capture.window_of.end(), 0);
            const auto outcome = run_embedding(program, prepared, 0, dimensions);
            std::cout << kv << "/" << options.prefill_chunk << " packed: passes "
                      << outcome.branch_passes << " long chunks " << outcome.long_branch_chunks
                      << '\n';
            rows.write(out_dir, "packed");
            write_embeddings(out_dir / "packed.embedding.f32", outcome.embeddings);
        }
        {
            Rows rows;
            capture.rows = &rows;
            std::vector<std::vector<float>> embeddings;
            for (std::size_t i = 0; i < input.items.size(); ++i) {
                ninfer::EmbeddingInput single = input;
                single.items                  = {input.items[i]};
                capture.window_of             = {static_cast<std::int32_t>(i)};
                auto outcome =
                    run_embedding(program, frontend.prepare_embedding(single), 0, dimensions);
                embeddings.push_back(std::move(outcome.embeddings.at(0)));
            }
            rows.write(out_dir, "alone");
            write_embeddings(out_dir / "alone.embedding.f32", embeddings);
        }
        {
            Rows rows;
            capture.rows          = &rows;
            capture.control_first = static_cast<std::uint32_t>(state.size());
            for (std::size_t b = 0; b < prepared.branches.size(); ++b) {
                const ninfer::DecisionBranch& branch = prepared.branches[b];
                std::vector<TokenId> ids             = state;
                ids.insert(ids.end(), prepared.branch_tokens.begin() + branch.begin,
                           prepared.branch_tokens.begin() + branch.begin + branch.length);
                capture.control_window = static_cast<std::int32_t>(b);
                capture.control_next   = 0;
                run_prefill(program, ids, 0);
            }
            capture.control_window = -1;
            rows.write(out_dir, "control");
        }
        program.observer = nullptr;
        std::filesystem::remove_all(pool);
        std::cout << "wrote " << out_dir << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove_all(pool);
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
