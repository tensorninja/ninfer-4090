// Readouts of the Muse Glimmer decision route for tools.parity.muse_glimmer_1_5_30b.decision.
//
//   ninfer_muse_glimmer_1_5_30b_decision_runner OUT_DIR bf16|fq4g32 CHUNK [DECISIONS]
//
// DECISIONS (default 1) text decisions, each a ticket state of its own length and content with
// the same four questions (one of them 48 options long), run through the family Program at
// prefill chunk CHUNK with the decision adapter in NINFER_MUSE_GLIMMER_LORA_DECISION, every
// question packed and then each question alone. The span observer reads the final-norm readouts
// each decision span feeds its pointer head. As the control, each branch's whole sequence
// state + branch runs as one ordinary cold prefill with the same adapter; the runner applies the
// same final RMSNorm to its last-layer residual at the branch's readout positions. OUT_DIR
// receives layout.json (per decision, the state and branch tokens and each branch's option
// readouts; the adapter's served temperature; the served probabilities of the packed and alone
// routes, one row per window) and, per route (packed, alone, control), <route>.index.i32 [N, 2]
// (window; position in state + branch) and <route>.hidden.f32 [N, 6656]. Windows number the
// branches of all decisions in order.
//
// Reads NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_DECISION; skips (77) without.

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

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

    void append(std::int32_t window, std::int32_t position, const Tensor& block, int column) {
        std::vector<std::uint16_t> bits(kHidden);
        check(cudaMemcpy(bits.data(),
                         static_cast<const std::uint16_t*>(block.data) +
                             static_cast<std::size_t>(column) * kHidden,
                         kHidden * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              "hidden copy");
        index.push_back(window);
        index.push_back(position);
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
    Capture(const RuntimeModelView& model, cudaStream_t stream) : model_(model), stream_(stream) {
        check(cudaMalloc(&normed_, sizeof(std::uint16_t) * kHidden), "normed buffer");
    }

    ~Capture() override { cudaFree(normed_); }

    Capture(const Capture&)            = delete;
    Capture& operator=(const Capture&) = delete;

    Rows* rows = nullptr;
    // Decision windows are mapped through this (a question asked alone is window 0).
    std::vector<std::int32_t> window_of;
    // The control's window, the first position of its next span, and the positions it reads.
    std::int32_t control_window = -1;
    std::uint32_t control_next  = 0;
    std::vector<std::int32_t> control_positions;

    void layer_output(int layer, const Tensor& residual) override {
        if (control_window < 0 || layer != kLastLayer) { return; }
        const auto width = static_cast<std::uint32_t>(residual.ne[1]);
        for (const std::int32_t position : control_positions) {
            const auto at = static_cast<std::uint32_t>(position);
            if (at < control_next || at >= control_next + width) { continue; }
            const Tensor column(static_cast<std::uint16_t*>(residual.data) +
                                    static_cast<std::size_t>(at - control_next) * kHidden,
                                DType::BF16, {kHidden, 1});
            Tensor normed(normed_, DType::BF16, {kHidden, 1});
            ninfer::ops::rmsnorm(column, model_.final_norm, TextConfig::rms_epsilon, false, normed,
                                 stream_);
            check(cudaStreamSynchronize(stream_), "control sync");
            rows->append(control_window, position, normed, 0);
        }
        control_next += width;
    }

    void readout(const Tensor&) override {}

    void decision_readout(std::span<const std::int32_t> windows,
                          std::span<const std::int32_t> positions, const Tensor& normed) override {
        if (control_window >= 0) { return; }
        check(cudaStreamSynchronize(stream_), "decision sync");
        for (std::size_t c = 0; c < windows.size(); ++c) {
            rows->append(window_of.at(static_cast<std::size_t>(windows[c])), positions[c], normed,
                         static_cast<int>(c));
        }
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

// Decision 0 is a 40-sentence ticket; the others vary its length (20 to 59 sentences) and content.
ninfer::DecisionInput decision_input(std::uint32_t decision) {
    const std::uint32_t sentences = decision == 0 ? 40U : 20U + (decision * 17U) % 40U;
    ninfer::DecisionInput input{
        .state     = {{.parts = {{.text = ticket_text(sentences, 2U + decision * 3U)}}}},
        .questions = {
            {.instructions = {{.text = "Which team should handle this?"}},
             .options      = {"returns: Exchanges, refunds, wrong or damaged items",
                              "shipping: Delivery status, delays, lost packages",
                              "billing: Charges, invoices, payment problems"}},
            {.instructions = {{.text = "Does this message require urgent human attention?"}},
             .options      = {"false", "true"}},
            {.instructions = {{.text = "How frustrated is the customer?"}},
             .options      = {"Calm", "Frustrated", "Very angry"}},
        }};
    ninfer::DecisionQuestion catalogue{
        .instructions = {{.text = "Which catalogue entry matches the ticket?"}}, .options = {}};
    for (int entry = 0; entry < 48; ++entry) {
        catalogue.options.push_back("entry_" + std::to_string(entry) +
                                    ": Issue concerning catalogue entry number " +
                                    std::to_string(entry) + " and its follow-up");
    }
    input.questions.push_back(std::move(catalogue));
    return input;
}

template <class Range>
std::string json_array(const Range& values) {
    std::string out = "[";
    for (const auto& value : values) {
        if (out.size() > 1) { out += ','; }
        out += std::to_string(value);
    }
    return out + ']';
}

std::string json_rows(const std::vector<std::vector<float>>& rows) {
    std::string out = "[";
    for (const auto& row : rows) {
        if (out.size() > 1) { out += ','; }
        out += '[';
        for (std::size_t i = 0; i < row.size(); ++i) {
            char text[32];
            std::snprintf(text, sizeof text, "%s%.9g", i == 0 ? "" : ",", row[i]);
            out += text;
        }
        out += ']';
    }
    return out + ']';
}

auto run_decision(family::detail::ProgramImpl<Variant>& program, family::DecisionPrompt prompt,
                  std::int32_t adapter) {
    if (!program.ensure_adapter_resident(adapter, [](std::uint32_t) {}, nullptr)) {
        throw std::runtime_error("adapter could not be made resident");
    }
    const ninfer::runtime::ResolvedDecisionOptions options{.adapter            = adapter,
                                                           .allow_prefix_reuse = false};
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
    const char* decision = std::getenv("NINFER_MUSE_GLIMMER_LORA_DECISION");
    if (weights == nullptr || *weights == '\0' || decision == nullptr || *decision == '\0') {
        std::cout << "SKIP: NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_DECISION are "
                     "required\n";
        return kSkip;
    }
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: " << argv[0] << " OUT_DIR bf16|fq4g32 CHUNK [DECISIONS]\n";
        return 2;
    }
    const std::filesystem::path pool =
        std::filesystem::temp_directory_path() /
        ("ninfer_muse_glimmer_decision_runner_" + std::to_string(::getpid()));
    try {
        const std::filesystem::path out_dir(argv[1]);
        std::filesystem::create_directories(out_dir);
        const std::string kv = argv[2];
        if (kv != "bf16" && kv != "fq4g32") {
            throw std::invalid_argument("the KV codec must be bf16 or fq4g32");
        }
        std::filesystem::remove_all(pool);
        std::filesystem::create_directories(pool);
        std::filesystem::create_symlink(std::filesystem::absolute(decision),
                                        pool / "decider.lora.ninfer");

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
        auto discovery   = Package::discover_lora(options, WeightsProfile::Int4);
        const auto slots = discovery.startup_slots();
        (void)Package::attach_lora(*model, std::move(discovery), device);
        auto planner               = family::make_sequence_planner<Variant>(device, options, slots);
        const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
        auto plan                  = std::move(planner).finalize(groups);
        const RuntimeModelView& view = model->impl().data.runtime;
        family::detail::ProgramImpl<Variant> program(view, *plan.impl_, device, Package::model_id,
                                                     Package::weights_id, {});
        const Package::Frontend frontend =
            Package::make_frontend(*model, ninfer::PrefixCheckpointPolicy::StableTurn);

        const std::uint32_t decisions = argc == 5 ? std::stoul(argv[4]) : 1U;
        if (decisions == 0) { throw std::invalid_argument("DECISIONS must be at least 1"); }

        Capture capture(view, device.stream);
        program.observer = &capture;
        std::vector<std::vector<float>> packed_probabilities, alone_probabilities;
        Rows packed_rows, alone_rows, control_rows;
        std::string layout        = "{\"decisions\":[";
        std::int32_t first_window = 0;
        for (std::uint32_t d = 0; d < decisions; ++d) {
            const ninfer::DecisionInput input     = decision_input(d);
            const family::DecisionPrompt prepared = frontend.prepare_decision(input);
            const std::vector<TokenId> state(prepared.state.token_ids.begin(),
                                             prepared.state.token_ids.end());
            const auto windows = static_cast<std::int32_t>(prepared.branches.size());

            capture.rows = &packed_rows;
            capture.window_of.clear();
            for (std::int32_t w = 0; w < windows; ++w) {
                capture.window_of.push_back(first_window + w);
            }
            const auto outcome = run_decision(program, prepared, 0);
            std::cout << kv << "/" << options.prefill_chunk << " decision " << d << " state "
                      << state.size() << " packed: passes " << outcome.branch_passes
                      << " long chunks " << outcome.long_branch_chunks << '\n';
            packed_probabilities.insert(packed_probabilities.end(), outcome.probabilities.begin(),
                                        outcome.probabilities.end());

            capture.rows = &alone_rows;
            for (std::size_t q = 0; q < input.questions.size(); ++q) {
                ninfer::DecisionInput single = input;
                single.questions             = {input.questions[q]};
                capture.window_of            = {first_window + static_cast<std::int32_t>(q)};
                alone_probabilities.push_back(
                    run_decision(program, frontend.prepare_decision(single), 0)
                        .probabilities.at(0));
            }

            capture.rows = &control_rows;
            for (std::size_t b = 0; b < prepared.branches.size(); ++b) {
                const ninfer::DecisionBranch& branch = prepared.branches[b];
                std::vector<TokenId> ids             = state;
                ids.insert(ids.end(), prepared.branch_tokens.begin() + branch.begin,
                           prepared.branch_tokens.begin() + branch.begin + branch.length);
                const auto base           = static_cast<std::int32_t>(state.size());
                capture.control_positions = {base + static_cast<std::int32_t>(branch.length) - 1};
                for (const std::uint32_t readout : branch.option_readouts) {
                    capture.control_positions.push_back(base + static_cast<std::int32_t>(readout));
                }
                capture.control_window = first_window + static_cast<std::int32_t>(b);
                capture.control_next   = 0;
                run_prefill(program, ids, 0);
            }
            capture.control_window = -1;
            first_window += windows;

            layout += std::string(d == 0 ? "" : ",") + "{\"state\":" + json_array(state) +
                      ",\"branch_tokens\":" + json_array(prepared.branch_tokens) +
                      ",\"branches\":[";
            for (std::size_t b = 0; b < prepared.branches.size(); ++b) {
                const ninfer::DecisionBranch& branch = prepared.branches[b];
                layout += std::string(b == 0 ? "" : ",") +
                          "{\"begin\":" + std::to_string(branch.begin) +
                          ",\"length\":" + std::to_string(branch.length) +
                          ",\"option_readouts\":" + json_array(branch.option_readouts) + '}';
            }
            layout += "]}";
        }
        program.observer = nullptr;
        packed_rows.write(out_dir, "packed");
        alone_rows.write(out_dir, "alone");
        control_rows.write(out_dir, "control");

        const std::string tag = kv + "/" + std::to_string(options.prefill_chunk);
        char temperature[32];
        std::snprintf(temperature, sizeof temperature, "%.9g",
                      view.lora->decision_temperatures.front());
        layout += "],\"temperature\":" + std::string(temperature) + ",\"routes\":{\"" + tag +
                  "/packed\":" + json_rows(packed_probabilities) + ",\"" + tag +
                  "/alone\":" + json_rows(alone_probabilities) + "}}\n";
        std::ofstream(out_dir / "layout.json") << layout;
        std::filesystem::remove_all(pool);
        std::cout << "wrote " << out_dir << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove_all(pool);
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
