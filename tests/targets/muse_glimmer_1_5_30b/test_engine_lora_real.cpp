// Generative LoRA on the real Muse Glimmer 1.5 30B artifact.
//
// The Program part prefills one prompt eagerly and reads the residual after the last layer at
// every position through the family observer. A zero-delta adapter reproduces the base residual
// bit for bit, and so does a base prefill after adapter prefills. A dense random adapter and a
// narrow one (four sites, stored rank 8 under a rank-16 bank, so the prefill evaluates only its
// trained sites at its own rank) move it. The predicted amount comes from an adapter whose only
// nonzero correction is layer 51's down projection: it reaches the residual through one RMSNorm,
// so doubling alpha (alpha / r is folded into B, so every B doubles exactly) must double the
// residual shift to first order. A selector that read the wrong slot, a slot staged with the
// wrong adapter, or a correction that never reached the residual breaks that prediction.
//
// The Engine part runs through the public route on CUDA Graphs whose LoRA leaves sit on the
// switched side, with plain decode and with DFlash-2 (the assistant drafts on base weights from
// the corrected target taps; verify applies each row's adapter). On each: the zero adapter
// matches base greedy output and scores, an adapter request does not leak into the next base
// request, and every lane of a mixed batch of base and three adapters (lengths chosen so rows stop
// matching lanes) matches the same request alone, since a Muse row's tokens do not depend on its
// batch. An eager Engine reproduces an adapter's graph output. On the DFlash-2 Engine, prefix
// reuse and slot restore never cross adapters, and an unknown name is a request error.
//
// Needs NINFER_MUSE_GLIMMER_WEIGHTS; NINFER_MUSE_GLIMMER_LORA_POOL, a directory holding the zero,
// strong, strong2 (dense random, rank 16) and narrow adapters; and NINFER_MUSE_GLIMMER_LORA_LINEAR,
// holding tail-a and tail-b (layer 51's down projection at alpha and 2 alpha), zero and narrow.
// All come from tools.convert.muse_glimmer_1_5_30b.make_synthetic_lora and convert_lora; skips
// otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "runtime/lora/bank.h"
#include "targets/muse_glimmer/impl/runtime/api_impl.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"
#include "targets/muse_glimmer_1_5_30b/impl/variant.h"
#include <ninfer/targets/muse_glimmer_1_5_30b/package.h>

#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace family = ninfer::targets::muse_glimmer;
using ninfer::Tensor;
using ninfer::targets::muse_glimmer_1_5_30b::Package;
using ninfer::targets::muse_glimmer_1_5_30b::detail::TextConfig;
using ninfer::targets::muse_glimmer_1_5_30b::detail::Variant;
using ninfer::targets::muse_glimmer_1_5_30b::detail::WeightsProfile;

constexpr int kSkip            = 77;
constexpr std::int32_t kD      = TextConfig::hidden;
constexpr int kLastLayer       = TextConfig::layers - 1;
constexpr const char* kTailA   = "tail-a";
constexpr const char* kTailB   = "tail-b";
constexpr const char* kStrong  = "strong";
constexpr const char* kStrong2 = "strong2";
constexpr const char* kNarrow  = "narrow";
constexpr const char* kZero    = "zero";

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

float bf16(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
    float out                = 0.0F;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

// ------------------------------------------------------------------------------ Program part

// The residual after the last layer, BF16 [hidden, T], of the one span a prefill runs.
class Capture final : public family::detail::SpanObserver {
public:
    explicit Capture(std::size_t positions) : residual(positions * static_cast<std::size_t>(kD)) {}

    void layer_output(int layer, const Tensor& x) override {
        if (layer != kLastLayer) { return; }
        if (static_cast<std::size_t>(x.numel()) != residual.size()) {
            throw std::logic_error("the prefill ran more than one span");
        }
        check(cudaDeviceSynchronize(), "residual sync");
        check(cudaMemcpy(residual.data(), x.data, residual.size() * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "residual copy");
    }

    void readout(const Tensor&) override {}

    std::vector<std::uint16_t> residual;
};

std::int32_t pool_index(const ninfer::LoraAttachment& attachment, const char* name) {
    for (std::size_t i = 0; i < attachment.adapters.size(); ++i) {
        if (attachment.adapters[i].name == name) { return static_cast<std::int32_t>(i); }
    }
    throw std::runtime_error(std::string("pool lacks adapter ") + name);
}

std::vector<std::uint16_t> prefill_residual(family::detail::ProgramImpl<Variant>& program,
                                            const std::vector<ninfer::TokenId>& ids,
                                            std::int32_t adapter) {
    if (!program.ensure_adapter_resident(adapter, [](std::uint32_t) {}, nullptr)) {
        throw std::runtime_error("adapter could not be made resident");
    }
    Capture capture(ids.size());
    program.observer              = &capture;
    family::PreparedPrompt prompt = {.token_ids = ids, .reusable = false};
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = 1;
    execution.allow_prefix_reuse      = false;
    execution.sampling.temperature    = 0.0F;
    execution.adapter                 = adapter;
    auto base                         = program.plan_request_base(prompt, execution);
    auto plan                         = program.plan_request_for_lane(0, prompt, base, {});
    auto step = program.start_prefill_lane(0, std::move(prompt), std::move(plan), {});
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    program.resolve_prefill_lane(0, true);
    program.observer = nullptr;
    return std::move(capture.residual);
}

// A fixed pseudo-text of ordinary vocabulary ids after the BOS.
std::vector<ninfer::TokenId> probe_ids(std::size_t count) {
    std::vector<ninfer::TokenId> ids(count);
    std::uint32_t state = 12345U;
    for (auto& id : ids) {
        state = state * 1664525U + 1013904223U;
        id    = static_cast<ninfer::TokenId>(1000U + (state >> 8U) % 150000U);
    }
    ids.front() = 200000;
    return ids;
}

double rms_difference(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = bf16(a[i]) - bf16(b[i]);
        sum += d * d;
    }
    return std::sqrt(sum / static_cast<double>(a.size()));
}

void program_part(const char* weights, const std::filesystem::path& pool) {
    ninfer::artifact::Reader reader{std::filesystem::path(weights)};
    ninfer::DeviceContext device(0);
    ninfer::EngineOptions options;
    options.max_context     = 1024;
    options.max_concurrency = 1;
    options.prefill_chunk   = 256;
    options.kv_cache        = ninfer::KvCacheStorage::BFloat16;
    options.vision_mode     = ninfer::VisionMode::Off;
    options.use_cuda_graph  = false;
    options.lora.directory  = pool;
    options.lora.slots      = 2;

    ninfer::artifact::Binder binder(reader);
    auto load_plan = Package::plan_load(binder, options, WeightsProfile::Int4);
    auto materialized =
        ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
    auto model     = Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
    auto discovery = Package::discover_lora(options, WeightsProfile::Int4);
    const auto slots = discovery.startup_slots();
    const ninfer::LoraAttachment attachment =
        Package::attach_lora(*model, std::move(discovery), device);
    auto planner               = family::make_sequence_planner<Variant>(device, options, slots);
    const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
    auto plan                  = std::move(planner).finalize(groups);
    family::detail::ProgramImpl<Variant> program(model->impl().data.runtime, *plan.impl_, device,
                                                 Package::model_id, Package::weights_id, {});

    const std::vector<ninfer::TokenId> ids = probe_ids(192);
    const auto base                        = prefill_residual(program, ids, -1);
    const auto zero   = prefill_residual(program, ids, pool_index(attachment, kZero));
    const auto narrow = prefill_residual(program, ids, pool_index(attachment, kNarrow));
    // Each stage evicts the least recently used slot: tail-a replaces zero, tail-b narrow.
    const auto lin_a = prefill_residual(program, ids, pool_index(attachment, kTailA));
    const auto lin_b = prefill_residual(program, ids, pool_index(attachment, kTailB));
    const auto again = prefill_residual(program, ids, -1);

    const std::size_t bytes = base.size() * sizeof(std::uint16_t);
    expect(std::memcmp(zero.data(), base.data(), bytes) == 0,
           "a zero-delta adapter changed the prefill residual");
    expect(std::memcmp(again.data(), base.data(), bytes) == 0,
           "a base prefill after adapter prefills changed its residual");

    double shift = 0.0, doubled = 0.0, remainder = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        const double reference = bf16(base[i]);
        const double d1        = bf16(lin_a[i]) - reference;
        const double d2        = bf16(lin_b[i]) - reference;
        shift += d1 * d1;
        doubled += d2 * d2;
        remainder += (d2 - 2.0 * d1) * (d2 - 2.0 * d1);
        dot += d1 * d2;
    }
    const double cells     = static_cast<double>(base.size());
    const double rms_base  = rms_difference(base, std::vector<std::uint16_t>(base.size(), 0));
    const double rms_shift = std::sqrt(shift / cells);
    const double rms_wide  = rms_difference(narrow, base);
    const double ratio     = std::sqrt(doubled / shift);
    const double relative  = std::sqrt(remainder / doubled);
    const double cosine    = dot / std::sqrt(shift * doubled);
    std::cout << "program: zero adapter bit-identical; residual rms " << rms_base
              << "; narrow adapter shift " << rms_wide << "; tail-a shift " << rms_shift
              << ", |shift(2a)|/|shift(a)| " << ratio << " (predicted 2), second-order remainder "
              << relative << ", cosine " << cosine << '\n';
    expect(rms_wide > 1e-3 * rms_base, "the narrow adapter did not move the residual");
    expect(rms_shift > 1e-3 * rms_base, "the tail adapter barely moved the residual; inert check");
    expect(std::abs(ratio - 2.0) < 0.2, "doubling alpha did not double the residual shift");
    expect(relative < 0.2, "the residual shift is not linear in alpha");
    expect(cosine > 0.98, "doubling alpha changed the direction of the residual shift");
}

// ------------------------------------------------------------------------------- Engine part

ninfer::PromptInput chat(const std::string& user, const std::string& system = {}) {
    ninfer::PromptInput input;
    if (!system.empty()) {
        input.messages.push_back(
            ninfer::ChatMessage{.role = "system", .parts = {ninfer::MessagePart{.text = system}}});
    }
    input.messages.push_back(
        ninfer::ChatMessage{.role = "user", .parts = {ninfer::MessagePart{.text = user}}});
    return input;
}

constexpr const char* kPrompt = "Write two sentences about the history of the printing press.";

ninfer::RequestOptions greedy(std::uint32_t outputs, std::optional<std::string> adapter,
                              bool reuse = false) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.adapter                 = std::move(adapter);
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.logprobs                = true;
    options.stop.include_model_defaults       = false;
    return options;
}

struct Output {
    std::vector<ninfer::TokenId> tokens;
    std::vector<float> scores;
    bool operator==(const Output&) const = default;
};

Output output_of(const ninfer::GenerationResult& result) {
    return {result.generated_token_ids, result.generated_token_logprobs};
}

Output run(ninfer::Engine& engine, std::uint32_t outputs, const std::optional<std::string>& adapter,
           const char* text = kPrompt) {
    return output_of(engine.generate(engine.prepare(chat(text)), greedy(outputs, adapter)));
}

constexpr std::uint32_t kSwitchTokens = 24;

// Returns the strong adapter's output, which an eager Engine must reproduce.
Output zero_and_switch(ninfer::Engine& engine, const std::string& label) {
    const Output base   = run(engine, kSwitchTokens, std::nullopt);
    const Output zero   = run(engine, kSwitchTokens, kZero);
    const Output strong = run(engine, kSwitchTokens, kStrong);
    const Output after  = run(engine, kSwitchTokens, std::nullopt);
    expect(base.tokens.size() == kSwitchTokens && strong.tokens.size() == kSwitchTokens,
           label + ": a greedy request did not generate the requested count");
    expect(zero == base, label + ": the zero adapter changed greedy output or scores");
    expect(strong.tokens != base.tokens, label + ": the strong adapter did not change the output");
    expect(after == base, label + ": an adapter request leaked into the following base request");
    return strong;
}

// Every lane of a batch of base and three adapters matches its request alone. The short base and
// strong2 arms retire first, so the long arms move to compact rows 0 and 1 while they hold lanes
// 1 and 3: a selector read by lane rather than row picks up the wrong adapter.
void mixed_batch(ninfer::Engine& engine, const std::string& label) {
    struct Arm {
        std::optional<std::string> adapter;
        std::uint32_t tokens;
    };

    const std::vector<Arm> arms{{std::nullopt, 6}, {kStrong, 40}, {kStrong2, 12}, {kNarrow, 40}};
    std::vector<Output> alone;
    for (const Arm& arm : arms) { alone.push_back(run(engine, arm.tokens, arm.adapter)); }
    // Neighbouring arms must differ over the steps they share, or a swapped selector would pass.
    const auto differ = [&](std::size_t a, std::size_t b) {
        const std::size_t n = std::min(alone[a].tokens.size(), alone[b].tokens.size());
        return !std::equal(alone[a].tokens.begin(), alone[a].tokens.begin() + n,
                           alone[b].tokens.begin()) ||
               !std::equal(alone[a].scores.begin(), alone[a].scores.begin() + n,
                           alone[b].scores.begin());
    };
    expect(differ(0, 1) && differ(1, 2) && differ(1, 3) && differ(2, 3),
           label + ": two mixed-batch arms agree, so routing is not observable");
    std::vector<ninfer::PreparedPrompt> prompts;
    for (std::size_t i = 0; i < arms.size(); ++i) {
        prompts.push_back(engine.prepare(chat(kPrompt)));
    }
    std::vector<ninfer::GenerationHandle> handles;
    for (std::size_t i = 0; i < arms.size(); ++i) {
        handles.push_back(
            engine.submit(std::move(prompts[i]), greedy(arms[i].tokens, arms[i].adapter),
                          std::chrono::steady_clock::now() + std::chrono::minutes(5), {}));
    }
    for (std::size_t i = 0; i < arms.size(); ++i) {
        expect(output_of(handles[i].wait()) == alone[i], label + ": mixed-batch lane " +
                                                             std::to_string(i) +
                                                             " differs from its request alone");
    }
}

constexpr const char* kNext = "Now answer again in one short sentence.";

ninfer::GenerationResult warm(ninfer::Engine& engine, const ninfer::PromptInput& input,
                              const std::optional<std::string>& adapter) {
    return engine.generate(engine.prepare(input), greedy(4, adapter, true));
}

ninfer::GenerationResult warm(ninfer::Engine& engine, const char* text, const char* system,
                              const std::optional<std::string>& adapter) {
    return warm(engine, chat(text, system), adapter);
}

// The second turn of a conversation: it reproduces the first turn's prompt end as an assistant
// opener, which is the depth a lane, a slot snapshot or an L2 image offers.
ninfer::PromptInput follow_up(const char* text, const char* system, const std::string& answer) {
    ninfer::PromptInput input = chat(text, system);
    input.messages.push_back(
        ninfer::ChatMessage{.role = "assistant", .parts = {ninfer::MessagePart{.text = answer}}});
    input.messages.push_back(
        ninfer::ChatMessage{.role = "user", .parts = {ninfer::MessagePart{.text = kNext}}});
    return input;
}

// What `adapter` reuses of a prompt it never ran under `system`: every scope publishes the shared
// system block for itself, so a consumer legitimately reuses its own copy. Two throwaway prompts
// publish and then read that depth under the consumer's scope.
std::uint32_t own_reuse(ninfer::Engine& engine, const char* system,
                        const std::optional<std::string>& adapter) {
    (void)warm(engine, "Say one word about rivers.", system, adapter);
    return warm(engine, "Say one word about mountains.", system, adapter).reused_prompt_tokens;
}

void expect_crossed(const ninfer::GenerationResult& crossed, std::uint32_t own,
                    const std::string& label) {
    expect(crossed.reused_prompt_tokens == own,
           label + ": reused " + std::to_string(crossed.reused_prompt_tokens) +
               " tokens (own scope offers " + std::to_string(own) + ") across adapters (" +
               std::string(ninfer::continuation_source_name(crossed.continuation.source)) + ")");
}

// The producer's first turn retains a lane and publishes its frontier; its own follow-up must
// continue past the shared system block, while the consumer's identical follow-up finds only its
// own scope.
void prefix_isolation(ninfer::Engine& engine, const char* system, const char* text,
                      const std::optional<std::string>& producer,
                      const std::optional<std::string>& consumer, const char* label) {
    const std::uint32_t own               = own_reuse(engine, system, consumer);
    const ninfer::GenerationResult first  = warm(engine, text, system, producer);
    const ninfer::PromptInput next        = follow_up(text, system, first.content);
    const ninfer::GenerationResult repeat = warm(engine, next, producer);
    expect(repeat.reused_prompt_tokens > own,
           std::string(label) + ": same-adapter prefix reuse never went past the system block");
    const ninfer::GenerationResult crossed = warm(engine, next, consumer);
    expect_crossed(crossed, own, label);
    std::cout << "  " << label << ": same-adapter reuse " << repeat.reused_prompt_tokens << " ("
              << ninfer::continuation_source_name(repeat.continuation.source) << "), crossed "
              << crossed.reused_prompt_tokens << " (own system block " << own << ")\n";
}

void slot_restore(ninfer::Engine& engine) {
    const char* system = "You answer arithmetic questions for slot restore checks.";
    const char* text   = "List three prime numbers larger than one hundred.";
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("ninfer_muse_lora_slot_" + std::to_string(::getpid()) + ".bin");
    const std::uint32_t own                 = own_reuse(engine, system, kStrong2);
    const ninfer::GenerationResult produced = warm(engine, text, system, kStrong);
    expect(produced.slot >= 0, "the adapter request retained no slot");
    if (produced.slot < 0) { return; }
    (void)engine.save_slot(static_cast<std::uint32_t>(produced.slot), path.string());
    (void)engine.erase_slot(static_cast<std::uint32_t>(produced.slot));
    const ninfer::GenerationResult other = warm(engine, kPrompt, "", std::nullopt);
    expect(other.slot >= 0, "the base request reported no slot");
    if (other.slot >= 0) {
        (void)engine.restore_slot(static_cast<std::uint32_t>(other.slot), path.string());
        const ninfer::PromptInput next = follow_up(text, system, produced.content);
        // The other adapter goes first, while the restored lane still holds the frontier.
        const ninfer::GenerationResult crossed = warm(engine, next, kStrong2);
        expect_crossed(crossed, own, "slot restore");
        const ninfer::GenerationResult same = warm(engine, next, kStrong);
        expect(same.reused_prompt_tokens > own,
               "a restored adapter slot did not serve its own adapter");
        std::cout << "  slot restore: same adapter reused " << same.reused_prompt_tokens << " ("
                  << ninfer::continuation_source_name(same.continuation.source)
                  << "), other adapter " << crossed.reused_prompt_tokens << " (own system block "
                  << own << ")\n";
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

void unknown_adapter(ninfer::Engine& engine) {
    try {
        (void)run(engine, 1, "not-registered");
    } catch (const ninfer::RequestError& error) {
        expect(error.kind() == ninfer::RequestErrorKind::UnknownAdapter,
               "an unknown adapter raised the wrong request error");
        return;
    }
    expect(false, "an adapter outside the pool was accepted");
}

ninfer::EngineOptions engine_options(const char* weights, const std::filesystem::path& pool,
                                     bool dflash, bool graphs) {
    ninfer::EngineOptions options;
    options.artifact_path                      = weights;
    options.max_context                        = 8192;
    options.kv_capacity                        = ninfer::KvCapacityPolicy::explicit_capacity(16384);
    options.max_concurrency                    = 4;
    options.prefill_chunk                      = 2048;
    options.vision_mode                        = ninfer::VisionMode::Off;
    options.continuation_cache.tiers           = ninfer::ContinuationCacheTiers::L1L2;
    options.continuation_cache.l2_capacity_mib = 2048;
    options.use_cuda_graph                     = graphs;
    options.lora.directory                     = pool;
    options.lora.slots                         = 3;
    if (dflash) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
        options.speculative.draft_tokens = 3;
    }
    return options;
}

void report_graphs(ninfer::Engine& engine, const std::string& label) {
    const ninfer::MemorySummary memory = engine.memory_summary();
    std::cout << label << ": CUDA Graphs observed " << (memory.cuda_graph_observed_bytes >> 20U)
              << " MiB of a " << (memory.cuda_graph_allowance_bytes >> 20U) << " MiB allowance\n";
    expect(memory.cuda_graph_observed_bytes <= memory.cuda_graph_allowance_bytes,
           label + ": the switched decode graphs outgrew their allowance");
}

void engine_part(const char* weights, const std::filesystem::path& pool) {
    Output plain_strong, dflash_strong;
    {
        ninfer::Engine engine(engine_options(weights, pool, false, true));
        const ninfer::LoadSummary& load = engine.load_summary();
        expect(load.lora_adapters.size() == 4 && load.lora_slots == 3,
               "the pool did not register four adapters over three slots");
        report_graphs(engine, "plain");
        plain_strong = zero_and_switch(engine, "plain");
        mixed_batch(engine, "plain");
    }
    {
        ninfer::Engine engine(engine_options(weights, pool, false, false));
        expect(run(engine, kSwitchTokens, kStrong) == plain_strong,
               "plain: an eager adapter request differs from its switched graph");
    }
    {
        ninfer::Engine engine(engine_options(weights, pool, true, true));
        report_graphs(engine, "DFlash-2");
        dflash_strong = zero_and_switch(engine, "DFlash-2");
        mixed_batch(engine, "DFlash-2");
        prefix_isolation(engine, "You are an astronomy tutor for case one.",
                         "Name the largest moon of Saturn and one fact about it.", kStrong,
                         std::nullopt, "adapter prefix -> base");
        prefix_isolation(engine, "You are an astronomy tutor for case two.",
                         "Name the largest moon of Jupiter and one fact about it.", std::nullopt,
                         kStrong, "base prefix -> adapter");
        prefix_isolation(engine, "You are an astronomy tutor for case three.",
                         "Name the largest moon of Neptune and one fact about it.", kStrong,
                         kStrong2, "adapter prefix -> other adapter");
        slot_restore(engine);
        unknown_adapter(engine);
        const ninfer::RuntimeStats stats = engine.runtime_stats();
        std::cout << "DFlash-2: " << stats.lora_stages << " slot stages in "
                  << stats.lora_stage_seconds << " s\n";
    }
    {
        ninfer::Engine engine(engine_options(weights, pool, true, false));
        expect(run(engine, kSwitchTokens, kStrong) == dflash_strong,
               "DFlash-2: an eager adapter request differs from its switched graph");
    }
}

} // namespace

int main() {
    const char* weights  = std::getenv("NINFER_MUSE_GLIMMER_WEIGHTS");
    const char* pool     = std::getenv("NINFER_MUSE_GLIMMER_LORA_POOL");
    const char* linear   = std::getenv("NINFER_MUSE_GLIMMER_LORA_LINEAR");
    const auto directory = [](const char* path) {
        return path != nullptr && *path != '\0' && std::filesystem::is_directory(path);
    };
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights) ||
        !directory(pool) || !directory(linear)) {
        std::cout << "SKIP: NINFER_MUSE_GLIMMER_WEIGHTS, NINFER_MUSE_GLIMMER_LORA_POOL and "
                     "NINFER_MUSE_GLIMMER_LORA_LINEAR are required\n";
        return kSkip;
    }
    try {
        program_part(weights, linear);
        engine_part(weights, pool);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
