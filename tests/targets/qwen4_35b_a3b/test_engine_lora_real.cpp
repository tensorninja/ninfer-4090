// Generative LoRA on the real Qwen4-35B-A3B artifact.
//
// The Program part reads every-position prefill logits through the family observer. A zero-delta
// adapter must reproduce the base logits bit for bit, and a dense random adapter must move them.
// The predicted amount comes from an adapter whose only nonzero correction is layer 39's
// shared-expert down projection: no router reads anything after it, so the logits are a smooth
// function of that correction, and doubling alpha (alpha / r is folded into B, so every B doubles
// exactly) must double the logit shift to first order. A selector that read the wrong slot, a
// slot staged with the wrong adapter, or a correction that never reached the residual breaks
// that prediction. A dense adapter cannot carry it: any correction above BF16 noise flips some
// top-8 expert choices upstream, which is not linear in alpha.
//
// The Engine part runs MTP with two draft tokens through the public route: the zero adapter
// matches base greedy output, each lane of a mixed batch of base and two adapters matches the same
// batch with its adapter on every lane (lengths chosen so rows and lanes diverge), prefix reuse and
// slot restore never cross adapters, and an unknown name is a request error. Each isolation case
// has its own system prompt, so the only state it could reuse is what that case produced: every
// Qwen4 prompt otherwise shares a reusable opener that each adapter publishes on its own.
//
// Needs NINFER_QWEN4_35B_A3B_WEIGHTS; NINFER_QWEN4_35B_A3B_LORA_POOL, a directory holding the
// strong, strong2 (dense random) and zero adapters; and NINFER_QWEN4_35B_A3B_LORA_LINEAR, holding
// tail-a and tail-b (the layer-39 shared_down adapter at alpha and 2 alpha), zero and strong. All
// come from tools.convert.qwen4_35b_a3b.make_synthetic_lora and convert_lora; skips otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "runtime/lora/bank.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "targets/qwen4/impl/runtime/api_impl.h"
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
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

using ninfer::Tensor;
using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;
namespace family = ninfer::targets::qwen4;

constexpr int kSkip   = 77;
constexpr int kDomain = TextConfig::token_domain;
constexpr int kRows   = TextConfig::vocab_rows;

constexpr const char* kTailA   = "tail-a";
constexpr const char* kTailB   = "tail-b";
constexpr const char* kStrong  = "strong";
constexpr const char* kStrong2 = "strong2";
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

std::int32_t pool_index(const ninfer::LoraAttachment& attachment, const char* name) {
    for (std::size_t i = 0; i < attachment.adapters.size(); ++i) {
        if (attachment.adapters[i].name == name) { return static_cast<std::int32_t>(i); }
    }
    throw std::runtime_error(std::string("pool lacks adapter ") + name);
}

std::vector<std::uint16_t> prefill_logits(family::detail::ProgramImpl<Variant>& program,
                                          const std::vector<ninfer::TokenId>& ids,
                                          std::int32_t adapter) {
    if (!program.ensure_adapter_resident(adapter, [](std::uint32_t) {})) {
        throw std::runtime_error("adapter could not be made resident");
    }
    Capture capture(ids.size());
    program.observer              = &capture;
    family::PreparedPrompt prompt = family::text_prompt(ids, false);
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = 1;
    execution.allow_prefix_reuse      = false;
    execution.sampling.temperature    = 0.0F;
    execution.adapter                 = adapter;
    auto base                         = program.plan_request_base(prompt, execution);
    auto plan                         = program.plan_request_for_lane(0, prompt, base, {});
    auto step = program.start_prefill_lane(0, std::move(prompt), std::move(plan));
    while (!step.complete) { step = program.advance_prefill_lane(0); }
    program.resolve_prefill_lane(0, true);
    program.observer = nullptr;
    return std::move(capture.logits);
}

// A fixed pseudo-text of ordinary vocabulary ids.
std::vector<ninfer::TokenId> probe_ids(std::size_t count) {
    std::vector<ninfer::TokenId> ids(count);
    std::uint32_t state = 12345U;
    for (auto& id : ids) {
        state = state * 1664525U + 1013904223U;
        id    = static_cast<ninfer::TokenId>(1000U + (state >> 8U) % 60000U);
    }
    return ids;
}

int program_part(const char* weights, const std::filesystem::path& pool) {
    // `pool` is the linearity pool (tail-a, tail-b, zero, strong).
    ninfer::artifact::Reader reader{std::filesystem::path(weights)};
    ninfer::DeviceContext device(0);
    ninfer::EngineOptions options;
    options.max_context     = 1024;
    options.max_concurrency = 1;
    options.prefill_chunk   = 256;
    options.kv_cache        = ninfer::KvCacheStorage::BFloat16;
    options.vision_mode     = ninfer::VisionMode::Off;
    options.lora.directory  = pool;
    options.lora.slots      = 2;

    ninfer::artifact::Binder binder(reader);
    auto load_plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
    auto materialized =
        ninfer::artifact::materialize(reader, load_plan.materialization(), device, nullptr);
    auto model     = Package::construct_loaded_model(std::move(load_plan), std::move(materialized));
    auto discovery = Package::discover_lora(options, WeightsProfile::GroupwiseInt);
    const auto slots = discovery.startup_slots();
    const ninfer::LoraAttachment attachment =
        Package::attach_lora(*model, std::move(discovery), device);
    auto planner               = family::make_sequence_planner<Variant>(device, options, slots);
    const std::uint32_t groups = planner.capacity_curve().minimum_main_page_groups;
    auto plan                  = std::move(planner).finalize(groups);
    family::detail::ProgramImpl<Variant> program(model->impl().data.runtime, *plan.impl_, device,
                                                 Package::model_id, "groupwise-int", {});

    const std::vector<ninfer::TokenId> ids = probe_ids(192);
    const auto base                        = prefill_logits(program, ids, -1);
    const auto zero   = prefill_logits(program, ids, pool_index(attachment, kZero));
    const auto strong = prefill_logits(program, ids, pool_index(attachment, kStrong));
    // Each stage evicts the least recently used slot: tail-a replaces zero, tail-b strong.
    const auto lin_a = prefill_logits(program, ids, pool_index(attachment, kTailA));
    const auto lin_b = prefill_logits(program, ids, pool_index(attachment, kTailB));
    const auto again = prefill_logits(program, ids, -1);

    expect(std::memcmp(zero.data(), base.data(), base.size() * sizeof(std::uint16_t)) == 0,
           "a zero-delta adapter changed the prefill logits");
    expect(std::memcmp(again.data(), base.data(), base.size() * sizeof(std::uint16_t)) == 0,
           "a base prefill after adapter prefills changed its logits");

    double shift = 0.0, doubled = 0.0, remainder = 0.0, dot = 0.0, dense = 0.0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        const double reference = bf16(base[i]);
        dense += (bf16(strong[i]) - reference) * (bf16(strong[i]) - reference);
        const double d1 = bf16(lin_a[i]) - reference;
        const double d2 = bf16(lin_b[i]) - reference;
        shift += d1 * d1;
        doubled += d2 * d2;
        remainder += (d2 - 2.0 * d1) * (d2 - 2.0 * d1);
        dot += d1 * d2;
    }
    const double positions = static_cast<double>(ids.size());
    const double rms_shift = std::sqrt(shift / (positions * kDomain));
    const double rms_dense = std::sqrt(dense / (positions * kDomain));
    const double ratio     = std::sqrt(doubled / shift);
    const double relative  = std::sqrt(remainder / doubled);
    const double cosine    = dot / std::sqrt(shift * doubled);
    std::cout << "program: zero adapter bit-identical; dense adapter rms logit shift " << rms_dense
              << "; tail-a rms logit shift " << rms_shift << ", |shift(2a)|/|shift(a)| " << ratio
              << " (predicted 2), second-order remainder " << relative << ", cosine " << cosine
              << '\n';
    expect(rms_dense > 0.1, "the dense adapter did not move the prefill logits");
    expect(rms_shift > 0.05, "the tail adapter barely moved the logits; the check is inert");
    expect(std::abs(ratio - 2.0) < 0.2, "doubling alpha did not double the logit shift");
    expect(relative < 0.2, "the logit shift is not linear in alpha");
    expect(cosine > 0.98, "doubling alpha changed the direction of the logit shift");
    return 0;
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
    input.options.enable_thinking = false;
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
    options.stop.include_model_defaults       = false;
    return options;
}

std::vector<ninfer::TokenId> run(ninfer::Engine& engine, std::uint32_t outputs,
                                 const std::optional<std::string>& adapter,
                                 const char* text = kPrompt) {
    return engine.generate(engine.prepare(chat(text)), greedy(outputs, adapter))
        .generated_token_ids;
}

void zero_and_switch(ninfer::Engine& engine) {
    constexpr std::uint32_t kTokens = 24;
    const auto base                 = run(engine, kTokens, std::nullopt);
    const auto zero                 = run(engine, kTokens, kZero);
    const auto strong               = run(engine, kTokens, kStrong);
    const auto after                = run(engine, kTokens, std::nullopt);
    expect(base.size() == kTokens && zero.size() == kTokens && strong.size() == kTokens,
           "a greedy request did not generate the requested count");
    expect(zero == base, "the zero adapter changed greedy MTP output");
    expect(strong != base, "the strong adapter did not change greedy MTP output");
    expect(after == base, "an adapter request leaked into the following base request");
}

// Each lane of a mixed batch must match the same batch run with that lane's adapter on every lane.
// A solo run is not the reference: decode is bitwise reproducible only per call width, and a
// near-tied MoE routing margin can flip with it. The uniform batch reproduces the widths only while
// the lane set is fixed, and under MTP a lane's retirement round depends on its acceptance and
// so on its adapter. The lengths make the lane set acceptance-independent. A 2-token lane always
// retires after decode round 1: prefill gives its first token and every round at least one more.
// A 48-token lane cannot retire before round 16 at 3 tokens per round. Rounds 2..15 therefore run
// only the two long lanes, which take lanes 1 and 3 when the arms take lanes in submission order,
// so rows 0 and 1 are not their lanes and a selector read by row picks up the wrong adapter. Each
// long lane's first 16 tokens, all out by round 15, are compared. Two
// adapters over two slots keep slot staging out of admission.
void mixed_batch(ninfer::Engine& engine) {
    struct Arm {
        std::optional<std::string> adapter;
        std::uint32_t tokens;
    };

    constexpr std::uint32_t kShort  = 2;
    constexpr std::uint32_t kLong   = 48;
    constexpr std::size_t kCompared = 16;
    const std::vector<Arm> arms{
        {std::nullopt, kShort}, {kStrong, kLong}, {kStrong2, kShort}, {kStrong2, kLong}};
    const auto compared = [&](const std::vector<ninfer::TokenId>& ids) {
        return std::vector<ninfer::TokenId>(
            ids.begin(), ids.begin() + static_cast<long>(std::min(ids.size(), kCompared)));
    };
    // Prompts are prepared first so the four submissions land together.
    const auto run_batch = [&](const auto& adapter_of) {
        std::vector<ninfer::PreparedPrompt> prompts;
        for (std::size_t i = 0; i < arms.size(); ++i) {
            prompts.push_back(engine.prepare(chat(kPrompt)));
        }
        std::vector<ninfer::GenerationHandle> handles;
        for (std::size_t i = 0; i < arms.size(); ++i) {
            handles.push_back(
                engine.submit(std::move(prompts[i]), greedy(arms[i].tokens, adapter_of(i))));
        }
        std::vector<std::vector<ninfer::TokenId>> outputs;
        for (ninfer::GenerationHandle& handle : handles) {
            outputs.push_back(compared(handle.wait().generated_token_ids));
        }
        return outputs;
    };
    const auto uniform = [&](const std::optional<std::string>& adapter) {
        return run_batch([&](std::size_t) { return adapter; });
    };
    const auto base    = uniform(std::nullopt);
    const auto strong  = uniform(kStrong);
    const auto strong2 = uniform(kStrong2);
    expect(strong[1] != base[1] && strong2[3] != base[3] && strong[3] != strong2[3],
           "the mixed-batch arms agree, so routing is not observable");
    const std::vector<std::vector<ninfer::TokenId>> reference{base[0], strong[1], strong2[2],
                                                              strong2[3]};
    const auto mixed = run_batch([&](std::size_t i) { return arms[i].adapter; });
    for (std::size_t i = 0; i < arms.size(); ++i) {
        expect(mixed[i] == reference[i],
               "mixed-batch lane " + std::to_string(i) +
                   " differs from the batch with its adapter on every lane");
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
// opener, which is the depth a lane, a slot snapshot or an L2 frontier image offers.
ninfer::PromptInput follow_up(const char* text, const char* system, const std::string& answer) {
    ninfer::PromptInput input = chat(text, system);
    input.messages.push_back(
        ninfer::ChatMessage{.role = "assistant", .parts = {ninfer::MessagePart{.text = answer}}});
    input.messages.push_back(
        ninfer::ChatMessage{.role = "user", .parts = {ninfer::MessagePart{.text = kNext}}});
    return input;
}

// What `adapter` reuses of a prompt it never ran under `system`: the Qwen4 system block is the
// fixed effort preamble every scope publishes for itself, so a consumer legitimately reuses its
// own copy. Two throwaway prompts publish and then read that depth under the consumer's scope.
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
// continue past the preamble, while the consumer's identical follow-up finds only its own scope.
void prefix_isolation(ninfer::Engine& engine, const char* system, const char* text,
                      const std::optional<std::string>& producer,
                      const std::optional<std::string>& consumer, const char* label) {
    const std::uint32_t own               = own_reuse(engine, system, consumer);
    const ninfer::GenerationResult first  = warm(engine, text, system, producer);
    const ninfer::PromptInput next        = follow_up(text, system, first.content);
    const ninfer::GenerationResult repeat = warm(engine, next, producer);
    expect(repeat.reused_prompt_tokens > own,
           std::string(label) + ": same-adapter prefix reuse never went past the shared preamble");
    const ninfer::GenerationResult crossed = warm(engine, next, consumer);
    expect_crossed(crossed, own, label);
    std::cout << "  " << label << ": same-adapter reuse " << repeat.reused_prompt_tokens << " ("
              << ninfer::continuation_source_name(repeat.continuation.source) << "), crossed "
              << crossed.reused_prompt_tokens << " (own preamble " << own << ")\n";
}

void slot_restore(ninfer::Engine& engine) {
    const char* system = "You answer arithmetic questions for slot restore checks.";
    const char* text   = "List three prime numbers larger than one hundred.";
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("ninfer_qwen4_lora_slot_" + std::to_string(::getpid()) + ".bin");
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
                  << "), other adapter " << crossed.reused_prompt_tokens << " (own preamble " << own
                  << ")\n";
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

int engine_part(const char* weights, const std::filesystem::path& pool) {
    ninfer::EngineOptions options;
    options.artifact_path            = weights;
    options.max_context              = 4096;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(4 * 4096);
    options.max_concurrency          = 4;
    options.prefill_chunk            = 1024;
    options.kv_cache                 = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.vision_mode              = ninfer::VisionMode::Off;
    options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 2;
    options.lora.directory           = pool;
    options.lora.slots               = 2;
    ninfer::Engine engine(options);
    const ninfer::LoadSummary& load = engine.load_summary();
    expect(load.lora_adapters.size() == 3 && load.lora_slots == 2,
           "the pool did not register three adapters over two slots");

    zero_and_switch(engine);
    mixed_batch(engine);
    prefix_isolation(engine, "You are an astronomy tutor for case one.",
                     "Name the largest moon of Saturn and one fact about it.", kStrong,
                     std::nullopt, "adapter prefix -> base");
    prefix_isolation(engine, "You are an astronomy tutor for case two.",
                     "Name the largest moon of Jupiter and one fact about it.", std::nullopt,
                     kStrong, "base prefix -> adapter");
    prefix_isolation(engine, "You are an astronomy tutor for case three.",
                     "Name the largest moon of Neptune and one fact about it.", kStrong, kStrong2,
                     "adapter prefix -> other adapter");
    slot_restore(engine);
    unknown_adapter(engine);
    const ninfer::RuntimeStats stats = engine.runtime_stats();
    std::cout << "engine: " << stats.lora_stages << " slot stages in " << stats.lora_stage_seconds
              << " s\n";
    return 0;
}

} // namespace

int main() {
    const char* weights  = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    const char* pool     = std::getenv("NINFER_QWEN4_35B_A3B_LORA_POOL");
    const char* linear   = std::getenv("NINFER_QWEN4_35B_A3B_LORA_LINEAR");
    const auto directory = [](const char* path) {
        return path != nullptr && *path != '\0' && std::filesystem::is_directory(path);
    };
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights) ||
        !directory(pool) || !directory(linear)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS, NINFER_QWEN4_35B_A3B_LORA_POOL and "
                     "NINFER_QWEN4_35B_A3B_LORA_LINEAR are required\n";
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
