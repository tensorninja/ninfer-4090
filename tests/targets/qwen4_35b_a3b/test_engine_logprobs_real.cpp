#include "ninfer/engine.h"
#include "targets/token_trace_checks.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Token log probabilities through the public Engine on Qwen4-35B-A3B: scoring a token never
// changes the tokens a lane generates, in ordinary and MTP (K = 2) decode, at one and eight lanes,
// with lanes that do and do not ask for scores side by side, and with base and adapter lanes in
// one batch. Entries tile the published reasoning and content, and a native tool call's tokens
// are never published as entries. The token trace carries the prompt ids and one score for every
// committed token, call markers and stop tokens included, in model and sampler mode; a sampler
// score at temperature 1 without filters is the model score renormalized over the 20 candidates,
// and sampler mode refuses penalties. The scores themselves are checked for internal consistency;
// their numerics against an FP64 oracle belong to the token_logprobs Op test.
//
// Reads NINFER_QWEN4_35B_A3B_WEIGHTS (skips without it) and, for the adapter lanes,
// NINFER_QWEN4_35B_A3B_LORA_TRAINED: a generative adapter such as caveman-1.lora.ninfer.

namespace {

constexpr int kSkip                   = 77;
constexpr std::uint32_t kLanes        = 8;
constexpr std::uint32_t kOutputTokens = 48;
constexpr const char* kAdapterName    = "trained";
constexpr ninfer::TokenId kOpenCall   = 248058;
constexpr ninfer::TokenId kCloseCall  = 248059;

struct Mode {
    const char* name;
    ninfer::SpeculativeBackend backend;
    std::uint32_t draft_tokens;
};

ninfer::EngineOptions engine_options(const char* artifact, const Mode& mode,
                                     const std::filesystem::path& lora_directory) {
    ninfer::EngineOptions options;
    options.artifact_path            = artifact;
    options.max_context              = 2048;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(kLanes * 2048);
    options.prefill_chunk            = 512;
    options.max_concurrency          = kLanes;
    options.use_cuda_graph           = true;
    options.vision_mode              = ninfer::VisionMode::Off;
    options.kv_cache                 = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.repetition_guard.enabled = false;
    options.continuation_cache.tiers = ninfer::ContinuationCacheTiers::Off;
    options.speculative.backend      = mode.backend;
    options.speculative.draft_tokens = mode.draft_tokens;
    if (!lora_directory.empty()) {
        options.lora.directory = lora_directory;
        options.lora.slots     = 1;
    }
    return options;
}

const std::vector<std::string>& questions() {
    static const std::vector<std::string> value{
        "Write a short poem about the sea.",
        "Explain what a hash table is.",
        "List three prime numbers and why they are prime.",
        "Describe the water cycle in two sentences.",
        "Translate 'good morning' into French and German.",
        "What is the derivative of x^3?",
        "Give a recipe for pancakes.",
        "Why is the sky blue?",
    };
    return value;
}

ninfer::PromptInput question(std::uint32_t prompt, bool thinking) {
    ninfer::PromptInput input;
    input.options.enable_thinking = thinking;
    input.messages.push_back(ninfer::ChatMessage{
        .role = "user", .parts = {ninfer::MessagePart{.text = questions()[prompt % questions().size()]}}});
    return input;
}

// A turn the model answers with a native tool call.
ninfer::PromptInput tool_question() {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})");
    input.messages.push_back(ninfer::ChatMessage{
        .role  = "user",
        .parts = {ninfer::MessagePart{.text = "What is the weather in Paris right now?"}}});
    return input;
}

// One lane of a run. Raw output with no stop tokens publishes every generated token, so a scored
// raw lane has exactly one entry per token.
struct Lane {
    std::uint32_t prompt = 0;
    bool greedy          = true;
    std::uint64_t seed   = 0;
    bool logprobs        = false;
    std::uint32_t top    = 0;
    bool raw             = true;
    bool adapter         = false;
    bool tool            = false;
    bool sampler         = false; // sampler-mode scores
    bool unpenalized     = false; // no presence or frequency penalty, as sampler mode needs
    bool untruncated     = false; // temperature 1 with no top-k, top-p or min-p
    bool token_ids       = false;
};

ninfer::RequestOptions request_options(const Lane& lane) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = kOutputTokens;
    options.execution.allow_prefix_reuse      = false;
    options.execution.logprobs                = lane.logprobs;
    options.execution.top_logprobs            = lane.top;
    options.execution.return_token_ids        = lane.token_ids;
    if (lane.sampler) { options.execution.logprob_mode = ninfer::LogprobMode::Sampler; }
    if (lane.unpenalized) {
        options.execution.sampling.presence_penalty  = 0.0F;
        options.execution.sampling.frequency_penalty = 0.0F;
    }
    if (lane.greedy) {
        options.execution.sampling.temperature = 0.0F;
    } else if (lane.untruncated) {
        options.execution.sampling.temperature = 1.0F;
        options.execution.sampling.top_k       = 0;
        options.execution.sampling.top_p       = 1.0F;
        options.execution.sampling.min_p       = 0.0F;
        options.execution.sampling.seed        = lane.seed;
    } else {
        options.execution.sampling.temperature = 0.8F;
        options.execution.sampling.top_p       = 0.95F;
        options.execution.sampling.seed        = lane.seed;
    }
    if (lane.adapter) { options.execution.adapter = kAdapterName; }
    options.output.raw = lane.raw;
    if (lane.raw) { options.stop.include_model_defaults = false; }
    return options;
}

struct Collector final : ninfer::OutputSink {
    std::vector<ninfer::TokenLogprob> entries;
    std::string content;
    std::string reasoning;

    void publish(ninfer::OutputDelta delta) override {
        for (const ninfer::TokenLogprob& entry : delta.logprobs) {
            if (entry.channel != delta.channel) {
                throw std::runtime_error("a delta carried an entry of another channel");
            }
            entries.push_back(entry);
        }
        if (delta.channel == ninfer::OutputChannel::Content) { content += delta.text; }
        if (delta.channel == ninfer::OutputChannel::Reasoning) { reasoning += delta.text; }
    }
};

struct Outcome {
    ninfer::GenerationResult result;
    Collector stream;
};

std::vector<Outcome> run(ninfer::Engine& engine, const std::vector<Lane>& lanes, bool thinking) {
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(lanes.size());
    for (const Lane& lane : lanes) {
        handles.push_back(engine.submit(
            engine.prepare(lane.tool ? tool_question() : question(lane.prompt, thinking)),
            request_options(lane)));
    }
    std::vector<Outcome> outcomes(lanes.size());
    for (std::size_t index = 0; index < lanes.size(); ++index) {
        outcomes[index].result = handles[index].wait(&outcomes[index].stream);
    }
    return outcomes;
}

int fail(const std::string& label, const std::string& message) {
    std::cerr << "FAIL: " << label << ": " << message << '\n';
    return 1;
}

bool same_entry(const ninfer::TokenLogprob& left, const ninfer::TokenLogprob& right) {
    return left.id == right.id && left.channel == right.channel && left.logprob == right.logprob &&
           left.text_begin == right.text_begin && left.text_end == right.text_end &&
           left.top.size() == right.top.size();
}

// A native tool call: its tokens, from <tool_call> through </tool_call>, have no entries. Entries
// follow token order, so mapping each to the next generated token with its id places every one
// before the first call (output after a call is not published).
int validate_tool_call(const std::string& label, const Outcome& outcome) {
    const ninfer::GenerationResult& result = outcome.result;
    const auto& ids                        = result.generated_token_ids;
    const auto open = std::find(ids.begin(), ids.end(), kOpenCall);
    if (result.tool_calls.empty() || open == ids.end() ||
        std::find(open, ids.end(), kCloseCall) == ids.end()) {
        return fail(label, "the tool request produced no native call");
    }
    if (result.generated_token_logprobs.size() != ids.size()) {
        return fail(label, "the call's tokens are missing from the token scores");
    }
    std::size_t position = 0;
    for (const ninfer::TokenLogprob& entry : result.logprobs) {
        if (entry.id == kOpenCall || entry.id == kCloseCall) {
            return fail(label, "a call marker has an entry");
        }
        while (position < ids.size() && ids[position] != entry.id) { ++position; }
        if (position >= static_cast<std::size_t>(open - ids.begin())) {
            return fail(label, "an entry scores a token of the call");
        }
        ++position;
    }
    return 0;
}

// Checks one scored lane: score bounds, ranked alternatives, the chosen token's agreement with
// them, byte ranges that tile each published channel, and the streamed entries.
int validate(const std::string& label, const Lane& lane, const Outcome& outcome) {
    const ninfer::GenerationResult& result = outcome.result;
    const auto& entries                    = result.logprobs;
    if (const std::string trace =
            ninfer::test::check_token_trace(result, {.token_ids = lane.token_ids,
                                                     .scored    = lane.logprobs,
                                                     .sampler   = lane.sampler,
                                                     .greedy    = lane.greedy});
        !trace.empty()) {
        return fail(label, trace);
    }
    if (!lane.logprobs) {
        if (!entries.empty() || !outcome.stream.entries.empty()) {
            return fail(label, "a lane without logprobs published entries");
        }
        return 0;
    }
    if (entries.empty() && (!result.content.empty() || !result.reasoning.empty())) {
        return fail(label, "a scored lane published text and no entries");
    }
    if (lane.raw) {
        if (entries.size() != result.generated_token_ids.size()) {
            return fail(label, "raw lane has " + std::to_string(entries.size()) + " entries for " +
                                   std::to_string(result.generated_token_ids.size()) + " tokens");
        }
        for (std::size_t index = 0; index < entries.size(); ++index) {
            if (entries[index].id != result.generated_token_ids[index]) {
                return fail(label, "entry " + std::to_string(index) + " scores another token");
            }
        }
    }
    if (outcome.stream.entries.size() != entries.size() ||
        !std::equal(entries.begin(), entries.end(), outcome.stream.entries.begin(), same_entry)) {
        return fail(label, "streamed entries differ from the result's");
    }
    if (outcome.stream.content != result.content ||
        outcome.stream.reasoning != result.reasoning) {
        return fail(label, "streamed text differs from the result's");
    }

    std::array<std::uint64_t, 2> reach{};
    std::array<bool, 2> seen{};
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const ninfer::TokenLogprob& entry = entries[index];
        const std::string where           = "entry " + std::to_string(index);
        if (!std::isfinite(entry.logprob) || entry.logprob > 1.0e-6F) {
            return fail(label, where + " has log probability " + std::to_string(entry.logprob));
        }
        // A sampler-mode entry lists only the kept candidates, at least the drawn one.
        if (lane.sampler ? entry.top.size() > lane.top || (lane.top != 0 && entry.top.empty())
                         : entry.top.size() != lane.top) {
            return fail(label, where + " has " + std::to_string(entry.top.size()) +
                                   " alternatives, asked " + std::to_string(lane.top));
        }
        double mass = 0.0;
        for (std::size_t rank = 0; rank < entry.top.size(); ++rank) {
            const float value = entry.top[rank].logprob;
            if (!std::isfinite(value) || value > 1.0e-6F ||
                (rank > 0 && value > entry.top[rank - 1].logprob)) {
                return fail(label, where + " alternatives are not ranked log probabilities");
            }
            if (entry.top[rank].bytes.empty()) {
                return fail(label, where + " alternative has no bytes");
            }
            mass += std::exp(static_cast<double>(value));
        }
        if (mass > 1.0 + 1.0e-3) {
            return fail(label, where + " alternatives hold probability " + std::to_string(mass));
        }
        if (!entry.top.empty()) {
            const auto ranked =
                std::find_if(entry.top.begin(), entry.top.end(),
                             [&](const ninfer::TopLogprob& top) { return top.id == entry.id; });
            if (ranked != entry.top.end()) {
                if (std::abs(ranked->logprob - entry.logprob) > 1.0e-4F) {
                    return fail(label, where + " disagrees with its own ranked score");
                }
            } else if (entry.logprob > entry.top.back().logprob + 1.0e-4F) {
                return fail(label, where + " outranks alternatives that omit it");
            }
            if (lane.greedy && entry.top.front().id != entry.id) {
                return fail(label, where + " greedy token is not the top alternative");
            }
        }
        const bool reasoning = entry.channel == ninfer::OutputChannel::Reasoning;
        if (!reasoning && entry.channel != ninfer::OutputChannel::Content) {
            return fail(label, where + " is on the tool-call channel");
        }
        const std::size_t slot         = reasoning ? 0 : 1;
        const std::uint64_t text_bytes = reasoning ? result.reasoning.size() : result.content.size();
        if (entry.text_begin >= entry.text_end || entry.text_end > text_bytes ||
            entry.text_begin > reach[slot] || (!seen[slot] && entry.text_begin != 0)) {
            return fail(label, where + " has an invalid text range");
        }
        seen[slot]  = true;
        reach[slot] = std::max(reach[slot], entry.text_end);
    }
    if (reach[0] != result.reasoning.size() || reach[1] != result.content.size()) {
        return fail(label, "entries do not cover the published text");
    }
    return lane.tool ? validate_tool_call(label, outcome) : 0;
}

// Runs the same lanes with every lane unscored and again as `scored` asks, and requires each lane
// to generate the same tokens both times.
int compare(ninfer::Engine& engine, const std::string& label, const std::vector<Lane>& scored,
            ninfer::SpeculativeBackend backend, bool thinking = false) {
    std::vector<Lane> plain = scored;
    for (Lane& lane : plain) {
        lane.logprobs = false;
        lane.top      = 0;
        lane.sampler  = false;
    }
    const std::vector<Outcome> reference = run(engine, plain, thinking);
    const std::vector<Outcome> outcome   = run(engine, scored, thinking);
    for (std::size_t index = 0; index < scored.size(); ++index) {
        const std::string lane_label = label + " lane " + std::to_string(index);
        const auto& expected         = reference[index].result;
        const auto& actual           = outcome[index].result;
        if (expected.generated_token_ids.empty() ||
            actual.generated_token_ids != expected.generated_token_ids ||
            actual.content != expected.content || actual.reasoning != expected.reasoning ||
            actual.tool_calls.size() != expected.tool_calls.size()) {
            return fail(lane_label, "scoring changed the generated tokens");
        }
        if (actual.speculative.backend != backend ||
            (backend != ninfer::SpeculativeBackend::None && actual.speculative.rounds == 0)) {
            return fail(lane_label, "the lane did not run the engine's decode mode");
        }
        if (const int result = validate(lane_label, scored[index], outcome[index]); result != 0) {
            return result;
        }
    }
    return 0;
}

std::vector<Lane> lanes(std::uint32_t count, bool greedy, std::uint32_t top,
                        bool alternate_scoring) {
    std::vector<Lane> result(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        result[index].prompt   = index;
        result[index].greedy   = greedy;
        result[index].seed     = 1000 + index;
        result[index].logprobs = !alternate_scoring || index % 2 == 0;
        result[index].top      = result[index].logprobs ? top : 0;
        result[index].token_ids = index % 3 != 2;
    }
    return result;
}

std::vector<Lane> sampler_lanes(std::vector<Lane> lanes) {
    for (Lane& lane : lanes) {
        lane.sampler     = lane.logprobs;
        lane.unpenalized = true;
    }
    return lanes;
}

// Each lane twice at temperature 1 without filters, scored in model mode with 20 alternatives and
// in sampler mode: the same tokens, and sampler scores that renormalize the model's 20 best.
int compare_untruncated(ninfer::Engine& engine, const std::string& label, std::uint32_t count) {
    std::vector<Lane> model = lanes(count, false, ninfer::kMaxTopLogprobs, false);
    for (Lane& lane : model) {
        lane.untruncated = true;
        lane.unpenalized = true;
    }
    std::vector<Lane> sampler = model;
    for (Lane& lane : sampler) {
        lane.sampler = true;
        lane.top     = 0;
    }
    const std::vector<Outcome> by_model   = run(engine, model, false);
    const std::vector<Outcome> by_sampler = run(engine, sampler, false);
    for (std::size_t index = 0; index < model.size(); ++index) {
        const std::string lane_label = label + " untruncated lane " + std::to_string(index);
        if (const int result = validate(lane_label, sampler[index], by_sampler[index]);
            result != 0) {
            return result;
        }
        if (const std::string error = ninfer::test::check_untruncated_sampler(
                by_model[index].result, by_sampler[index].result);
            !error.empty()) {
            return fail(lane_label, error);
        }
    }
    return 0;
}

// Sampler mode reproduces only an unpenalized draw: a sampled request with a penalty is refused.
int check_penalty_refusal(ninfer::Engine& engine, const std::string& label) {
    Lane lane;
    lane.greedy                                 = false;
    lane.logprobs                               = true;
    lane.sampler                                = true;
    ninfer::RequestOptions options              = request_options(lane);
    options.execution.sampling.presence_penalty = 1.5F;
    try {
        (void)engine.submit(engine.prepare(question(0, false)), std::move(options));
    } catch (const ninfer::RequestError& error) {
        if (error.kind() == ninfer::RequestErrorKind::IncompatibleOptions) { return 0; }
        return fail(label, std::string("penalized sampler mode failed as ") + error.what());
    }
    return fail(label, "penalized sampler mode was accepted");
}

int exercise(ninfer::Engine& engine, const Mode& mode, bool adapter) {
    const std::string label = mode.name;
    if (!engine.load_summary().logprobs_supported) {
        return fail(label, "the Qwen4 target does not report logprob support");
    }
    // One lane greedy with alternatives, sampled without, and sampled with the maximum count; then
    // eight lanes all scored, and every other lane scored.
    std::vector<std::pair<std::string, std::vector<Lane>>> cases{
        {" w1 greedy", lanes(1, true, 5, false)},
        {" w1 sampled", lanes(1, false, 0, false)},
        {" w1 top20", lanes(1, false, ninfer::kMaxTopLogprobs, false)},
        {" w8 sampled", lanes(kLanes, false, 3, false)},
        {" w8 mixed", lanes(kLanes, true, 2, true)},
        {" w1 greedy sampler", sampler_lanes(lanes(1, true, 5, false))},
        {" w8 sampled sampler", sampler_lanes(lanes(kLanes, false, 3, false))},
        {" w8 mixed sampler", sampler_lanes(lanes(kLanes, false, 20, true))},
    };
    if (adapter) {
        // Base and adapter lanes share a batch, every other lane scored.
        std::vector<Lane> mixed = lanes(kLanes, true, 2, true);
        for (std::uint32_t index = 0; index < kLanes; ++index) {
            mixed[index].adapter = (index / 2) % 2 == 0;
        }
        cases.emplace_back(" w8 adapters", std::move(mixed));
    }
    for (const auto& [name, scored] : cases) {
        if (const int result = compare(engine, label + name, scored, mode.backend); result != 0) {
            return result;
        }
    }
    if (const int result = compare_untruncated(engine, label, kLanes); result != 0) {
        return result;
    }
    if (const int result = check_penalty_refusal(engine, label); result != 0) { return result; }
    // Chat output with reasoning and model stops: entries follow the reasoning/content split.
    std::vector<Lane> chat = lanes(2, true, 1, false);
    for (Lane& lane : chat) { lane.raw = false; }
    if (const int result = compare(engine, label + " w2 thinking", chat, mode.backend, true);
        result != 0) {
        return result;
    }
    // A native tool call beside an ordinary chat lane.
    std::vector<Lane> tool = lanes(2, true, 1, false);
    for (Lane& lane : tool) { lane.raw = false; }
    tool[0].tool = true;
    for (Lane& lane : tool) { lane.token_ids = true; }
    if (const int result = compare(engine, label + " w2 tool call", tool, mode.backend);
        result != 0) {
        return result;
    }
    // The same in sampler mode: the call markers keep their trace scores.
    return compare(engine, label + " w2 tool call sampler", sampler_lanes(tool), mode.backend);
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

} // namespace

int main() {
    const char* artifact = env_or_null("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (artifact == nullptr || !std::filesystem::exists(artifact)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    const char* adapter = env_or_null("NINFER_QWEN4_35B_A3B_LORA_TRAINED");

    // The pool directory holds the adapter under the name the lanes select.
    std::filesystem::path directory;
    struct Guard {
        std::filesystem::path path;

        ~Guard() {
            if (!path.empty()) { std::filesystem::remove_all(path); }
        }
    } guard;
    if (adapter != nullptr) {
        directory = std::filesystem::temp_directory_path() /
                    ("ninfer_qwen4_logprobs_lora_" + std::to_string(::getpid()));
        std::filesystem::remove_all(directory);
        std::filesystem::create_directories(directory);
        guard.path = directory;
        std::filesystem::create_symlink(std::filesystem::absolute(adapter),
                                        directory / (std::string(kAdapterName) + ".lora.ninfer"));
    } else {
        std::cout << "adapter lanes skipped: NINFER_QWEN4_35B_A3B_LORA_TRAINED is not set\n";
    }

    try {
        for (const Mode& mode : {Mode{"ordinary", ninfer::SpeculativeBackend::None, 0},
                                 Mode{"mtp2", ninfer::SpeculativeBackend::Mtp, 2}}) {
            ninfer::Engine engine(engine_options(artifact, mode, directory));
            if (const int result = exercise(engine, mode, adapter != nullptr); result != 0) {
                return result;
            }
            std::cout << mode.name << " ok\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
