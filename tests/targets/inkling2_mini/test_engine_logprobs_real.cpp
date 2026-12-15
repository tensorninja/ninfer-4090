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
#include <string_view>
#include <utility>
#include <vector>

// Token log probabilities through the public Engine on Inkling 2 Mini: scoring a token never
// changes the tokens a lane generates, in ordinary and DSpark decode (K = 3, and K = 7 at eight
// lanes, 64 verify columns), at one and eight lanes, with lanes that do and do not ask for scores
// and base and adapter lanes side by side. The token trace carries the prompt ids and one score
// for every committed token, in model and sampler mode; a sampler score at temperature 1 without
// filters is the model score renormalized over the 20 candidates, and sampler mode refuses
// penalties. The scores are checked for internal consistency and against the published text;
// their numerics against an FP64 oracle belong to the token_logprobs Op test.

namespace {

constexpr std::uint32_t kLanes        = 8;
constexpr std::uint32_t kOutputTokens = 48;
constexpr const char* kAdapterName    = "trained";
// The spellings with which Inkling's output session frames a tool-call block on the content
// channel (serving's tool parser moves the block into a call).
constexpr std::string_view kToolCallOpen  = "<|content_invoke_tool_json|>";
constexpr std::string_view kToolCallClose = "<|end_message|>";

struct Mode {
    const char* name;
    ninfer::SpeculativeBackend backend;
    std::uint32_t draft_tokens;
};

ninfer::EngineOptions engine_options(const char* artifact, const Mode& mode,
                                     const std::filesystem::path& lora_directory = {}) {
    ninfer::EngineOptions options;
    options.artifact_path            = artifact;
    options.max_context              = 1024;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(kLanes * 1024);
    options.prefill_chunk            = 256;
    options.max_concurrency          = kLanes;
    options.use_cuda_graph           = true;
    options.vision_mode              = ninfer::VisionMode::Off;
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

ninfer::PromptInput question(std::uint32_t lane, bool thinking, bool tools) {
    ninfer::PromptInput input;
    input.options.enable_thinking = thinking;
    ninfer::ChatMessage user;
    user.role = "user";
    user.parts.push_back(ninfer::MessagePart{
        .kind  = ninfer::MessagePartKind::Text,
        .text  = tools ? "What is the weather in Paris right now? Call the get_weather tool."
                       : questions()[lane % questions().size()],
        .media = {}});
    input.messages.push_back(std::move(user));
    if (tools) {
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"get_weather","description":"Get the )"
            R"(current weather for a city.","parameters":{"type":"object","properties":)"
            R"({"city":{"type":"string"}},"required":["city"]}}})");
    }
    return input;
}

// One lane of a run. Raw output with no stop tokens publishes every generated token's spelling,
// so a scored raw lane has exactly one entry per token.
struct Lane {
    std::uint32_t prompt = 0;
    bool greedy          = true;
    std::uint64_t seed   = 0;
    bool logprobs        = false;
    std::uint32_t top    = 0;
    bool raw             = true;
    bool adapter         = false;
    bool sampler         = false; // sampler-mode scores
    bool unpenalized     = false; // no presence or frequency penalty, as sampler mode needs
    bool untruncated     = false; // temperature 1 with no top-k, top-p or min-p
    bool token_ids       = false;
    bool tools           = false;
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
            engine.prepare(question(lane.prompt, thinking, lane.tools)), request_options(lane)));
    }
    std::vector<Outcome> outcomes(lanes.size());
    for (std::size_t index = 0; index < lanes.size(); ++index) {
        outcomes[index].result = handles[index].wait(&outcomes[index].stream);
    }
    return outcomes;
}

int fail(const std::string& label, const std::string& message) {
    std::cerr << label << ": " << message << '\n';
    return 1;
}

bool same_entry(const ninfer::TokenLogprob& left, const ninfer::TokenLogprob& right) {
    return left.id == right.id && left.channel == right.channel && left.logprob == right.logprob &&
           left.text_begin == right.text_begin && left.text_end == right.text_end &&
           left.top.size() == right.top.size();
}

// Every tool-call block's byte range [open, end of close) in `content`.
std::vector<std::pair<std::uint64_t, std::uint64_t>> tool_blocks(const std::string& content) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> blocks;
    for (std::size_t open = content.find(kToolCallOpen); open != std::string::npos;
         open = content.find(kToolCallOpen, open + 1)) {
        const std::size_t close = content.find(kToolCallClose, open + kToolCallOpen.size());
        const std::uint64_t end =
            close == std::string::npos ? content.size() : close + kToolCallClose.size();
        blocks.emplace_back(open, end);
    }
    return blocks;
}

// Checks one scored lane: score bounds, ranked alternatives, the chosen token's agreement with
// them, byte ranges that tile each channel's published text in token order, tool-call blocks that
// are whole entries, and the streamed entries.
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
    if (entries.empty()) { return fail(label, "a scored lane published no entries"); }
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

    std::array<std::uint64_t, 2> covered{};
    std::array<std::uint64_t, 2> previous_begin{};
    std::size_t token = 0;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const ninfer::TokenLogprob& entry = entries[index];
        const std::string where           = "entry " + std::to_string(index);
        const auto found = std::find(result.generated_token_ids.begin() +
                                         static_cast<std::ptrdiff_t>(token),
                                     result.generated_token_ids.end(), entry.id);
        if (found == result.generated_token_ids.end()) {
            return fail(label, where + " is out of token order");
        }
        token = static_cast<std::size_t>(found - result.generated_token_ids.begin()) + 1;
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
        // Each channel's ranges cover its published text in order, without gaps; tokens that
        // split a code point share the range of the text they complete.
        const bool reasoning           = entry.channel == ninfer::OutputChannel::Reasoning;
        const std::size_t channel      = reasoning ? 0 : 1;
        const std::uint64_t text_bytes = reasoning ? result.reasoning.size() : result.content.size();
        if (entry.text_begin >= entry.text_end || entry.text_end > text_bytes ||
            entry.text_begin > covered[channel] || entry.text_begin < previous_begin[channel] ||
            entry.text_end < covered[channel]) {
            return fail(label, where + " has an invalid text range");
        }
        previous_begin[channel] = entry.text_begin;
        covered[channel]        = entry.text_end;
    }
    if (covered[0] != result.reasoning.size() || covered[1] != result.content.size()) {
        return fail(label, "entries do not cover the published text");
    }
    // A tool parser that moves a block out of content drops exactly the entries inside it.
    for (const auto& [open, end] : tool_blocks(result.content)) {
        for (const ninfer::TokenLogprob& entry : entries) {
            if (entry.channel != ninfer::OutputChannel::Content) { continue; }
            const bool inside  = entry.text_begin >= open && entry.text_end <= end;
            const bool outside = entry.text_end <= open || entry.text_begin >= end;
            if (!inside && !outside) {
                return fail(label, "an entry straddles a tool-call block");
            }
        }
    }
    return 0;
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
            actual.content != expected.content || actual.reasoning != expected.reasoning) {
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
        (void)engine.submit(engine.prepare(question(0, false, false)), std::move(options));
    } catch (const ninfer::RequestError& error) {
        if (error.kind() == ninfer::RequestErrorKind::IncompatibleOptions) { return 0; }
        return fail(label, std::string("penalized sampler mode failed as ") + error.what());
    }
    return fail(label, "penalized sampler mode was accepted");
}

int exercise(ninfer::Engine& engine, const Mode& mode, bool full) {
    const std::string label = mode.name;
    if (!engine.load_summary().logprobs_supported) {
        return fail(label, "the Inkling target does not report logprob support");
    }
    // One lane greedy with alternatives, sampled without, and sampled with the maximum count; then
    // eight lanes all scored, and every other lane scored.
    std::vector<std::pair<std::string, std::vector<Lane>>> cases{
        {" w8 sampled", lanes(kLanes, false, 3, false)},
        {" w8 mixed", lanes(kLanes, true, 2, true)},
        {" w8 sampled sampler", sampler_lanes(lanes(kLanes, false, 3, false))},
        {" w8 mixed sampler", sampler_lanes(lanes(kLanes, false, 20, true))},
    };
    if (full) {
        cases.insert(cases.begin(),
                     {{" w1 greedy", lanes(1, true, 5, false)},
                      {" w1 sampled", lanes(1, false, 0, false)},
                      {" w1 top20", lanes(1, false, ninfer::kMaxTopLogprobs, false)},
                      {" w1 greedy sampler", sampler_lanes(lanes(1, true, 5, false))}});
    }
    for (const auto& [name, scored] : cases) {
        if (const int result = compare(engine, label + name, scored, mode.backend); result != 0) {
            return result;
        }
    }
    if (const int result = compare_untruncated(engine, label, kLanes); result != 0) {
        return result;
    }
    if (!full) { return 0; }
    if (const int result = check_penalty_refusal(engine, label); result != 0) { return result; }
    // Chat output with reasoning, model stops and a tool call: entries follow the
    // reasoning/content split and the tool-call blocks, and the trace scores every token.
    std::vector<Lane> chat = lanes(3, true, 1, false);
    for (Lane& lane : chat) {
        lane.raw       = false;
        lane.token_ids = true;
    }
    chat[2].tools = true;
    if (const int result = compare(engine, label + " w3 thinking", chat, mode.backend, true);
        result != 0) {
        return result;
    }
    return compare(engine, label + " w3 thinking sampler", sampler_lanes(chat), mode.backend, true);
}

int verify_option_validation(ninfer::Engine& engine) {
    const auto rejected = [&](ninfer::RequestOptions options) {
        try {
            (void)engine.submit(engine.prepare(question(0, false, false)), std::move(options));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    ninfer::RequestOptions too_many;
    too_many.execution.logprobs     = true;
    too_many.execution.top_logprobs = ninfer::kMaxTopLogprobs + 1;
    ninfer::RequestOptions without;
    without.execution.top_logprobs = 1;
    if (!rejected(std::move(too_many)) || !rejected(std::move(without))) {
        return fail("validation", "invalid logprob options were accepted");
    }
    return 0;
}

// Base and adapter lanes share a batch (the adapted graph twins); scoring every other lane leaves
// every lane's tokens alone.
int exercise_lora(const char* artifact, const char* adapter) {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() /
                                            ("ninfer_logprobs_lora_" + std::to_string(::getpid()));
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    struct Guard {
        std::filesystem::path path;

        ~Guard() { std::filesystem::remove_all(path); }
    } guard{directory};
    std::filesystem::create_symlink(std::filesystem::absolute(adapter),
                                    directory / (std::string(kAdapterName) + ".lora.ninfer"));

    for (const Mode& mode : {Mode{"lora", ninfer::SpeculativeBackend::None, 0},
                             Mode{"lora dspark3", ninfer::SpeculativeBackend::DSpark, 3}}) {
        ninfer::Engine engine(engine_options(artifact, mode, directory));
        std::vector<Lane> mixed = lanes(kLanes, true, 2, true);
        for (std::uint32_t index = 0; index < kLanes; ++index) {
            mixed[index].adapter = (index / 2) % 2 == 0;
        }
        if (const int result = compare(engine, std::string(mode.name) + " w8 mixed", mixed,
                                       mode.backend);
            result != 0) {
            return result;
        }
    }
    return 0;
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

} // namespace

int main() {
    const char* artifact = env_or_null("NINFER_INKLING2_MINI_WEIGHTS");
    if (artifact == nullptr || !std::filesystem::exists(artifact)) {
        std::cout << "skip: NINFER_INKLING2_MINI_WEIGHTS does not name an artifact\n";
        return 77;
    }
    const char* adapter = env_or_null("NINFER_INKLING2_MINI_LORA_TRAINED");
    try {
        const Mode ordinary{"ordinary", ninfer::SpeculativeBackend::None, 0};
        {
            ninfer::Engine engine(engine_options(artifact, ordinary));
            if (const int result = verify_option_validation(engine); result != 0) { return result; }
            if (const int result = exercise(engine, ordinary, true); result != 0) { return result; }
        }
        const Mode dspark3{"dspark3", ninfer::SpeculativeBackend::DSpark, 3};
        {
            ninfer::Engine engine(engine_options(artifact, dspark3));
            if (const int result = exercise(engine, dspark3, true); result != 0) { return result; }
        }
        // Eight lanes of eight verify columns score 64 columns in one call.
        const Mode dspark7{"dspark7", ninfer::SpeculativeBackend::DSpark, 7};
        {
            ninfer::Engine engine(engine_options(artifact, dspark7));
            if (const int result = exercise(engine, dspark7, false); result != 0) { return result; }
        }
        if (adapter != nullptr) {
            if (const int result = exercise_lora(artifact, adapter); result != 0) { return result; }
        } else {
            std::cout << "LoRA skipped: NINFER_INKLING2_MINI_LORA_TRAINED is not set\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
