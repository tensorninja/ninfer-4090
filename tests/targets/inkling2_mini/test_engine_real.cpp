// Inkling 2 Mini through the public Engine on the real artifact: a chat request thinks, answers
// and stops on the model's stop token; a row's greedy tokens do not depend on whether it decodes
// alone or in a batch (call invariance across the per-batch CUDA Graphs); and a continuation
// survives every state transaction exactly: a retained lane continues at its frontier or rewinds
// to its turn checkpoint, and a slot snapshot or an L2 image of that lane restores the very same
// state, so the next turn's greedy tokens are identical.
//
// The suite runs without a drafter and again with DSpark (K=3), whose greedy tokens must equal the
// first run's and whose lane state, draft context included, must survive the same transactions.
// A sampled DSpark request then checks that the rejection rule accepts a sane share of drafts.
//
// On each fresh Engine the first request also checks the expert route counters: every visit row
// counts top_k experts for each prefill token and for each decode or verify column, which the
// captured decode graphs must reach too.
//
// Needs NINFER_INKLING2_MINI_WEIGHTS and about 20 GB of free device memory; skips otherwise.

#include "ninfer/engine.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kSkip = 77;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

ninfer::RequestOptions greedy(std::uint32_t outputs, bool model_stops, bool reuse = false) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = model_stops;
    return options;
}

// "What is the capital of France?" under the chat template (the oracle fixtures' prompt).
const std::vector<ninfer::TokenId> kPrompt{200002, 200004, 34182,  279,    154554, 150628, 25,
                                           220,    15,     200010, 200000, 200004, 1775,   149884,
                                           149876, 151451, 149879, 151194, 30,     200010};

constexpr std::uint32_t kDSparkDrafts = 3;

// The greedy tokens of the first run, which the DSpark run must reproduce.
struct GreedyTokens {
    std::vector<ninfer::TokenId> chat;
    std::vector<ninfer::TokenId> solo;
};

std::uint64_t row_sum(const std::vector<std::uint64_t>& counts, std::size_t row,
                      std::size_t experts) {
    std::uint64_t sum = 0;
    for (std::size_t expert = 0; expert < experts; ++expert) {
        sum += counts[row * experts + expert];
    }
    return sum;
}

// Runs first on a fresh Engine, so the counters hold this request alone.
void expert_routing(ninfer::Engine& engine, std::uint32_t verify_width) {
    const ninfer::GenerationResult result =
        engine.generate(engine.prepare_tokens(kPrompt, false), greedy(16, false));
    expect(result.generated_token_ids.size() == 16, "routing request is short");

    // The worker publishes its stats and folds the counters when it goes idle, just after the
    // result is published.
    std::uint64_t prefill_tokens = 0;
    std::uint64_t decode_columns = 0;
    ninfer::ExpertRouting routing;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        const ninfer::RuntimeStats stats = engine.runtime_stats();
        prefill_tokens                   = stats.computed_prefill_tokens;
        decode_columns                   = stats.decode_row_rounds * verify_width;
        routing                          = engine.expert_routing();
        if (!routing.rows.empty() &&
            row_sum(routing.prefill, 0, routing.experts) == routing.top_k * prefill_tokens &&
            row_sum(routing.decode, 0, routing.experts) == routing.top_k * decode_columns) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);

    expect(routing.available && routing.experts == 128 && routing.top_k == 8 &&
               routing.rows.size() == 48,
           "expert routing has the wrong shape");
    if (routing.rows.size() != 48) { return; }
    expect(routing.rows[6].label == "L6\u00b71" && routing.rows[18].label == "L6\u00b72" &&
               routing.rows[18].layer == 6 && routing.rows[18].pass == 2 &&
               routing.rows[47].label == "L23",
           "expert routing rows are mislabelled");
    expect(prefill_tokens == kPrompt.size(), "routing request prefilled an unexpected count");
    expect(decode_columns > 0, "routing request ran no decode round");
    for (std::size_t row = 0; row < routing.rows.size(); ++row) {
        const std::uint64_t prefill = row_sum(routing.prefill, row, routing.experts);
        const std::uint64_t decode  = row_sum(routing.decode, row, routing.experts);
        expect(prefill == routing.top_k * prefill_tokens,
               "visit " + std::to_string(row) + " counted " + std::to_string(prefill) +
                   " prefill routes, expected " + std::to_string(routing.top_k * prefill_tokens));
        expect(decode == routing.top_k * decode_columns,
               "visit " + std::to_string(row) + " counted " + std::to_string(decode) +
                   " decode routes, expected " + std::to_string(routing.top_k * decode_columns));
    }
    std::cout << "expert routing: " << prefill_tokens << " prefill tokens, " << decode_columns
              << " decode columns on every visit\n";
}

std::vector<ninfer::TokenId> chat_answers_and_stops(ninfer::Engine& engine) {
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(ninfer::MessagePart{.text = "What is the capital of France?"});
    input.messages.push_back(std::move(message));
    const ninfer::GenerationResult result =
        engine.generate(engine.prepare(std::move(input)), greedy(512, true));
    std::cout << "chat: " << result.generated_token_ids.size() << " tokens, reasoning "
              << result.reasoning_tokens << ", content '" << result.content << "'\n";
    expect(result.finish_reason == ninfer::FinishReason::StopToken,
           "chat did not finish on the model's stop token");
    expect(result.reasoning_tokens > 0 && !result.reasoning.empty(), "chat did not think");
    expect(result.content.find("Paris") != std::string::npos, "chat did not answer Paris");
    return result.generated_token_ids;
}

std::vector<ninfer::TokenId> batch_invariant(ninfer::Engine& engine) {
    constexpr std::uint32_t kOutputs = 32;
    const ninfer::GenerationResult solo =
        engine.generate(engine.prepare_tokens(kPrompt, false), greedy(kOutputs, false));
    expect(solo.generated_token_ids.size() == kOutputs, "solo run is short");

    std::vector<ninfer::GenerationHandle> handles;
    for (int row = 0; row < 2; ++row) {
        handles.push_back(
            engine.submit(engine.prepare_tokens(kPrompt, false), greedy(kOutputs, false),
                          std::chrono::steady_clock::now() + std::chrono::minutes(5), {}));
    }
    std::vector<ninfer::GenerationResult> rows(2);
    std::vector<std::thread> waiters;
    for (int row = 0; row < 2; ++row) {
        waiters.emplace_back([&, row] { rows[row] = handles[row].wait(); });
    }
    for (auto& waiter : waiters) { waiter.join(); }
    for (int row = 0; row < 2; ++row) {
        expect(rows[row].generated_token_ids == solo.generated_token_ids,
               "batched row " + std::to_string(row) + " differs from the solo run");
    }
    return solo.generated_token_ids;
}

ninfer::ChatMessage text_message(std::string role, std::string text, std::string reasoning = {}) {
    ninfer::ChatMessage message;
    message.role              = std::move(role);
    message.reasoning_content = std::move(reasoning);
    message.parts.push_back(ninfer::MessagePart{.text = std::move(text)});
    return message;
}

ninfer::PromptInput conversation(std::vector<ninfer::ChatMessage> messages) {
    ninfer::PromptInput input;
    input.messages = std::move(messages);
    return input;
}

void expect_same_turn(const ninfer::GenerationResult& restored,
                      const ninfer::GenerationResult& resident, const std::string& label) {
    expect(restored.prefix_reuse_path == resident.prefix_reuse_path &&
               restored.reused_prompt_tokens == resident.reused_prompt_tokens,
           label + " continued from a different depth");
    expect(restored.generated_token_ids == resident.generated_token_ids,
           label + " generated different tokens than the resident lane");
}

void erase_all(ninfer::Engine& engine, std::uint32_t lanes) {
    for (std::uint32_t lane = 0; lane < lanes; ++lane) { (void)engine.erase_slot(lane); }
}

// Raw tokens: the next prompt repeats the whole ledger, so the lane appends at its frontier.
void append_at_frontier(ninfer::Engine& engine, const std::filesystem::path& scratch) {
    constexpr std::uint32_t kOutputs = 16;
    const ninfer::GenerationResult first =
        engine.generate(engine.prepare_tokens(kPrompt, true), greedy(kOutputs, false, true));
    expect(first.generated_token_ids.size() == kOutputs && first.slot >= 0,
           "append: first turn did not retain its lane");
    const auto lane     = static_cast<std::uint32_t>(first.slot);
    const auto snapshot = (scratch / "append.slot").string();
    const auto saved    = engine.save_slot(lane, snapshot);
    const auto frontier = static_cast<std::uint32_t>(kPrompt.size() + kOutputs - 1);
    expect(saved.tokens == frontier + 1, "append: snapshot depth is not the ledger");

    std::vector<ninfer::TokenId> next = kPrompt;
    next.insert(next.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    next.insert(next.end(), kPrompt.begin() + 10, kPrompt.end());
    const ninfer::GenerationResult resident =
        engine.generate(engine.prepare_tokens(next, true), greedy(kOutputs, false, true));
    std::cout << "append: reused " << resident.reused_prompt_tokens << " of "
              << resident.prompt.prompt_tokens << '\n';
    expect(resident.prefix_reuse_path == ninfer::PrefixReusePath::AppendAtFrontier &&
               resident.reused_prompt_tokens == frontier,
           "append: the retained lane was not continued at its frontier");

    (void)engine.restore_slot(lane, snapshot);
    const ninfer::GenerationResult restored =
        engine.generate(engine.prepare_tokens(next, true), greedy(kOutputs, false, true));
    expect_same_turn(restored, resident, "append: slot restore");
    erase_all(engine, 2);
}

// Chat: echoing the turn continues the lane; dropping its reasoning re-renders the turn, so the
// lane rewinds to its checkpoint at the first prompt's end. Both survive a slot snapshot, and the
// checkpoint image published with the first turn restores the rewind from L2.
void turn_checkpoint(ninfer::Engine& engine, const std::filesystem::path& scratch) {
    const std::string question           = "What is the capital of France?";
    const ninfer::GenerationResult first = engine.generate(
        engine.prepare(conversation({text_message("user", question)})), greedy(512, true, true));
    expect(first.finish_reason == ninfer::FinishReason::StopToken && first.slot >= 0,
           "chat: first turn did not finish and retain its lane");
    const auto lane     = static_cast<std::uint32_t>(first.slot);
    const auto snapshot = (scratch / "chat.slot").string();
    (void)engine.save_slot(lane, snapshot);
    const std::uint32_t prompt_end = first.prompt.prompt_tokens;

    const auto turn = [&](bool echo_reasoning) {
        return conversation({text_message("user", question),
                             text_message("assistant", first.content,
                                          echo_reasoning ? first.reasoning : std::string()),
                             text_message("user", "And of Germany? Answer in one word.")});
    };
    const ninfer::GenerationResult echoed =
        engine.generate(engine.prepare(turn(true)), greedy(512, true, true));
    std::cout << "chat echo: path " << static_cast<int>(echoed.prefix_reuse_path) << ", reused "
              << echoed.reused_prompt_tokens << " of " << echoed.prompt.prompt_tokens
              << ", content '" << echoed.content << "'\n";
    expect(echoed.prefix_reuse_path != ninfer::PrefixReusePath::FullReset &&
               echoed.reused_prompt_tokens >= prompt_end,
           "chat echo: the retained lane was not continued");
    expect(echoed.content.find("Berlin") != std::string::npos, "chat echo did not answer Berlin");
    (void)engine.restore_slot(lane, snapshot);
    expect_same_turn(engine.generate(engine.prepare(turn(true)), greedy(512, true, true)), echoed,
                     "chat echo: slot restore");

    (void)engine.restore_slot(lane, snapshot);
    const ninfer::GenerationResult rewound =
        engine.generate(engine.prepare(turn(false)), greedy(512, true, true));
    std::cout << "chat rewind: path " << static_cast<int>(rewound.prefix_reuse_path) << ", reused "
              << rewound.reused_prompt_tokens << ", content '" << rewound.content << "'\n";
    expect(rewound.prefix_reuse_path == ninfer::PrefixReusePath::RestoreTurnCheckpoint &&
               rewound.reused_prompt_tokens == prompt_end,
           "chat rewind: the lane did not rewind to its turn checkpoint");
    expect(rewound.content.find("Berlin") != std::string::npos,
           "chat rewind did not answer Berlin");
    (void)engine.restore_slot(lane, snapshot);
    expect_same_turn(engine.generate(engine.prepare(turn(false)), greedy(512, true, true)), rewound,
                     "chat rewind: slot restore");

    erase_all(engine, 2);
    const ninfer::GenerationResult cached =
        engine.generate(engine.prepare(turn(false)), greedy(512, true, true));
    expect(cached.continuation.source == ninfer::ContinuationSource::L2,
           "chat rewind: the published checkpoint image was not restored from L2");
    expect_same_turn(cached, rewound, "chat rewind: L2 restore");
    erase_all(engine, 2);
}

// Default sampling with DSpark: every round drafts K and licenses a prefix of them, and a sane
// share survives the rejection rule (greedy acceptance on this kind of text is about 50%).
void sampled_acceptance(ninfer::Engine& engine) {
    constexpr std::uint32_t kOutputs = 256;
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = kOutputs;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    const ninfer::GenerationResult result     = engine.generate(
        engine.prepare(conversation(
            {text_message("user", "Explain step by step how a hash map resolves collisions.")})),
        options);
    const ninfer::SpeculativeStats& stats = result.speculative;
    const double per_round = static_cast<double>(stats.accepted_tokens + stats.rounds) /
                             static_cast<double>(std::max<std::uint64_t>(stats.rounds, 1));
    std::cout << "sampled dspark: " << stats.rounds << " rounds, " << stats.accepted_tokens
              << " of " << stats.drafted_tokens << " drafts accepted, " << per_round
              << " tokens/round\n";
    expect(result.generated_token_ids.size() == kOutputs, "sampled dspark run is short");
    expect(stats.enabled && stats.backend == ninfer::SpeculativeBackend::DSpark &&
               stats.draft_window == kDSparkDrafts && stats.rounds > 0,
           "sampled dspark run did not draft");
    expect(stats.drafted_tokens == stats.rounds * kDSparkDrafts &&
               stats.accepted_tokens <= stats.drafted_tokens,
           "sampled dspark counts are inconsistent");
    bool prefix = stats.accepted_per_position.size() == kDSparkDrafts;
    for (std::size_t i = 1; prefix && i < stats.accepted_per_position.size(); ++i) {
        prefix = stats.accepted_per_position[i] <= stats.accepted_per_position[i - 1];
    }
    expect(prefix, "sampled dspark acceptance is not prefix-shaped");
    expect(per_round > 1.3, "sampled dspark accepts too few drafts");
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_INKLING2_MINI_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_INKLING2_MINI_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        GreedyTokens reference;
        for (const bool dspark : {false, true}) {
            std::cout << (dspark ? "with DSpark\n" : "without a drafter\n");
            ninfer::EngineOptions options;
            options.artifact_path   = weights;
            options.max_context     = 4096;
            options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(8192);
            options.max_concurrency = 2;
            options.prefill_chunk   = 1024;
            options.kv_cache        = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
            options.continuation_cache.tiers           = ninfer::ContinuationCacheTiers::L1L2;
            options.continuation_cache.l2_capacity_mib = 2048;
            options.use_cuda_graph                     = true;
            if (dspark) {
                options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens = kDSparkDrafts;
            }
            ninfer::Engine engine(options);
            expect(engine.load_summary().target == "inkling2_mini", "wrong target");
            expert_routing(engine, dspark ? kDSparkDrafts + 1 : 1);

            GreedyTokens tokens{.chat = chat_answers_and_stops(engine),
                                .solo = batch_invariant(engine)};
            if (dspark) {
                expect(tokens.chat == reference.chat && tokens.solo == reference.solo,
                       "DSpark greedy tokens differ from decoding without a drafter");
            } else {
                reference = std::move(tokens);
            }
            const std::filesystem::path scratch =
                std::filesystem::temp_directory_path() / "ninfer_inkling2_engine_real";
            std::filesystem::create_directories(scratch);
            append_at_frontier(engine, scratch);
            turn_checkpoint(engine, scratch);
            std::filesystem::remove_all(scratch);
            if (dspark) { sampled_acceptance(engine); }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
