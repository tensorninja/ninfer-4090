// Muse Glimmer 1.5 30B through the public Engine on the real artifact, on its default fq4g32 global
// KV: a chat request reasons, answers and stops on the model's stop token; a row's greedy tokens do
// not depend on whether it decodes alone or in a batch of 2 or 4 (call invariance across the
// per-batch CUDA Graphs); a seeded default-sampling request (top_k 64) is reproducible; and a
// continuation survives every state transaction: a retained lane continues at its frontier or
// rewinds to its turn checkpoint, and a slot snapshot or an L2 image of that lane restores the same
// state, so the next turn's greedy tokens are identical. Seeded sampled rollouts of different
// lengths are bit for bit the same alone, in any batch or submission order, and with or without
// CUDA Graphs. A DFlash-2 Engine repeats every check, and an eager one's greedy tokens and scores
// are those of a cold prefill.
//
// Needs NINFER_MUSE_GLIMMER_WEIGHTS and about 18 GB of free device memory; skips otherwise.

#include "ninfer/engine.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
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

// The first 24 tokens of the oracle corpus' `ckpt_prose` (Pride and Prejudice).
const std::vector<ninfer::TokenId> kPrompt{200000, 7936, 636, 759,  618,   1745,   11340, 24,
                                           536,    3129, 702, 6783, 3786,  106248, 320,   1880,
                                           39,     436,  290, 198,  10406, 811,    24,    622};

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

void chat_answers_and_stops(ninfer::Engine& engine) {
    const ninfer::GenerationResult result = engine.generate(
        engine.prepare(conversation({text_message("user", "What is the capital of Australia?")})),
        greedy(1024, true));
    std::cout << "chat: " << result.generated_token_ids.size() << " tokens, reasoning "
              << result.reasoning_tokens << ", content '" << result.content << "'\n";
    expect(result.finish_reason == ninfer::FinishReason::StopToken,
           "chat did not finish on the model's stop token");
    expect(result.reasoning_tokens > 0 && !result.reasoning.empty(), "chat did not reason");
    expect(result.content.find("Canberra") != std::string::npos, "chat did not answer Canberra");
}

// An eager DFlash-2 round verifies its columns with the arithmetic of one prefill span of them:
// each greedy token and its score are bit for bit those a cold prefill of the prompt and the
// tokens before it reads out.
void expect_prefill_scores(ninfer::Engine& engine, const ninfer::GenerationResult& run) {
    const auto& tokens = run.generated_token_ids;
    const auto& scores = run.generated_token_logprobs;
    expect(scores.size() == tokens.size(), "the DFlash-2 run did not score its tokens");
    if (scores.size() != tokens.size()) { return; }
    std::string differing;
    for (std::size_t index = 1; index < tokens.size(); ++index) {
        std::vector<ninfer::TokenId> ids = kPrompt;
        ids.insert(ids.end(), tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(index));
        ninfer::RequestOptions one = greedy(1, false);
        one.execution.logprobs     = true;
        const ninfer::GenerationResult cold =
            engine.generate(engine.prepare_tokens(ids, false), one);
        if (cold.generated_token_ids != std::vector<ninfer::TokenId>{tokens[index]} ||
            cold.generated_token_logprobs != std::vector<float>{scores[index]}) {
            differing += " " + std::to_string(index);
        }
    }
    expect(differing.empty(), "DFlash-2 tokens differ from cold prefill at" + differing);
}

// A row's greedy tokens and scores alone and in batches of 2 .. lanes. Returns the solo run.
ninfer::GenerationResult batch_invariant(ninfer::Engine& engine, std::uint32_t lanes) {
    constexpr std::uint32_t kOutputs = 48;
    ninfer::RequestOptions scored    = greedy(kOutputs, false);
    scored.execution.logprobs        = true;
    const ninfer::GenerationResult solo =
        engine.generate(engine.prepare_tokens(kPrompt, false), scored);
    expect(solo.generated_token_ids.size() == kOutputs, "solo run is short");
    if (solo.speculative.enabled) {
        const ninfer::SpeculativeStats& stats = solo.speculative;
        std::cout << "dflash solo: " << stats.rounds << " rounds, accepted "
                  << stats.accepted_tokens << " of " << stats.drafted_tokens << " drafts, "
                  << static_cast<double>(kOutputs) / static_cast<double>(stats.rounds)
                  << " tokens per round\n";
        expect(stats.accepted_tokens > 0, "the assistant's drafts were never accepted");
    }

    for (std::uint32_t batch = 2; batch <= lanes; batch *= 2) {
        std::vector<ninfer::GenerationHandle> handles;
        for (std::uint32_t row = 0; row < batch; ++row) {
            handles.push_back(
                engine.submit(engine.prepare_tokens(kPrompt, false), scored,
                              std::chrono::steady_clock::now() + std::chrono::minutes(5), {}));
        }
        std::vector<ninfer::GenerationResult> rows(batch);
        std::vector<std::thread> waiters;
        for (std::uint32_t row = 0; row < batch; ++row) {
            waiters.emplace_back([&, row] { rows[row] = handles[row].wait(); });
        }
        for (auto& waiter : waiters) { waiter.join(); }
        for (std::uint32_t row = 0; row < batch; ++row) {
            expect(rows[row].generated_token_ids == solo.generated_token_ids &&
                       rows[row].generated_token_logprobs == solo.generated_token_logprobs,
                   "batch " + std::to_string(batch) + " row " + std::to_string(row) +
                       " differs from the solo run");
        }
    }
    return solo;
}

// Default sampling (temperature 1, top_k 64, top_p 0.95) with a seed: the same seed draws the same
// tokens, and the draws are not all the greedy ones.
void seeded_sampling(ninfer::Engine& engine) {
    constexpr std::uint32_t kOutputs = 64;
    const auto run                   = [&](std::uint64_t seed) {
        ninfer::RequestOptions options;
        options.execution.requested_output_tokens = kOutputs;
        options.execution.allow_prefix_reuse      = false;
        options.execution.sampling.seed           = seed;
        options.stop.include_model_defaults       = false;
        return engine.generate(engine.prepare_tokens(kPrompt, false), options).generated_token_ids;
    };
    const auto first  = run(1234);
    const auto second = run(1234);
    const auto greedy_tokens =
        engine.generate(engine.prepare_tokens(kPrompt, false), greedy(kOutputs, false))
            .generated_token_ids;
    expect(first.size() == kOutputs && first == second, "seeded sampling is not reproducible");
    expect(first != greedy_tokens, "default sampling drew the greedy tokens");
}

// Rollouts of prompts of 0.3K to 5K tokens with their own seeds: each one's sampled tokens and
// scores are those of the same request alone, whatever it shares its rounds with (all four in
// either submission order, or in pairs) and whichever captured profile covers its frontier.
constexpr std::uint32_t kRollouts       = 4;
constexpr std::uint32_t kRolloutOutputs = 64;

ninfer::PromptInput rollout_prompt(std::uint32_t index) {
    static constexpr const char* kSubjects[] = {"lighthouse", "orchard", "foundry", "observatory"};
    static constexpr std::uint32_t kLines[]  = {12, 45, 110, 220};
    std::string body = "Here are notes on a " + std::string(kSubjects[index]) + ":\n";
    for (std::uint32_t line = 0; line < kLines[index]; ++line) {
        body += "Note " + std::to_string(line + 1) + ": the " + kSubjects[index] +
                " keeps record " + std::to_string((line * 7919U + index * 104729U) % 100000U) +
                " in ledger " + std::to_string(line % 13) + ", checked on day " +
                std::to_string(line % 29 + 1) + ".\n";
    }
    body += "Summarize the notes.";
    return conversation({text_message("user", body)});
}

ninfer::RequestOptions rollout_options(std::uint32_t index) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = kRolloutOutputs;
    options.execution.allow_prefix_reuse      = false;
    options.execution.logprobs                = true;
    options.execution.sampling.seed           = 4100 + index;
    options.stop.include_model_defaults       = false;
    return options;
}

struct Rollout {
    std::vector<ninfer::TokenId> tokens;
    std::vector<float> scores;
    bool operator==(const Rollout&) const = default;
};

std::vector<Rollout> rollouts_alone(ninfer::Engine& engine) {
    std::vector<Rollout> out;
    for (std::uint32_t index = 0; index < kRollouts; ++index) {
        const ninfer::GenerationResult result =
            engine.generate(engine.prepare(rollout_prompt(index)), rollout_options(index));
        out.push_back({result.generated_token_ids, result.generated_token_logprobs});
        expect(out.back().tokens.size() == kRolloutOutputs &&
                   out.back().scores.size() == kRolloutOutputs,
               "rollout " + std::to_string(index) + " is short or unscored");
    }
    return out;
}

void rollouts_in_any_batch(ninfer::Engine& engine, const std::vector<Rollout>& alone,
                           const std::string& label) {
    const auto run = [&](const std::vector<std::uint32_t>& order, const std::string& name) {
        std::vector<ninfer::GenerationHandle> handles;
        for (std::uint32_t index : order) {
            handles.push_back(
                engine.submit(engine.prepare(rollout_prompt(index)), rollout_options(index),
                              std::chrono::steady_clock::now() + std::chrono::minutes(10), {}));
        }
        for (std::size_t at = 0; at < order.size(); ++at) {
            const ninfer::GenerationResult result = handles[at].wait();
            const Rollout got{result.generated_token_ids, result.generated_token_logprobs};
            expect(got == alone[order[at]], label + ": rollout " + std::to_string(order[at]) + " " +
                                                name + " differs from the rollout alone");
        }
    };
    run({0, 1, 2, 3}, "submitted in order");
    run({3, 2, 1, 0}, "submitted in reverse");
    run({2, 0}, "paired");
    run({1, 3}, "paired");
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
void append_at_frontier(ninfer::Engine& engine, const std::filesystem::path& scratch,
                        std::uint32_t lanes) {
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
    erase_all(engine, lanes);
}

// Chat: echoing the turn continues the lane; dropping its reasoning re-renders the turn, so the
// lane rewinds to its checkpoint at the first prompt's end. Both survive a slot snapshot, and the
// checkpoint image published with the first turn restores the rewind from L2.
void turn_checkpoint(ninfer::Engine& engine, const std::filesystem::path& scratch,
                     std::uint32_t lanes) {
    const std::string question           = "What is the capital of Australia?";
    const ninfer::GenerationResult first = engine.generate(
        engine.prepare(conversation({text_message("user", question)})), greedy(1024, true, true));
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
                             text_message("user", "And of New Zealand? Answer in one word.")});
    };
    const ninfer::GenerationResult echoed =
        engine.generate(engine.prepare(turn(true)), greedy(1024, true, true));
    std::cout << "chat echo: path " << static_cast<int>(echoed.prefix_reuse_path) << ", reused "
              << echoed.reused_prompt_tokens << " of " << echoed.prompt.prompt_tokens
              << ", content '" << echoed.content << "'\n";
    expect(echoed.reused_prompt_tokens >= prompt_end,
           "chat echo: the retained lane was not continued");
    expect(echoed.content.find("Wellington") != std::string::npos,
           "chat echo did not answer Wellington");
    (void)engine.restore_slot(lane, snapshot);
    expect_same_turn(engine.generate(engine.prepare(turn(true)), greedy(1024, true, true)), echoed,
                     "chat echo: slot restore");

    (void)engine.restore_slot(lane, snapshot);
    const ninfer::GenerationResult rewound =
        engine.generate(engine.prepare(turn(false)), greedy(1024, true, true));
    std::cout << "chat rewind: path " << static_cast<int>(rewound.prefix_reuse_path) << ", reused "
              << rewound.reused_prompt_tokens << ", content '" << rewound.content << "'\n";
    expect(rewound.reused_prompt_tokens > 0 && rewound.reused_prompt_tokens <= prompt_end,
           "chat rewind: the lane did not rewind into the first prompt");
    expect(rewound.content.find("Wellington") != std::string::npos,
           "chat rewind did not answer Wellington");
    (void)engine.restore_slot(lane, snapshot);
    expect_same_turn(engine.generate(engine.prepare(turn(false)), greedy(1024, true, true)),
                     rewound, "chat rewind: slot restore");

    erase_all(engine, lanes);
    const ninfer::GenerationResult cached =
        engine.generate(engine.prepare(turn(false)), greedy(1024, true, true));
    expect(cached.continuation.source == ninfer::ContinuationSource::L2,
           "chat rewind: the published image was not restored from L2");
    expect(cached.content.find("Wellington") != std::string::npos,
           "chat L2 restore did not answer Wellington");
    erase_all(engine, lanes);
}

ninfer::EngineOptions engine_options(const char* weights, std::uint32_t lanes) {
    ninfer::EngineOptions options;
    options.artifact_path                      = weights;
    options.max_context                        = 8192;
    options.kv_capacity                        = ninfer::KvCapacityPolicy::explicit_capacity(16384);
    options.max_concurrency                    = lanes;
    options.prefill_chunk                      = 2048;
    options.continuation_cache.tiers           = ninfer::ContinuationCacheTiers::L1L2;
    options.continuation_cache.l2_capacity_mib = 2048;
    options.use_cuda_graph                     = true;
    return options;
}

void continuation_transactions(ninfer::Engine& engine, std::uint32_t lanes) {
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() / "ninfer_muse_glimmer_engine_real";
    std::filesystem::create_directories(scratch);
    append_at_frontier(engine, scratch, lanes);
    turn_checkpoint(engine, scratch, lanes);
    std::filesystem::remove_all(scratch);
}

ninfer::MessagePart media(const std::filesystem::path& source) {
    std::ifstream file(source, std::ios::binary);
    if (!file) { throw std::runtime_error("missing Vision fixture: " + source.string()); }
    ninfer::MessagePart part{.kind = ninfer::MessagePartKind::Media};
    part.media.kind =
        source.extension() == ".mkv" ? ninfer::MediaKind::Video : ninfer::MediaKind::Image;
    part.media.bytes.assign(std::istreambuf_iterator<char>(file), {});
    return part;
}

ninfer::PromptInput visual_prompt(ninfer::MessagePart part, bool followup = false) {
    auto message = text_message("user", "Describe the colors in this scene.");
    message.parts.insert(message.parts.begin(), std::move(part));
    auto input = conversation({std::move(message)});
    if (followup) {
        input.messages.push_back(text_message("assistant", "There are contrasting colors."));
        input.messages.push_back(text_message("user", "Which are brightest?"));
    }
    return input;
}

// Cancel while a projected image is still live across prefill chunks.
struct CancelPrefill : ninfer::OutputSink {
    bool cancel = false;

    void publish(ninfer::OutputDelta) override {}

    void publish_prompt_progress(ninfer::PromptProgress p) override {
        if (p.processed_prompt_tokens >= 256 && p.processed_prompt_tokens < p.prompt_tokens) {
            cancel = true;
        }
    }
};

void vision_transactions(const char* weights, const std::filesystem::path& root) {
    using namespace ninfer;
    const auto image   = media(root / "ramp.png");
    const auto video   = media(root / "movie.mkv");
    const auto scratch = std::filesystem::temp_directory_path() / "ninfer_muse_glimmer_vision_real";
    std::filesystem::remove_all(scratch);
    auto opts                                  = engine_options(weights, 8);
    opts.max_context                           = 4096;
    opts.kv_capacity                           = KvCapacityPolicy::automatic();
    opts.prefill_chunk                         = 128;
    opts.speculative.backend                   = SpeculativeBackend::DFlash;
    opts.speculative.draft_tokens              = 3;
    opts.continuation_cache.tiers              = ContinuationCacheTiers::L1L2L3;
    opts.continuation_cache.directory          = scratch;
    opts.continuation_cache.persist_min_tokens = 1;
    std::uint32_t depth                        = 0;
    {
        Engine engine(opts);
        expect(engine.load_summary().vision_mode == VisionMode::Dynamic,
               "DFlash Auto did not lease Vision");
        auto first = engine.generate(engine.prepare(visual_prompt(image)), greedy(16, false, true));
        depth      = first.prompt.prompt_tokens;
        expect(first.timings.encoded_vision_tokens == 256 &&
                   first.timings.vision_upload_seconds > 0 && first.speculative.rounds > 0 &&
                   depth < 2048,
               "first visual DFlash prefill");
        auto next =
            engine.generate(engine.prepare(visual_prompt(image, true)), greedy(16, false, true));
        expect(next.reused_prompt_tokens >= depth && !next.timings.encoded_vision_tokens &&
                   next.speculative.rounds > 0,
               "visual checkpoint did not continue without the encoder");

        // The placeholder ids and grid are identical, but all the pixels have changed.
        auto changed             = image;
        const std::string header = "P6\n448 448\n255\n";
        changed.media.bytes.assign(header.begin(), header.end());
        changed.media.bytes.resize(header.size() + 448 * 448 * 3, 0);
        auto miss =
            engine.generate(engine.prepare(visual_prompt(changed, true)), greedy(16, false, true));
        expect(miss.prompt.prompt_tokens == next.prompt.prompt_tokens &&
                   miss.reused_prompt_tokens < depth && miss.timings.encoded_vision_tokens == 256 &&
                   !miss.timings.vision_upload_seconds &&
                   miss.session_digest != next.session_digest,
               "changed pixels reused stale features or reuploaded weights");
        CancelPrefill sink;
        auto cancelled = engine.generate(engine.prepare(visual_prompt(media(root / "medium.png"))),
                                         greedy(12, false), &sink,
                                         CancellationView([&] { return sink.cancel; }));
        expect(cancelled.finish_reason == FinishReason::Cancelled &&
                   cancelled.generated_token_ids.empty(),
               "visual prefill was not cancelled");
        auto movie = engine.generate(engine.prepare(visual_prompt(video)), greedy(16, false));
        expect(movie.timings.encoded_vision_tokens == 228 && !movie.timings.vision_upload_seconds &&
                   movie.speculative.rounds > 0,
               "video could not reuse the released lease");
        erase_all(engine, 8);
        auto restored =
            engine.generate(engine.prepare(visual_prompt(image, true)), greedy(16, false, true));
        expect(restored.continuation.source == ContinuationSource::L2 &&
                   restored.reused_prompt_tokens >= depth &&
                   !restored.timings.encoded_vision_tokens,
               "L2 lost the visual prefix");

        // Publishing a prefix through one image must not bind its alias to a later item.
        const auto pair = [&](const MessagePart& second) {
            auto input                     = visual_prompt(image);
            auto& parts                    = input.messages.front().parts;
            parts.front().cache_breakpoint = true;
            parts.push_back(second);
            return engine.generate(engine.prepare(std::move(input)), greedy(16, false, true));
        };
        const auto both = pair(video);
        expect(both.timings.encoded_vision_tokens == 256 + 228, "missing interleaved features");
        erase_all(engine, 8);
        const auto partial = pair(changed);
        expect(partial.reused_prompt_tokens > 256 && partial.timings.encoded_vision_tokens == 256,
               "changing the second item invalidated the first image's breakpoint");

        std::vector<GenerationHandle> handles;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
        for (int i = 0; i < 8; ++i) {
            handles.push_back(engine.submit(engine.prepare(visual_prompt(image)),
                                            greedy(128, false), deadline, {}));
        }
        std::set<int> slots;
        for (auto& handle : handles) {
            auto result = handle.wait();
            slots.insert(result.slot);
            expect(result.timings.encoded_vision_tokens == 256 &&
                       result.generated_token_ids.size() == 128 && result.speculative.rounds > 0 &&
                       result.speculative.accepted_tokens < result.speculative.drafted_tokens,
                   "batched visual generation did not exercise draft rejection");
        }
        expect(slots.size() == 8, "eight visual requests did not overlap");
    }
    {
        // Restart with resident weights. The codec and cache identities are placement independent.
        opts.max_concurrency = 1;
        opts.vision_mode     = VisionMode::On;
        Engine engine(opts);
        auto restored =
            engine.generate(engine.prepare(visual_prompt(image, true)), greedy(16, false, true));
        expect(restored.continuation.source == ContinuationSource::L3 &&
                   restored.reused_prompt_tokens >= depth &&
                   !restored.timings.encoded_vision_tokens,
               "L3 lost the visual prefix across restart");
        auto cold = engine.generate(engine.prepare(visual_prompt(image)), greedy(16, false));
        expect(cold.timings.encoded_vision_tokens == 256 && !cold.timings.vision_upload_seconds &&
                   cold.speculative.rounds > 0,
               "resident image prefill");
    }
    std::filesystem::remove_all(scratch);
}

} // namespace

// DFlash-2 decode (three drafts per round) repeats every check on its own Engine, and its
// continuations carry the assistant's context through every transaction. An eager DFlash-2
// Engine's greedy run scores exactly like cold prefill (expect_prefill_scores). Seeded rollouts
// are the same alone, in any batch, and on an eager Engine (plain and DFlash-2).
int main() {
    const char* weights = std::getenv("NINFER_MUSE_GLIMMER_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_MUSE_GLIMMER_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        if (const char* fixtures = std::getenv("NINFER_MUSE_GLIMMER_VISION_FIXTURES")) {
            vision_transactions(weights, fixtures);
        }
        constexpr std::uint32_t kLanes = 4;
        std::vector<Rollout> plain, speculative;
        {
            ninfer::Engine engine(engine_options(weights, kLanes));
            expect(engine.load_summary().target == "muse_glimmer_1_5_30b", "wrong target");
            expect(engine.load_summary().vision_mode == ninfer::VisionMode::On,
                   "Auto did not fall back to resident Vision with a small explicit pool");
            expect(engine.memory_summary().kv_cache == ninfer::KvCacheStorage::FractionalQ4Group32,
                   "the default global KV is not fq4g32");

            chat_answers_and_stops(engine);
            (void)batch_invariant(engine, kLanes);
            seeded_sampling(engine);
            plain = rollouts_alone(engine);
            rollouts_in_any_batch(engine, plain, "plain");
            continuation_transactions(engine, kLanes);
        }
        {
            // Eager decode launches each round for its own frontier, not a profile's.
            ninfer::EngineOptions options = engine_options(weights, kLanes);
            options.vision_mode           = ninfer::VisionMode::Off;
            options.use_cuda_graph        = false;
            ninfer::Engine engine(options);
            expect(rollouts_alone(engine) == plain, "eager rollouts differ from graph rollouts");
        }
        const auto dflash = [&](std::uint32_t lanes, bool graphs) {
            ninfer::EngineOptions options    = engine_options(weights, lanes);
            options.vision_mode              = ninfer::VisionMode::Off;
            options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
            options.speculative.draft_tokens = 3;
            options.use_cuda_graph           = graphs;
            if (lanes == 1) {
                options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(8192);
            }
            return options;
        };
        {
            ninfer::Engine engine(dflash(kLanes, true));
            chat_answers_and_stops(engine);
            (void)batch_invariant(engine, kLanes);
            seeded_sampling(engine);
            speculative = rollouts_alone(engine);
            rollouts_in_any_batch(engine, speculative, "DFlash-2");
            continuation_transactions(engine, kLanes);
        }
        {
            ninfer::Engine engine(dflash(1, false));
            expect_prefill_scores(engine, batch_invariant(engine, 1));
            expect(rollouts_alone(engine) == speculative,
                   "eager DFlash-2 rollouts differ from graph rollouts");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
