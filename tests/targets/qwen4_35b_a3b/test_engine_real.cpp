// Qwen4-35B-A3B through the public Engine on the real artifact: chat prompts rendered by the
// family encoder decode greedily, stop on a model stop token and repeat exactly on a cold rerun;
// a raw-id prompt runs the same route. The load summary accounts for the mapped n-gram table and
// automatic KV capacity resolves a positive page-aligned context.
//
// NINFER_QWEN4_KV selects the KV codec (bf16 or rk4v4, default rk4v4) and NINFER_QWEN4_MAX_CONTEXT
// the context ceiling (default 262144; BF16 KV cannot hold that on 24 GB). NINFER_QWEN4_CONCURRENCY
// sets the lanes (default 8), NINFER_QWEN4_MTP the MTP draft tokens (unset: no MTP). With
// NINFER_QWEN4_GREEDY_OUT set, each chat request's prompt and greedy ids are appended to that file
// as one JSON line (user text, thinking, prompt token count, generated ids) for the oracle's
// teacher-forced argmax. NINFER_QWEN4_LONG_PARAGRAPHS sizes the final long prompt (default 160
// paragraphs, about 4k tokens; 1,200 reach about 32k).
//
// Needs NINFER_QWEN4_35B_A3B_WEIGHTS and about 21 GB of free device memory; skips otherwise.

#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSkip = 77;
// Qwen4 stops on <|im_end|> 248046 or <|endoftext|> 248044.
constexpr ninfer::TokenId kImEnd     = 248046;
constexpr ninfer::TokenId kEndOfText = 248044;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = true;
    return options;
}

ninfer::PromptInput chat(const std::string& user, bool thinking) {
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{.role  = "user",
                                                 .parts = {ninfer::MessagePart{.text = user}}});
    input.options.enable_thinking = thinking;
    return input;
}

std::string ids_json(const std::vector<ninfer::TokenId>& ids) {
    std::string out = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out += (i == 0 ? "" : ",") + std::to_string(ids[i]);
    }
    return out + "]";
}

double gib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    const char* kv_name = std::getenv("NINFER_QWEN4_KV");
    const std::string kv = kv_name != nullptr ? kv_name : "rk4v4";
    if (kv != "bf16" && kv != "rk4v4") {
        std::cerr << "FAIL: NINFER_QWEN4_KV must be bf16 or rk4v4\n";
        return 1;
    }
    const char* greedy_out = std::getenv("NINFER_QWEN4_GREEDY_OUT");
    try {
        ninfer::EngineOptions options;
        options.artifact_path   = weights;
        const char* max_context = std::getenv("NINFER_QWEN4_MAX_CONTEXT");
        options.max_context     = max_context != nullptr
                                      ? static_cast<std::uint32_t>(std::stoul(max_context))
                                      : 262144U;
        options.kv_capacity     = ninfer::KvCapacityPolicy::automatic();
        const char* concurrency = std::getenv("NINFER_QWEN4_CONCURRENCY");
        options.max_concurrency = concurrency != nullptr
                                      ? static_cast<std::uint32_t>(std::stoul(concurrency))
                                      : 8U;
        options.prefill_chunk   = 2048;
        options.kv_cache        = kv == "bf16" ? ninfer::KvCacheStorage::BFloat16
                                               : ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
        if (const char* mtp = std::getenv("NINFER_QWEN4_MTP"); mtp != nullptr && *mtp != '\0') {
            options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = static_cast<std::uint32_t>(std::stoul(mtp));
        }
        ninfer::Engine engine(options);

        const ninfer::LoadSummary load     = engine.load_summary();
        const ninfer::MemorySummary memory = engine.memory_summary();
        std::cout << "load: " << load.target << " " << load.model_id << "/" << load.weights_id
                  << ", " << load.load_seconds << " s, H2D " << load.host_to_device_bytes
                  << " B, mapped host " << load.mapped_host_bytes << " B ("
                  << gib(load.mapped_host_bytes) << " GiB), vision " << load.vision_mode_reason
                  << '\n';
        std::cout << "memory (" << kv << "): weights " << gib(memory.weights.capacity_bytes)
                  << " GiB, sequence " << gib(memory.sequence.capacity_bytes) << " GiB, workspace "
                  << gib(memory.workspace.capacity_bytes) << " GiB, KV capacity " << memory.kv_capacity
                  << " tokens (" << memory.kv_capacity_page_groups << " of "
                  << memory.kv_capacity_max_page_groups << " page groups), max context "
                  << memory.max_context << ", " << options.max_concurrency
                  << " lanes, graphs " << memory.cuda_graph_observed_bytes / 1048576.0
                  << " MiB observed of " << memory.cuda_graph_allowance_bytes / 1048576.0
                  << " MiB allowed, available after startup "
                  << gib(memory.available_after_startup_bytes) << " GiB\n";
        std::cout << "memory bytes: weights " << memory.weights.capacity_bytes
                  << ", available after weights " << memory.available_after_weights_bytes
                  << ", reservation " << memory.runtime_reservation_bytes << ", headroom "
                  << memory.kv_capacity_headroom_bytes << ", planned slack "
                  << memory.planned_slack_bytes << '\n';
        expect(load.target == "qwen4_35b_a3b", "the artifact did not load the Qwen4 package");
        expect(load.mapped_host_bytes > 0, "the n-gram table is not mapped host memory");
        expect(load.vision_mode == ninfer::VisionMode::Dynamic,
               "automatic Vision did not resolve dynamic on a Vision artifact");
        expect(memory.kv_capacity > 0 &&
                   memory.kv_capacity == memory.kv_capacity_page_groups * 64U, // 64-token pages
               "automatic KV capacity is not a positive page multiple");

        std::ofstream out;
        if (greedy_out != nullptr && *greedy_out != '\0') { out.open(greedy_out, std::ios::app); }

        struct Case {
            std::string user;
            bool thinking;
            std::uint32_t outputs;
        };
        const std::vector<Case> cases{
            {"What is the capital of France?", false, 32},
            {"Write a Python function that returns the n-th Fibonacci number.", false, 96},
            {"How many prime numbers are there between 10 and 30?", true, 128},
        };
        std::vector<std::vector<ninfer::TokenId>> generated;
        for (const Case& c : cases) {
            const ninfer::GenerationResult first =
                engine.generate(engine.prepare(chat(c.user, c.thinking)), greedy(c.outputs));
            const ninfer::GenerationResult second =
                engine.generate(engine.prepare(chat(c.user, c.thinking)), greedy(c.outputs));
            const auto& ids = first.generated_token_ids;
            std::cout << "--- " << c.user << " (thinking " << c.thinking << ", "
                      << first.prompt.prompt_tokens << " prompt tokens, " << ids.size()
                      << " generated)\nreasoning: " << first.reasoning << "\ncontent: "
                      << first.content << "\nprefill " << first.timings.prefill_seconds
                      << " s, decode " << first.timings.decode_seconds << " s ("
                      << (ids.size() > 1 ? first.timings.decode_seconds /
                                               static_cast<double>(ids.size() - 1)
                                         : 0.0) *
                             1000.0
                      << " ms/token)\n";
            expect(!ids.empty(), c.user + ": no token generated");
            expect(ids == second.generated_token_ids,
                   c.user + ": greedy tokens differ on a cold rerun");
            if (first.finish_reason == ninfer::FinishReason::StopToken) {
                expect(!ids.empty() && (ids.back() == kImEnd || ids.back() == kEndOfText),
                       c.user + ": stopped on a token that is not a model stop token");
            }
            if (out.is_open()) {
                out << "{\"user\": \"" << c.user << "\", \"thinking\": "
                    << (c.thinking ? "true" : "false")
                    << ", \"prompt_tokens\": " << first.prompt.prompt_tokens
                    << ", \"generated\": " << ids_json(ids) << "}\n";
            }
            generated.push_back(ids);
        }
        // The raw-id route: the first answer's ids as a token prompt decode, and repeat exactly.
        const ninfer::GenerationResult raw_first =
            engine.generate(engine.prepare_tokens(generated[0], false), greedy(16));
        const ninfer::GenerationResult raw_second =
            engine.generate(engine.prepare_tokens(generated[0], false), greedy(16));
        expect(raw_first.prompt.prompt_tokens == generated[0].size(),
               "a raw-id prompt changed its token count");
        expect(!raw_first.generated_token_ids.empty() &&
                   raw_first.generated_token_ids == raw_second.generated_token_ids,
               "a raw-id prompt does not decode reproducibly");

        // Concurrent requests share decode rounds. Each of 4, then 8, requests submitted together
        // completes with content, and its first token (sampled from its own prefill) equals the
        // one it produces alone. Later tokens are reported, not required to match: a decode round's
        // routes depend on its width, and this MoE amplifies that rounding through top-8 routing
        // flips (ninfer_qwen4_35b_a3b_decode_graph_real_test measures it).
        if (options.max_concurrency >= 4) {
            const std::vector<std::string> users{
                "Name three primary colors.",
                "What is 17 times 23?",
                "Translate 'good morning' into French and Spanish.",
                "Write a haiku about the sea.",
                "List the first five prime numbers.",
                "What does a CPU cache do? Answer in two sentences.",
                "Give a one-line Python expression that reverses a string s.",
                "Who wrote 'Pride and Prejudice'?",
            };
            std::vector<std::vector<ninfer::TokenId>> alone;
            for (const std::string& user : users) {
                alone.push_back(
                    engine.generate(engine.prepare(chat(user, false)), greedy(48)).generated_token_ids);
            }
            for (const std::size_t count : {std::size_t{4}, std::size_t{8}}) {
                if (count > options.max_concurrency) { continue; }
                std::vector<ninfer::GenerationHandle> handles;
                for (std::size_t i = 0; i < count; ++i) {
                    handles.push_back(engine.submit(engine.prepare(chat(users[i], false)), greedy(48)));
                }
                std::size_t agree = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    const ninfer::GenerationResult result = handles[i].wait();
                    const auto& ids                       = result.generated_token_ids;
                    expect(!ids.empty() && !result.content.empty(),
                           users[i] + ": no content generated concurrently");
                    agree += ids == alone[i] ? 1U : 0U;
                    expect(!ids.empty() && !alone[i].empty() && ids.front() == alone[i].front(),
                           users[i] + ": concurrent prefill token differs from solo (" +
                               std::to_string(count) + " concurrent)");
                    std::cout << "concurrent " << count << " [" << i << "] " << ids.size()
                              << " tokens, decode " << result.timings.decode_seconds
                              << " s: " << result.content << '\n';
                }
                std::cout << "concurrent " << count << ": " << agree << " of " << count
                          << " equal their solo greedy tokens\n";
            }
        }

        // An eager timing point at a longer prompt (not a performance claim).
        const char* paragraphs_env = std::getenv("NINFER_QWEN4_LONG_PARAGRAPHS");
        const int paragraphs = paragraphs_env != nullptr ? std::stoi(paragraphs_env) : 160;
        std::string long_text;
        for (int i = 0; i < paragraphs; ++i) {
            long_text += "Paragraph " + std::to_string(i) +
                         ": the quick brown fox jumps over the lazy dog while the engine counts "
                         "tokens and measures how long a prefill takes on this GPU. ";
        }
        long_text += "\nSummarize the text above in one sentence.";
        const ninfer::GenerationResult long_result =
            engine.generate(engine.prepare(chat(long_text, false)), greedy(64));
        const auto long_ids = long_result.generated_token_ids.size();
        std::cout << "timing: " << long_result.prompt.prompt_tokens << " prompt tokens prefill "
                  << long_result.timings.prefill_seconds << " s ("
                  << static_cast<double>(long_result.prompt.prompt_tokens) /
                         long_result.timings.prefill_seconds
                  << " tok/s), " << long_ids << " generated, decode "
                  << long_result.timings.decode_seconds << " s ("
                  << (long_ids > 1 ? static_cast<double>(long_ids - 1) /
                                         long_result.timings.decode_seconds
                                   : 0.0)
                  << " tok/s)\ncontent: " << long_result.content << '\n';
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
