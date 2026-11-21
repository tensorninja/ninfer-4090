// Inkling 2 Mini through the public Engine on the real artifact: a chat request thinks, answers
// and stops on the model's stop token; and a row's greedy tokens do not depend on whether it
// decodes alone or in a batch (call invariance across the per-batch CUDA Graphs).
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

ninfer::RequestOptions greedy(std::uint32_t outputs, bool model_stops) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = model_stops;
    return options;
}

// "What is the capital of France?" under the chat template (the oracle fixtures' prompt).
const std::vector<ninfer::TokenId> kPrompt{200002, 200004, 34182,  279,    154554, 150628, 25,
                                           220,    15,     200010, 200000, 200004, 1775,   149884,
                                           149876, 151451, 149879, 151194, 30,     200010};

void chat_answers_and_stops(ninfer::Engine& engine) {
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
}

void batch_invariant(ninfer::Engine& engine) {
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
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_INKLING2_MINI_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_INKLING2_MINI_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        ninfer::EngineOptions options;
        options.artifact_path            = weights;
        options.max_context              = 4096;
        options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(8192);
        options.max_concurrency          = 2;
        options.prefill_chunk            = 1024;
        options.kv_cache                 = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
        options.continuation_cache.tiers = ninfer::ContinuationCacheTiers::Off;
        options.use_cuda_graph           = true;
        ninfer::Engine engine(options);
        expect(engine.load_summary().target == "inkling2_mini", "wrong target");

        chat_answers_and_stops(engine);
        batch_invariant(engine);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
