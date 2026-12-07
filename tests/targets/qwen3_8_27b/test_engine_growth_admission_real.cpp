// Regression for tensorninja/ninfer-4090#3. A lane that decodes past its admission reservation
// holds more pages than its admission ledger recorded. A request that fits that stale ledger but
// not the real pool must wait for the incumbent instead of failing the engine with
// "protected head is not blocked by frozen incumbents".

#include "ninfer/engine.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <vector>

namespace {

constexpr std::uint32_t kPool          = 16384;
constexpr std::uint32_t kIncumbentTail = 9000;
constexpr std::uint32_t kHeadTrigger   = 8000;
constexpr std::uint32_t kHeadPrompt    = 7000;
constexpr std::uint32_t kHeadOutput    = 2048;

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path             = artifact;
    options.max_context               = kPool;
    options.kv_capacity               = ninfer::KvCapacityPolicy::explicit_capacity(kPool);
    options.max_concurrency           = 2;
    options.kv_cache                  = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens  = 3;
    options.speculative.proposal_head = ninfer::ProposalHead::Optimized;
    options.continuation_cache.tiers  = ninfer::ContinuationCacheTiers::Off;
    options.repetition_guard.enabled  = false;
    options.vision_mode               = ninfer::VisionMode::Off;
    return options;
}

std::vector<ninfer::TokenId> prompt_tokens(std::size_t count, std::uint32_t salt) {
    std::vector<ninfer::TokenId> tokens(count);
    for (std::size_t i = 0; i < count; ++i) {
        tokens[i] = static_cast<ninfer::TokenId>(1000 + (i * 7919 + salt) % 50000);
    }
    return tokens;
}

ninfer::RequestOptions greedy(std::uint32_t output_tokens) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = output_tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    return options;
}

bool generated(const char* name, std::future<ninfer::GenerationResult>& future,
               std::uint32_t expected) {
    try {
        const ninfer::GenerationResult result = future.get();
        if (result.generated_token_ids.size() != expected ||
            result.finish_reason != ninfer::FinishReason::OutputLimit) {
            std::cerr << name << " generated " << result.generated_token_ids.size()
                      << " tokens, expected " << expected << '\n';
            return false;
        }
        return true;
    } catch (const std::exception& error) {
        std::cerr << name << " failed: " << error.what() << '\n';
        return false;
    }
}

int exercise(const char* artifact) {
    ninfer::Engine engine(engine_options(artifact));

    // Admission reserves the prompt plus a 4,096-token decode window; everything past that is
    // acquired by decode growth.
    ninfer::GenerationHandle incumbent_handle =
        engine.submit(engine.prepare_tokens(prompt_tokens(32, 1)), greedy(kIncumbentTail));
    std::future<ninfer::GenerationResult> incumbent =
        std::async(std::launch::async, [&] { return incumbent_handle.wait(); });

    // The trigger is the incumbent's committed decode, not wall time. Past it the incumbent's
    // KV covers at least 8,032 tokens, while its admission reservation covered 4,128.
    while (engine.runtime_stats().committed_decode_tokens < kHeadTrigger) {
        if (incumbent.wait_for(std::chrono::milliseconds(50)) == std::future_status::ready) {
            std::cerr << "incumbent finished before the head was submitted\n";
            (void)generated("incumbent", incumbent, kIncumbentTail);
            return 1;
        }
    }

    // The head reserves 7,000 + 2,047 tokens: it fits next to the incumbent's reservation
    // (13,175 <= 16,384) but not next to its grown entitlement (> 17,079), so it must wait.
    ninfer::GenerationHandle head_handle =
        engine.submit(engine.prepare_tokens(prompt_tokens(kHeadPrompt, 2)), greedy(kHeadOutput));
    std::future<ninfer::GenerationResult> head =
        std::async(std::launch::async, [&] { return head_handle.wait(); });

    const bool incumbent_ok = generated("incumbent", incumbent, kIncumbentTail);
    const bool head_ok      = generated("head", head, kHeadOutput);
    if (!incumbent_ok || !head_ok) { return 1; }

    // The engine still serves after the head waited out the incumbent.
    try {
        const ninfer::GenerationResult after =
            engine.generate(engine.prepare_tokens(prompt_tokens(16, 3)), greedy(4));
        if (after.generated_token_ids.size() != 4) {
            std::cerr << "request after the contention generated "
                      << after.generated_token_ids.size() << " tokens\n";
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "request after the contention failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_QWEN3_8_27B_WEIGHTS");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_QWEN3_8_27B_WEIGHTS is not set\n";
        return 77;
    }
    if (const int result = exercise(artifact); result != 0) { return result; }
    std::cout << "ok\n";
    return 0;
}
