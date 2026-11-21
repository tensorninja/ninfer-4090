// Real artifact: the question and token row stay identical; only the pixels change.
#include "ninfer/engine.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ninfer;

PromptInput color_prompt(bool red) {
    constexpr int w = 639, h = 479;
    const std::string header = "P6\n639 479\n255\n";
    MessagePart image{.kind = MessagePartKind::Media};
    auto& bytes = image.media.bytes;
    bytes.assign(header.begin(), header.end());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool square = std::abs(x - w / 2) < 160 && std::abs(y - h / 2) < 160;
            bytes.push_back(!square || red ? 255 : 0);
            bytes.push_back(!square ? 255 : 0);
            bytes.push_back(!square || !red ? 255 : 0);
        }
    }
    PromptInput prompt;
    prompt.options.enable_thinking = false;
    prompt.messages.push_back(
        {.role  = "user",
         .parts = {std::move(image),
                   {.text = "What color is the square? Answer with a single color word."}}});
    return prompt;
}

void check(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void test(const char* weights) {
    EngineOptions options;
    options.artifact_path     = weights;
    options.max_context       = 1024;
    options.kv_capacity       = KvCapacityPolicy::explicit_capacity(1024);
    options.kv_cache          = KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.enable_vision     = true;
    options.vision_max_tokens = 192;
    // The 16x12 placeholder rectangle necessarily crosses chunk boundaries.
    options.prefill_chunk                      = 64;
    options.continuation_cache.tiers           = ContinuationCacheTiers::L1L2;
    options.continuation_cache.l2_capacity_mib = 512;
    Engine engine(options);
    auto over = color_prompt(true);
    over.messages.push_back(over.messages.front());
    try {
        (void)engine.count_tokens(std::move(over));
        throw std::runtime_error("over-budget image prompt was accepted");
    } catch (const RequestError& error) {
        check(error.kind() == RequestErrorKind::MediaBudgetExceeded, "wrong overflow error");
    }

    auto run = [&](bool red, bool cached) {
        auto prepared = engine.prepare(color_prompt(red));
        check(prepared.summary().has_media &&
                  prepared.summary().prompt_tokens == engine.count_tokens(color_prompt(red)),
              "incorrect media prompt count");
        RequestOptions request;
        request.execution.requested_output_tokens = 192;
        request.execution.sampling.temperature    = 0;
        request.execution.allow_prefix_reuse      = true;
        auto result                               = engine.generate(std::move(prepared), request);
        std::cout << "answer='" << result.content << "', reused=" << result.reused_prompt_tokens
                  << ", tower=" << result.timings.vision_seconds << '\n';
        std::ranges::transform(result.content, result.content.begin(),
                               [](unsigned char c) { return std::tolower(c); });
        check(result.content.find(red ? "red" : "blue") != std::string::npos, "wrong square color");
        check((result.timings.vision_seconds == 0) == cached, "wrong tower reuse");
        check(cached ? result.reused_prompt_tokens == result.prompt.prompt_tokens - 1
                     : result.reused_prompt_tokens < 192,
              "wrong image prefix reuse");
        return result.continuation.source;
    };
    run(true, false);
    run(true, true);
    run(false, false);
    (void)engine.erase_slot(0);
    check(run(true, true) == ContinuationSource::L2, "image prefix did not survive L2 restore");
}
} // namespace

int main() {
    const char* weights = std::getenv("NINFER_INKLING2_MINI_WEIGHTS");
    if (!weights || !*weights) { return 77; }
    try {
        test(weights);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
