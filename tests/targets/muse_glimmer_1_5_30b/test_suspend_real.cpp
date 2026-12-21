// Muse Glimmer 1.5 30B suspend/resume on the real artifact (suspend_real_checks.h) in the
// configuration that serves beside an in-process trainer: DFlash-2 with 15 drafts, dynamic Vision,
// fq4g32 KV, CUDA Graphs and one adapter slot. A dynamic Vision image encodes again after every
// resume with unchanged tokens, and suspend(true) is refused because Muse holds no releasable
// weights.
//
// Needs NINFER_MUSE_GLIMMER_WEIGHTS (an artifact with the assistant and Vision) and
// NINFER_MUSE_GLIMMER_LORA_POOL holding strong.lora.ninfer and zero.lora.ninfer, the adapter the
// suspended reload swaps in; skips otherwise. With NINFER_MUSE_GLIMMER_EMBEDDING_FIXTURES, a
// directory holding embedding.lora.ninfer, reframed.lora.ninfer (other default instruction and
// Matryoshka widths) and retrained.lora.ninfer (same metadata, another head), it also reloads an
// embedding adapter while an embedding request waits.

#include "../suspend_real_checks.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
using namespace ninfer;
using namespace ninfer::test::suspend;
namespace fs = std::filesystem;

ChatMessage user(std::string text) {
    ChatMessage message;
    message.role = "user";
    message.parts.push_back(MessagePart{.text = std::move(text)});
    return message;
}

RequestOptions options(Run run) {
    RequestOptions options;
    options.execution.requested_output_tokens = run.tokens;
    options.execution.sampling.temperature    = run.temperature;
    options.execution.sampling.seed           = 713;
    options.execution.allow_prefix_reuse      = run.reuse;
    if (run.adapter) { options.execution.adapter = "policy"; }
    options.execution.logprobs          = run.logprobs;
    options.execution.top_logprobs      = run.logprobs ? 5U : 0U;
    options.stop.include_model_defaults = false;
    return options;
}

GenerationHandle submit(Engine& engine, Run run) {
    PromptInput input;
    input.messages.push_back(
        user("Explain how a printing press works in five detailed paragraphs."));
    return engine.submit(engine.prepare(std::move(input)), options(run));
}

// A 448x448 colour ramp: 256 visual tokens.
MessagePart ramp() {
    MessagePart part{.kind = MessagePartKind::Media};
    part.media.kind          = MediaKind::Image;
    const std::string header = "P6\n448 448\n255\n";
    auto& bytes              = part.media.bytes;
    bytes.assign(header.begin(), header.end());
    for (int y = 0; y < 448; ++y) {
        for (int x = 0; x < 448; ++x) {
            bytes.push_back(static_cast<std::uint8_t>(x * 255 / 447));
            bytes.push_back(static_cast<std::uint8_t>(y * 255 / 447));
            bytes.push_back(static_cast<std::uint8_t>((x + y) * 255 / 894));
        }
    }
    return part;
}

std::vector<TokenId> image(Engine& engine) {
    PromptInput input;
    input.messages.push_back(user("Describe the colors in this image."));
    input.messages.front().parts.insert(input.messages.front().parts.begin(), ramp());
    const auto result = engine.generate(engine.prepare(std::move(input)), options({}));
    std::cout << "image vision_tokens=" << result.timings.encoded_vision_tokens
              << " upload=" << result.timings.vision_upload_seconds << std::endl;
    check(result.timings.encoded_vision_tokens == 256 && !result.reused_prompt_tokens &&
              result.speculative.rounds > 0 && result.generated_token_ids.size() == 32,
          "dynamic Vision image did not encode cold under DFlash-2");
    return result.generated_token_ids;
}

// Every DFlash-2 round replays at least one graph.
const Case kCase{
    .submit       = submit,
    .min_launches = [](const GenerationResult& r) { return unsigned(r.speculative.rounds); },
    .after_resume = image};

} // namespace

int main() {
    const auto* weights = std::getenv("NINFER_MUSE_GLIMMER_WEIGHTS");
    const auto* pool    = std::getenv("NINFER_MUSE_GLIMMER_LORA_POOL");
    if (!weights || !pool || !fs::exists(fs::path(pool) / "strong.lora.ninfer") ||
        !fs::exists(fs::path(pool) / "zero.lora.ninfer")) {
        std::cout << "SKIP: NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_POOL\n";
        return 77;
    }
    const auto dir = fs::temp_directory_path() / ("ninfer-suspend-" + std::to_string(getpid()));
    check(fs::create_directory(dir), "test directory exists");
    fs::copy_file(fs::path(pool) / "strong.lora.ninfer", dir / "policy.lora.ninfer");
    const auto* embedding = std::getenv("NINFER_MUSE_GLIMMER_EMBEDDING_FIXTURES");
    if (embedding) {
        fs::copy_file(fs::path(embedding) / "embedding.lora.ninfer", dir / "embedding.lora.ninfer");
    }
    EngineOptions options;
    options.artifact_path                  = weights;
    options.lora.directory                 = dir;
    options.lora.slots                     = 1;
    options.use_cuda_graph                 = true;
    options.max_concurrency                = 2;
    options.max_context                    = 32768;
    options.kv_capacity                    = KvCapacityPolicy::automatic(); // room for the lease
    options.kv_cache                       = KvCacheStorage::FractionalQ4Group32;
    options.vision_mode                    = VisionMode::Dynamic;
    options.speculative.backend            = SpeculativeBackend::DFlash;
    options.speculative.draft_tokens       = 15;
    options.continuation_cache.tiers       = ContinuationCacheTiers::Off;
    options.suspended_admission_timeout_ms = static_cast<std::uint32_t>(kAdmissionWait.count());
    Engine engine                          = construct(options);
    check(engine.load_summary().vision_mode == VisionMode::Dynamic, "Vision is not dynamic");
    check(!engine.weight_table().empty(), "Muse exposes no weight table");
    (void)exercise(engine, kCase, dir, fs::path(pool) / "zero.lora.ninfer");
    if (embedding) {
        embedding_reload_while_suspended(engine, dir, fs::path(embedding) / "reframed.lora.ninfer",
                                         fs::path(embedding) / "retrained.lora.ninfer");
    }
    bool refused = false;
    try {
        engine.suspend(true);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused && !engine.suspended(), "suspend(true) without releasable weights");
    fs::remove_all(dir);
    sticky_fault(std::move(engine), kCase);
    std::cout << "PASS" << std::endl;
}
