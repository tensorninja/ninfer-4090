// Qwen4-35B-A3B suspend/resume on the real artifact (suspend_real_checks.h), and suspend(true)
// releasing and restoring its routed experts. Needs NINFER_QWEN4_35B_A3B_WEIGHTS,
// NINFER_QWEN4_35B_A3B_LORA_TRAINED and NINFER_QWEN4_35B_A3B_LORA_ZERO, the adapter the suspended
// reload swaps in; skips otherwise.

#include "../suspend_real_checks.h"

#include <cstdlib>
#include <cstring>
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

GenerationHandle submit(Engine& engine, Run run) {
    PromptInput input;
    input.messages.push_back(
        {.role  = "user",
         .parts = {{.text = "Explain how a printing press works in five detailed paragraphs."}}});
    input.options.enable_thinking = false;
    RequestOptions options;
    options.execution.requested_output_tokens = run.tokens;
    options.execution.sampling.temperature    = run.temperature;
    options.execution.sampling.seed           = 713;
    options.execution.allow_prefix_reuse      = run.reuse;
    if (run.adapter) { options.execution.adapter = "policy"; }
    options.execution.logprobs          = run.logprobs;
    options.execution.top_logprobs      = run.logprobs ? 5U : 0U;
    options.stop.include_model_defaults = false;
    return engine.submit(engine.prepare(std::move(input)), options);
}

const Case kCase{.submit = submit, .min_launches = [](const GenerationResult&) { return 31U; }};

// The routed experts' host copies match their device bytes, suspend(true) frees them, and resume
// restores them at the same addresses with unchanged outputs.
void release_weights(Engine& engine, const Outputs& expected) {
    const std::uint64_t releasable = engine.load_summary().releasable_weight_bytes;
    check(releasable > (16ULL << 30), "routed experts are not releasable");
    std::uint64_t copied = 0;
    std::vector<std::byte> device;
    for (const auto& weight : engine.weight_table()) {
        if (weight.host_copy == nullptr) { continue; }
        check(weight.name.find("/routed_") != std::string::npos, "unexpected releasable object");
        device.resize(weight.bytes);
        cuda(cudaMemcpy(device.data(), weight.base, weight.bytes, cudaMemcpyDeviceToHost));
        check(std::memcmp(device.data(), weight.host_copy, weight.bytes) == 0,
              "host copy differs from the device bytes");
        copied += weight.bytes;
    }
    check(copied + (64ULL << 20) >= releasable && copied <= releasable,
          "releasable objects do not cover the releasable bytes");
    for (int cycle = 0; cycle < 2; ++cycle) {
        auto start = Clock::now();
        // The first cycle releases an Engine that is already suspended.
        if (cycle == 0) { engine.suspend(); }
        const auto before = free_bytes();
        engine.suspend(true);
        const auto suspended = seconds(start);
        const auto freed     = free_bytes() - before;
        std::cout << "release cycle=" << cycle << " suspend=" << suspended << " freed=" << freed
                  << " releasable=" << releasable << std::endl;
        check(freed + (64ULL << 20) >= releasable, "releasable weights were not freed");
        engine.suspend(true);
        if (cycle == 0) {
            // Too little memory for the experts: resume fails and leaves them released.
            void* allocation;
            cuda(cudaMalloc(&allocation, free_bytes() - releasable / 2));
            bool failed = false;
            try {
                engine.resume();
            } catch (const std::runtime_error& error) {
                std::cout << "release resume failure: " << error.what() << std::endl;
                failed = true;
            }
            cuda(cudaFree(allocation));
            check(failed, "expected resume OOM");
            check(free_bytes() + (64ULL << 20) >= before + freed, "failed resume kept memory");
            unavailable([&] { submit(engine, {}); });
        }
        start = Clock::now();
        engine.resume();
        std::cout << "release resume=" << seconds(start) << std::endl;
        check(cold(engine, kCase) == expected.greedy, "greedy output changed after release");
        check(cold(engine, kCase, {.temperature = 0.8F}) == expected.sampled,
              "seeded output changed after release");
        check(cold(engine, kCase, {.adapter = true}) == expected.adapted,
              "adapter output changed after release");
    }
}

} // namespace

int main() {
    const auto* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    const auto* trained = std::getenv("NINFER_QWEN4_35B_A3B_LORA_TRAINED");
    const auto* zero    = std::getenv("NINFER_QWEN4_35B_A3B_LORA_ZERO");
    if (!weights || !trained || !zero) { return 77; }
    const auto dir = fs::temp_directory_path() / ("ninfer-suspend-" + std::to_string(getpid()));
    check(fs::create_directory(dir), "test directory exists");
    fs::copy_file(trained, dir / "policy.lora.ninfer");
    EngineOptions options;
    options.artifact_path            = weights;
    options.lora.directory           = dir;
    options.lora.slots               = 1;
    options.use_cuda_graph           = true;
    options.max_concurrency          = 2;
    options.max_context              = 32768;
    options.kv_capacity              = KvCapacityPolicy::explicit_capacity(65536);
    options.kv_cache                 = KvCacheStorage::BFloat16;
    options.vision_mode              = VisionMode::Off;
    options.continuation_cache.tiers = ContinuationCacheTiers::Off;
    options.releasable_weights       = true;
    options.suspended_admission_timeout_ms = static_cast<std::uint32_t>(kAdmissionWait.count());
    if (const auto* cache = std::getenv("NINFER_CONTINUATION_CACHE_DIR")) {
        options.continuation_cache.directory = cache;
    }
    Engine engine = construct(options);
    release_weights(engine, exercise(engine, kCase, dir, zero));
    fs::remove_all(dir);
    sticky_fault(std::move(engine), kCase);
}
