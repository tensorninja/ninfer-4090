#include "ninfer/engine.h"

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace ninfer;
namespace fs = std::filesystem;

GenerationHandle submit(Engine& engine, bool reuse) {
    PromptInput input;
    input.messages.push_back(
        {.role  = "user",
         .parts = {{.text = "Explain how a printing press works in five detailed paragraphs."}}});
    input.options.enable_thinking = false;
    RequestOptions options;
    options.execution.requested_output_tokens = 128;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.adapter                 = "policy";
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return engine.submit(engine.prepare(std::move(input)), options);
}

} // namespace

int main() {
    const auto* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    const auto* trained = std::getenv("NINFER_QWEN4_35B_A3B_LORA_TRAINED");
    const auto* zero    = std::getenv("NINFER_QWEN4_35B_A3B_LORA_ZERO");
    if (!weights || !trained || !zero) { return 77; }
    const auto dir = fs::temp_directory_path() / ("ninfer-reload-" + std::to_string(getpid()));
    if (!fs::create_directory(dir)) { throw std::runtime_error("test directory exists"); }
    const auto path = dir / "policy.lora.ninfer";
    fs::copy_file(trained, path);
    fs::copy_file(zero, dir / "replacement.tmp");
    EngineOptions options;
    options.artifact_path                = weights;
    options.lora.directory               = dir;
    options.lora.slots                   = 1;
    options.use_cuda_graph               = true;
    options.max_concurrency              = 2;
    options.max_context                  = 8192;
    options.kv_capacity                  = KvCapacityPolicy::explicit_capacity(16384);
    options.kv_cache                     = KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.vision_mode                  = VisionMode::Off;
    options.continuation_cache.directory = dir / "cache";
    options.continuation_cache.tiers     = ContinuationCacheTiers::L1L2L3;
    std::vector<TokenId> after;
    std::string fingerprint;
    {
        Engine engine(options);
        const auto old = engine.load_summary().lora_adapters.at(0).fingerprint;
        // Publish A's prefix, but compare greedy tokens only between cold prefills. A cache
        // hit can change the prefill chunk boundaries and hence BF16 routing.
        (void)submit(engine, true).wait();
        const auto before = submit(engine, false).wait().generated_token_ids;
        // A text delta can arrive before slot telemetry or after decode ends. Observe the
        // worker's own boundary snapshot from the waiting thread instead.
        const auto initial_rounds = engine.runtime_stats().decode_rounds;
        auto running              = submit(engine, false);
        const auto during         = running.wait(
            nullptr, CancellationView([&] {
                if (fingerprint.empty() && engine.runtime_stats().decode_rounds > initial_rounds &&
                    engine.adapter_slot_states().at(0).pinned) {
                    fs::rename(dir / "replacement.tmp", path);
                    fingerprint = engine.reload_adapter("policy").fingerprint;
                }
                return false;
            }));
        if (fingerprint.empty()) { throw std::runtime_error("no in-flight adapter decode"); }
        if (fingerprint == old ||
            engine.load_summary().lora_adapters.at(0).fingerprint != fingerprint) {
            throw std::runtime_error("reload did not publish B");
        }
        if (during.generated_token_ids != before) {
            throw std::runtime_error("running request diverged from cold A");
        }
        const auto rounds = engine.runtime_stats().decode_rounds;
        const auto result = submit(engine, true).wait();
        if (result.reused_prompt_tokens) { throw std::runtime_error("B reused A's prefix"); }
        after = submit(engine, false).wait().generated_token_ids;
        if (after == before || after.size() != 128 ||
            engine.runtime_stats().decode_rounds <= rounds ||
            !engine.memory_summary().cuda_graph_observed_bytes) {
            throw std::runtime_error("expected a cold graph decode on new weights");
        }
    }
    {
        Engine fresh(options);
        if (fresh.load_summary().lora_adapters.at(0).fingerprint != fingerprint ||
            submit(fresh, false).wait().generated_token_ids != after) {
            throw std::runtime_error("reloaded output differs from a fresh engine on B");
        }
    }
    fs::remove_all(dir);
}
