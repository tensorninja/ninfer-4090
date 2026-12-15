#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace ninfer;
namespace fs = std::filesystem;
using Clock  = std::chrono::steady_clock;
std::atomic<unsigned> launches;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

void cuda(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }

std::size_t free_bytes() {
    std::size_t available, total;
    cuda(cudaMemGetInfo(&available, &total));
    return available;
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

GenerationHandle submit(Engine& engine, float temperature = 0, bool adapter = false,
                        bool reuse = false) {
    PromptInput input;
    input.messages.push_back(
        {.role  = "user",
         .parts = {{.text = "Explain how a printing press works in five detailed paragraphs."}}});
    input.options.enable_thinking = false;
    RequestOptions options;
    options.execution.requested_output_tokens = 32;
    options.execution.sampling.temperature    = temperature;
    options.execution.sampling.seed           = 713;
    options.execution.allow_prefix_reuse      = reuse;
    if (adapter) { options.execution.adapter = "policy"; }
    options.stop.include_model_defaults = false;
    return engine.submit(engine.prepare(std::move(input)), options);
}

auto cold(Engine& engine, float temperature = 0, bool adapter = false) {
    launches    = 0;
    auto result = submit(engine, temperature, adapter).wait();
    check(!result.reused_prompt_tokens && result.generated_token_ids.size() == 32,
          "not a cold run");
    check(launches >= 31, "decode did not replay graphs");
    return result.generated_token_ids;
}

void unavailable(auto call) {
    try {
        call();
    } catch (const RequestError& error) {
        if (error.kind() == RequestErrorKind::Unavailable) { return; }
        throw;
    }
    throw std::runtime_error("admission is open");
}

void exercise(Engine& engine) {
    const auto greedy  = cold(engine);
    const auto sampled = cold(engine, 0.8F);
    const auto adapted = cold(engine, 0, true);
    check(adapted != greedy && sampled != greedy, "prompt did not exercise adapter and sampling");
    const auto stages   = engine.runtime_stats().lora_stages;
    const auto memory   = engine.memory_summary();
    const auto arenas   = memory.sequence.capacity_bytes + memory.workspace.capacity_bytes;
    const auto expected = arenas + memory.cuda_graph_observed_bytes;
    std::cout << "arenas=" << arenas << " graphs=" << memory.cuda_graph_observed_bytes << std::endl;
    std::vector<const std::byte*> bases;
    for (const auto& weight : engine.weight_table()) { bases.push_back(weight.base); }
    const auto verify_weights = [&] {
        const auto weights = engine.weight_table();
        check(!weights.empty() && std::ranges::equal(weights, bases, {}, &WeightObject::base),
              "weight pointer changed");
    };
    std::size_t baseline = 0;
    for (int cycle = 0; cycle < 4; ++cycle) {
        std::vector<GenerationHandle> busy;
        if (cycle == 1) {
            for (int i = 0; i < 4; ++i) { busy.push_back(submit(engine, 0, false, true)); }
        }
        const auto before = free_bytes();
        auto start        = Clock::now();
        engine.suspend();
        const auto suspended = seconds(start);
        const auto available = free_bytes();
        std::cout << "cycle=" << cycle << " suspend=" << suspended << " free=" << available
                  << " freed=" << available - before << std::endl;
        engine.suspend();
        verify_weights();
        unavailable([&] { submit(engine); });
        unavailable([&] { (void)engine.reload_adapter("policy"); });
        if (!cycle) {
            baseline = available;
            check(available >= before + expected, "execution allocations not returned");
            void* allocation;
            cuda(cudaMalloc(&allocation, expected));
            cuda(cudaFree(allocation));
            // Leave room for the persistent arena but not the workspace.
            cuda(cudaMalloc(&allocation, available - arenas + memory.workspace.capacity_bytes / 2));
            bool failed = false;
            try {
                engine.resume();
            } catch (const std::runtime_error& error) {
                std::cout << "resume failure: " << error.what() << std::endl;
                failed = true;
            }
            cuda(cudaFree(allocation));
            check(failed, "expected resume OOM");
            unavailable([&] { submit(engine); });
        }
        check(free_bytes() + (2U << 20) >= baseline, "device memory grew across cycles");
        start = Clock::now();
        engine.resume();
        std::cout << "resume=" << seconds(start) << std::endl;
        std::cout << "graphs=" << engine.memory_summary().cuda_graph_observed_bytes << std::endl;
        engine.resume();
        verify_weights();
        for (auto& handle : busy) {
            check(handle.wait().generated_token_ids.size() == 32, "lost queued work");
        }
        for (const auto& slot : engine.slot_states()) { check(!slot.retained, "retained L1"); }
        check(engine.adapter_slot_states().at(0).adapter == "policy", "lost slot occupant");
        check(cold(engine) == greedy, "greedy output changed");
        check(cold(engine, 0.8F) == sampled, "seeded output changed");
        check(cold(engine, 0, true) == adapted, "adapter output changed");
        check(engine.runtime_stats().lora_stages == stages, "adapter was restaged");
    }
}
} // namespace

extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);

extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    ++launches;
    return __real_cudaGraphLaunch(graph, stream);
}

int main() {
    const auto* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    const auto* trained = std::getenv("NINFER_QWEN4_35B_A3B_LORA_TRAINED");
    if (!weights || !trained) { return 77; }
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
    if (const auto* cache = std::getenv("NINFER_CONTINUATION_CACHE_DIR")) {
        options.continuation_cache.directory = cache;
    }
    Engine engine(options);
    exercise(engine);
    fs::remove_all(dir);
}
