#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <exception>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {
using namespace ninfer;
namespace fs = std::filesystem;
using Clock  = std::chrono::steady_clock;
using namespace std::chrono_literals;
std::atomic<unsigned> launches;
constexpr auto kAdmissionWait = 4000ms;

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

// The routed experts' host copies match their device bytes, suspend(true) frees them, and resume
// restores them at the same addresses with unchanged outputs.
void release_weights(Engine& engine, const std::vector<TokenId>& greedy,
                     const std::vector<TokenId>& sampled, const std::vector<TokenId>& adapted) {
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
            unavailable([&] { submit(engine); });
        }
        start = Clock::now();
        engine.resume();
        std::cout << "release resume=" << seconds(start) << std::endl;
        check(cold(engine) == greedy, "greedy output changed after release");
        check(cold(engine, 0.8F) == sampled, "seeded output changed after release");
        check(cold(engine, 0, true) == adapted, "adapter output changed after release");
    }
}

// A submission made while suspended waits as demand and runs once the owner resumes; runtime
// queries answer meanwhile. A wait nobody answers, or one the owner cancels, fails Unavailable.
void admission_wait(Engine& engine, const std::vector<TokenId>& greedy) {
    engine.suspend();
    check(engine.suspended() && engine.activity().state == EngineState::Suspended, "not suspended");
    check(engine.demand() == 0 && !engine.wait_demand(50ms), "demand without a waiter");
    check(engine.runtime_stats().running_requests == 0, "suspended stats report running work");
    for (const auto& slot : engine.slot_states()) {
        check(!slot.processing && !slot.retained, "suspended lane is occupied");
    }
    check(!engine.adapter_slot_states().empty(), "suspended bank lost its slots");

    std::vector<TokenId> waited;
    std::exception_ptr failure;
    std::thread waiter([&] {
        try {
            waited = submit(engine).wait().generated_token_ids;
        } catch (...) { failure = std::current_exception(); }
    });
    check(engine.wait_demand(2000ms), "the waiting submission raised no demand");
    const auto pending = engine.activity();
    check(engine.demand() == 1 && pending.pending == 1 && pending.in_flight == 0,
          "demand does not count the waiter");
    const auto start = Clock::now();
    engine.resume();
    waiter.join();
    std::cout << "waited submission resumed+finished=" << seconds(start) << std::endl;
    if (failure) { std::rethrow_exception(failure); }
    check(waited == greedy, "the waiting submission's output changed");
    const auto served = engine.activity();
    check(served.state == EngineState::Serving && engine.demand() == 0 && served.in_flight == 0 &&
              served.seconds_since_last_finish && *served.seconds_since_last_finish < 5.0,
          "activity after the waiter finished");

    engine.suspend();
    const auto expired = Clock::now();
    unavailable([&] { submit(engine); });
    check(Clock::now() - expired >= kAdmissionWait - 50ms, "submission did not wait");
    check(engine.demand() == 0, "an expired waiter still counts as demand");

    std::thread cancelled([&] {
        try {
            unavailable([&] { (void)engine.reload_adapter("policy"); });
        } catch (...) { failure = std::current_exception(); }
    });
    check(engine.wait_demand(2000ms), "a waiting reload raised no demand");
    engine.cancel_admission_waits();
    cancelled.join();
    if (failure) { std::rethrow_exception(failure); }
    engine.resume();
    check(submit(engine).wait().generated_token_ids == greedy, "output changed after the waits");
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
    admission_wait(engine, greedy);
    release_weights(engine, greedy, sampled, adapted);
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
    options.releasable_weights       = true;
    options.suspended_admission_timeout_ms = static_cast<std::uint32_t>(kAdmissionWait.count());
    if (const auto* cache = std::getenv("NINFER_CONTINUATION_CACHE_DIR")) {
        options.continuation_cache.directory = cache;
    }
    Engine engine(options);
    exercise(engine);
    fs::remove_all(dir);
}
