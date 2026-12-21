#pragma once

// Suspend/resume checks shared by the real-artifact suspend tests of every family that serves an
// in-process trainer: suspend returns every execution allocation and keeps the weight addresses,
// admission closes and waits, resume rebuilds the adapter slot and the graphs it captures on
// demand replay the same rounds (cold greedy, seeded and adapter tokens and the greedy run's log
// probabilities are bitwise unchanged), and a reload while suspended applies at once, so a
// submission already waiting on that adapter runs the new file. The test links with
// LINKER:--wrap=cudaGraphLaunch and includes this header from its one translation unit, which
// counts graph replays.

#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::test::suspend {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

inline std::atomic<unsigned> launches;
// EngineOptions::suspended_admission_timeout_ms of the tested Engine.
constexpr auto kAdmissionWait = 4000ms;

inline void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

inline void cuda(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }

inline std::size_t free_bytes() {
    std::size_t available, total;
    cuda(cudaMemGetInfo(&available, &total));
    return available;
}

inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void unavailable(auto call) {
    try {
        call();
    } catch (const RequestError& error) {
        if (error.kind() == RequestErrorKind::Unavailable) { return; }
        throw;
    }
    throw std::runtime_error("admission is open");
}

struct Run {
    float temperature = 0;
    bool adapter      = false; // the pool adapter "policy"
    bool reuse        = false;
    bool logprobs     = false; // score every token with 5 alternatives
};

struct Case {
    // A fixed text prompt for 32 output tokens with seed 713.
    std::function<GenerationHandle(Engine&, Run)> submit;
    // Graph launches a cold run must at least replay.
    std::function<unsigned(const GenerationResult&)> min_launches;
    // Optional cold request run before the cycles and after every resume, whose tokens must not
    // change (Muse: a dynamic Vision image).
    std::function<std::vector<TokenId>(Engine&)> after_resume;
};

inline std::string fingerprint(const Engine& engine) {
    for (const auto& adapter : engine.load_summary().lora_adapters) {
        if (adapter.name == "policy") { return adapter.fingerprint; }
    }
    throw std::runtime_error("no policy adapter");
}

struct Outputs {
    std::vector<TokenId> greedy, sampled, adapted;
    // The bit patterns of the greedy run's scores: each token's log probability, then each
    // published entry's alternatives as (id, log probability).
    std::vector<std::uint32_t> scores;
};

inline GenerationResult cold_result(Engine& engine, const Case& c, Run run) {
    launches    = 0;
    auto result = c.submit(engine, run).wait();
    check(!result.reused_prompt_tokens && result.generated_token_ids.size() == 32,
          "not a cold run");
    check(launches >= c.min_launches(result), "decode did not replay graphs");
    return result;
}

inline std::vector<TokenId> cold(Engine& engine, const Case& c, Run run = {}) {
    return cold_result(engine, c, run).generated_token_ids;
}

inline std::vector<std::uint32_t> scores(Engine& engine, const Case& c) {
    const auto result = cold_result(engine, c, {.logprobs = true});
    check(result.generated_token_logprobs.size() == 32 && !result.logprobs.empty(),
          "the greedy run was not scored");
    std::vector<std::uint32_t> bits;
    for (const float score : result.generated_token_logprobs) {
        bits.push_back(std::bit_cast<std::uint32_t>(score));
    }
    for (const auto& entry : result.logprobs) {
        for (const auto& top : entry.top) {
            bits.push_back(static_cast<std::uint32_t>(top.id));
            bits.push_back(std::bit_cast<std::uint32_t>(top.logprob));
        }
    }
    return bits;
}

// A submission made while suspended waits as demand and runs once the owner resumes; runtime
// queries answer meanwhile. A wait nobody answers, or one the owner cancels, fails Unavailable.
inline void admission_wait(Engine& engine, const Case& c, const std::vector<TokenId>& greedy) {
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
            waited = c.submit(engine, {}).wait().generated_token_ids;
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
    unavailable([&] { c.submit(engine, {}); });
    check(Clock::now() - expired >= kAdmissionWait - 50ms, "submission did not wait");
    check(engine.demand() == 0, "an expired waiter still counts as demand");

    std::thread cancelled([&] {
        try {
            unavailable([&] { c.submit(engine, {}); });
        } catch (...) { failure = std::current_exception(); }
    });
    check(engine.wait_demand(2000ms), "a waiting submission raised no demand");
    engine.cancel_admission_waits();
    cancelled.join();
    if (failure) { std::rethrow_exception(failure); }
    engine.resume();
    check(c.submit(engine, {}).wait().generated_token_ids == greedy,
          "output changed after the waits");
}

// The owner replaces policy.lora.ninfer in `pool` with `alternate` and reloads it while suspended,
// with a submission on that adapter already waiting: the reload applies at once (it neither waits
// for resume nor counts as demand), empties the one slot, and the waiter stages and runs the new
// file after resume. Reloading the original bytes back restores the original output.
inline void reload_while_suspended(Engine& engine, const Case& c, const Outputs& out,
                                   const std::filesystem::path& pool,
                                   const std::filesystem::path& alternate) {
    namespace fs        = std::filesystem;
    const auto policy   = pool / "policy.lora.ninfer";
    const auto original = pool / "policy.original";
    fs::copy_file(policy, original, fs::copy_options::overwrite_existing);
    const auto replace = [&](const fs::path& source) {
        fs::copy_file(source, pool / "policy.tmp", fs::copy_options::overwrite_existing);
        fs::rename(pool / "policy.tmp", policy);
    };
    const std::string before = fingerprint(engine);
    const auto stages        = engine.runtime_stats().lora_stages;

    engine.suspend();
    std::vector<TokenId> waited;
    std::exception_ptr failure;
    std::thread waiter([&] {
        try {
            waited = c.submit(engine, {.adapter = true}).wait().generated_token_ids;
        } catch (...) { failure = std::current_exception(); }
    });
    check(engine.wait_demand(2000ms), "the waiting submission raised no demand");
    replace(alternate);
    const auto start      = Clock::now();
    const auto info       = engine.reload_adapter("policy");
    const double reloaded = seconds(start);
    std::cout << "suspended reload=" << reloaded << std::endl;
    check(engine.suspended() && engine.demand() == 1, "the reload waited for resume");
    check(info.fingerprint != before && fingerprint(engine) == info.fingerprint,
          "the reload did not publish the new fingerprint");
    check(engine.adapter_slot_states().at(0).adapter.empty(),
          "the replaced slot still names policy");
    engine.resume();
    waiter.join();
    if (failure) { std::rethrow_exception(failure); }
    check(waited.size() == 32 && waited != out.adapted, "the waiter ran the previous adapter");
    check(engine.runtime_stats().lora_stages == stages + 1, "the new file was not staged once");
    check(engine.adapter_slot_states().at(0).adapter == "policy", "policy is not resident");
    check(cold(engine, c, {.adapter = true}) == waited, "the reloaded output is not reproducible");

    engine.suspend();
    replace(original);
    check(engine.reload_adapter("policy").fingerprint == before,
          "original fingerprint not restored");
    engine.resume();
    // The reload emptied the slot, so the next request stages the file: one changed on disk
    // without a reload, or one that cannot be read, fails that request alone.
    const auto adapter_unavailable = [&](const char* what) {
        try {
            c.submit(engine, {.adapter = true}).wait();
        } catch (const RequestError& error) {
            check(error.kind() == RequestErrorKind::AdapterUnavailable, what);
            std::cout << "adapter unavailable: " << error.what() << std::endl;
            return;
        }
        throw std::runtime_error(what);
    };
    replace(alternate);
    adapter_unavailable("a file changed without a reload was staged");
    fs::remove(policy);
    adapter_unavailable("a missing file was staged");
    replace(original);
    check(cold(engine, c, {.adapter = true}) == out.adapted, "original adapter output changed");
    check(cold(engine, c) == out.greedy, "base output changed by the reloads");
    fs::remove(original);
}

// An embedding request on the pool's adapter "embedding" waits while the Engine is suspended. Its
// width and instruction come from the adapter's startup metadata, so a reload that changes the
// metadata (`reframed`: another default instruction and Matryoshka widths) is refused with
// ProfileMismatch at once and leaves the waiter alone; a reload with the same metadata
// (`retrained`: another head) applies at once, and the waiter runs it after resume. `pool` holds
// embedding.lora.ninfer; the original bytes are restored before returning.
inline void embedding_reload_while_suspended(Engine& engine, const std::filesystem::path& pool,
                                             const std::filesystem::path& reframed,
                                             const std::filesystem::path& retrained) {
    namespace fs        = std::filesystem;
    const auto file     = pool / "embedding.lora.ninfer";
    const auto original = pool / "embedding.original";
    const auto replace  = [&](const fs::path& source) {
        fs::copy_file(source, pool / "embedding.tmp", fs::copy_options::overwrite_existing);
        fs::rename(pool / "embedding.tmp", file);
    };
    const auto embed = [&] {
        EmbeddingInput input{.items = {{.parts = {{.text = "A printing press presses inked type "
                                                           "onto paper."}}}}};
        return engine.submit_embedding(engine.prepare_embedding(std::move(input)),
                                       {.adapter = "embedding"});
    };
    fs::copy_file(file, original, fs::copy_options::overwrite_existing);
    const auto before = embed().wait();
    check(before.embeddings.size() == 1 && before.embeddings[0].size() == before.dimensions,
          "embedding before the reload");

    engine.suspend();
    EmbeddingResult waited;
    std::exception_ptr failure;
    std::thread waiter([&] {
        try {
            waited = embed().wait();
        } catch (...) { failure = std::current_exception(); }
    });
    check(engine.wait_demand(2000ms), "the waiting embedding raised no demand");
    replace(reframed);
    bool refused = false;
    try {
        (void)engine.reload_adapter("embedding");
    } catch (const AdapterReloadError& error) {
        std::cout << "reframed reload: " << error.what() << std::endl;
        refused = error.reason() == AdapterReloadFailure::ProfileMismatch;
    }
    check(refused && engine.suspended() && engine.demand() == 1,
          "a reload that changes embedding metadata was not refused at once");
    replace(retrained);
    (void)engine.reload_adapter("embedding");
    check(engine.suspended() && engine.demand() == 1, "the embedding reload waited for resume");
    engine.resume();
    waiter.join();
    if (failure) { std::rethrow_exception(failure); }
    check(waited.dimensions == before.dimensions && waited.embeddings.size() == 1 &&
              waited.embeddings != before.embeddings,
          "the waiting embedding did not run the reloaded adapter at its startup width");
    check(embed().wait().embeddings == waited.embeddings,
          "the waiting embedding differs from a fresh one");

    replace(original);
    (void)engine.reload_adapter("embedding");
    check(embed().wait().embeddings == before.embeddings, "original embedding not restored");
    fs::remove(original);
}

// Four suspend/resume cycles (the second with queued work, the first with a failed resume for
// lack of memory), then the admission waits and the reload while suspended. `pool` is the
// Engine's adapter directory holding policy.lora.ninfer; `alternate` is another adapter of the
// same kind and profile.
inline Outputs exercise(Engine& engine, const Case& c, const std::filesystem::path& pool,
                        const std::filesystem::path& alternate) {
    Outputs out{.greedy  = cold(engine, c),
                .sampled = cold(engine, c, {.temperature = 0.8F}),
                .adapted = cold(engine, c, {.adapter = true}),
                .scores  = scores(engine, c)};
    check(out.adapted != out.greedy && out.sampled != out.greedy,
          "prompt did not exercise adapter and sampling");
    std::vector<TokenId> extra;
    if (c.after_resume) { extra = c.after_resume(engine); }
    const auto stages = engine.runtime_stats().lora_stages;
    const auto memory = engine.memory_summary();
    const auto arenas = memory.sequence.capacity_bytes + memory.workspace.capacity_bytes;
    // The first capture also loads kernel modules lazily, which stay resident; graph memory is
    // held to what the Program observed when it was suspended: the reservation it still held and
    // what its captures took.
    std::size_t graphs = 0;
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
            for (int i = 0; i < 4; ++i) { busy.push_back(c.submit(engine, {.reuse = true})); }
        }
        const auto before = free_bytes();
        auto start        = Clock::now();
        engine.suspend();
        const auto suspended = seconds(start);
        const auto available = free_bytes();
        if (cycle != 0) { graphs = engine.memory_summary().cuda_graph_observed_bytes; }
        std::cout << "cycle=" << cycle << " suspend=" << suspended << " free=" << available
                  << " freed=" << available - before << " graphs=" << graphs << std::endl;
        engine.suspend();
        verify_weights();
        unavailable([&] { c.submit(engine, {}); });
        // The same bytes: applies at once and keeps the slot occupant (no restage below).
        check(engine.reload_adapter("policy").fingerprint == fingerprint(engine),
              "identical reload changed the fingerprint");
        check(available >= before + arenas + graphs, "execution allocations not returned");
        if (!cycle) {
            baseline = available;
            void* allocation;
            cuda(cudaMalloc(&allocation, arenas));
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
            unavailable([&] { c.submit(engine, {}); });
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
        if (c.after_resume) { check(c.after_resume(engine) == extra, "resumed output changed"); }
        check(cold(engine, c) == out.greedy, "greedy output changed");
        check(scores(engine, c) == out.scores, "greedy log probabilities changed");
        check(cold(engine, c, {.temperature = 0.8F}) == out.sampled, "seeded output changed");
        check(cold(engine, c, {.adapter = true}) == out.adapted, "adapter output changed");
        check(engine.runtime_stats().lora_stages == stages, "adapter was restaged");
    }
    admission_wait(engine, c, out.greedy);
    reload_while_suspended(engine, c, out, pool, alternate);
    return out;
}

} // namespace ninfer::test::suspend

extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);

extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    ++ninfer::test::suspend::launches;
    return __real_cudaGraphLaunch(graph, stream);
}
