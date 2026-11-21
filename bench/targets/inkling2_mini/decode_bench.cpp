// Inkling 2 Mini decode throughput over the public Engine: B concurrent requests, each a chat
// prompt of about P tokens of natural text (the repository's docs), decode G tokens with the
// model's stop tokens disabled. The steady-state window is the span in which every request is
// decoding (from the last first token to the first last token); the aggregate rate is the tokens
// published inside it divided by its length. Continuation cache and prefix reuse are off.

#include "ninfer/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::filesystem::path weights;
    std::uint32_t batch       = 1;
    std::uint32_t context     = 4096;
    std::uint32_t gen         = 256;
    std::uint32_t chunk       = 2048;
    ninfer::KvCacheStorage kv = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    bool graph                = true;
    bool greedy               = false;
    bool prefix_reuse         = false;
};

ninfer::KvCacheStorage parse_kv(const std::string& name) {
    if (name == "bf16") { return ninfer::KvCacheStorage::BFloat16; }
    if (name == "int8") { return ninfer::KvCacheStorage::Int8Group64; }
    if (name == "rk8v4") { return ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64; }
    if (name == "rk4v4") { return ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64; }
    if (name == "rk2v4-e8") { return ninfer::KvCacheStorage::RK2V4E8; }
    throw std::invalid_argument("unknown --kv-dtype " + name);
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value      = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " requires a value"); }
            return argv[++i];
        };
        if (arg == "--weights") {
            options.weights = value();
        } else if (arg == "-b" || arg == "--batch") {
            options.batch = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (arg == "-p" || arg == "--context") {
            options.context = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (arg == "-n" || arg == "--gen") {
            options.gen = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (arg == "--prefill-chunk") {
            options.chunk = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (arg == "--kv-dtype") {
            options.kv = parse_kv(value());
        } else if (arg == "--no-cuda-graph") {
            options.graph = false;
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--prefix-reuse") {
            options.prefix_reuse = true;
        } else {
            throw std::invalid_argument(
                "usage: " + std::string(argv[0]) +
                " --weights <inkling2_mini.ninfer> [-b B] [-p prompt_tokens] [-n gen_tokens]"
                " [--prefill-chunk N] [--kv-dtype bf16|int8|rk8v4|rk4v4|rk2v4-e8]"
                " [--no-cuda-graph] [--greedy] [--prefix-reuse]");
        }
    }
    if (options.weights.empty() || options.batch == 0 || options.gen < 2) {
        throw std::invalid_argument(
            "--weights, a nonzero batch and at least 2 tokens are required");
    }
    return options;
}

std::string corpus() {
    std::string text;
    std::vector<std::filesystem::path> files;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(std::string(NINFER_SOURCE_DIR) + "/docs")) {
        if (entry.path().extension() == ".md") { files.push_back(entry.path()); }
    }
    std::sort(files.begin(), files.end());
    for (const auto& file : files) {
        std::ifstream in(file);
        std::ostringstream body;
        body << in.rdbuf();
        text += body.str();
        text += "\n\n";
    }
    return text;
}

// Moves a byte index back to a UTF-8 character boundary.
std::size_t boundary(const std::string& text, std::size_t index) {
    while (index > 0 && index < text.size() &&
           (static_cast<unsigned char>(text[index]) & 0xC0U) == 0x80U) {
        --index;
    }
    return index;
}

// The longest corpus slice starting at `offset` whose prompt has at most `target` tokens.
ninfer::PromptInput prompt_for(const ninfer::Engine& engine, const std::string& text,
                               std::size_t offset, std::uint32_t target) {
    offset          = boundary(text, offset);
    const auto make = [&](std::size_t chars) {
        chars = boundary(text, offset + chars) - offset;
        ninfer::PromptInput input;
        ninfer::ChatMessage message;
        message.role = "user";
        message.parts.push_back(ninfer::MessagePart{.text = text.substr(offset, chars) +
                                                            "\n\nContinue this document."});
        input.messages.push_back(std::move(message));
        return input;
    };
    std::size_t lo = 0;
    std::size_t hi = std::min(text.size() - offset, static_cast<std::size_t>(target) * 8);
    while (lo < hi) {
        const std::size_t mid = (lo + hi + 1) / 2;
        if (engine.count_tokens(make(mid)) <= target) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return make(lo);
}

class StampSink final : public ninfer::OutputSink {
public:
    void publish(ninfer::OutputDelta) override { stamps.push_back(Clock::now()); }

    std::vector<Clock::time_point> stamps;
};

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        ninfer::EngineOptions engine_options;
        engine_options.artifact_path   = options.weights;
        engine_options.max_concurrency = options.batch;
        engine_options.max_context     = options.context + options.gen + 64;
        engine_options.kv_capacity =
            ninfer::KvCapacityPolicy::explicit_capacity(engine_options.max_context * options.batch);
        engine_options.prefill_chunk            = options.chunk;
        engine_options.kv_cache                 = options.kv;
        engine_options.use_cuda_graph           = options.graph;
        engine_options.repetition_guard.enabled = false;
        engine_options.continuation_cache.tiers = options.prefix_reuse
                                                      ? ninfer::ContinuationCacheTiers::L1
                                                      : ninfer::ContinuationCacheTiers::Off;
        engine_options.max_pending_requests     = std::max(16U, options.batch);
        ninfer::Engine engine(engine_options);

        const std::string text = corpus();
        std::vector<ninfer::GenerationHandle> handles;
        std::vector<std::uint32_t> prompt_tokens;
        for (std::uint32_t row = 0; row < options.batch; ++row) {
            const std::size_t offset = (text.size() / (options.batch + 1)) * row;
            ninfer::PreparedPrompt prompt =
                engine.prepare(prompt_for(engine, text, offset, options.context));
            prompt_tokens.push_back(prompt.summary().prompt_tokens);
            ninfer::RequestOptions request;
            request.execution.requested_output_tokens = options.gen;
            request.execution.allow_prefix_reuse      = options.prefix_reuse;
            request.stop.include_model_defaults       = false;
            if (options.greedy) { request.execution.sampling.temperature = 0.0F; }
            handles.push_back(engine.submit(std::move(prompt), std::move(request),
                                            Clock::now() + std::chrono::minutes(10), {}));
        }

        std::vector<StampSink> sinks(options.batch);
        std::vector<ninfer::GenerationResult> results(options.batch);
        std::vector<std::thread> waiters;
        for (std::uint32_t row = 0; row < options.batch; ++row) {
            waiters.emplace_back([&, row] { results[row] = handles[row].wait(&sinks[row]); });
        }
        for (auto& waiter : waiters) { waiter.join(); }

        Clock::time_point start = Clock::time_point::min();
        Clock::time_point end   = Clock::time_point::max();
        for (const auto& sink : sinks) {
            if (sink.stamps.size() < 2) {
                throw std::runtime_error("a request published too little");
            }
            start = std::max(start, sink.stamps.front());
            end   = std::min(end, sink.stamps.back());
        }
        std::size_t tokens = 0;
        for (const auto& sink : sinks) {
            tokens += static_cast<std::size_t>(
                std::count_if(sink.stamps.begin(), sink.stamps.end(),
                              [&](Clock::time_point t) { return t > start && t <= end; }));
        }
        const double window                = std::chrono::duration<double>(end - start).count();
        const ninfer::MemorySummary memory = engine.memory_summary();
        std::printf("batch=%u prompt_tokens=", options.batch);
        for (std::size_t row = 0; row < prompt_tokens.size(); ++row) {
            std::printf("%s%u", row == 0 ? "" : ",", prompt_tokens[row]);
        }
        std::printf(" gen=%u graph=%d greedy=%d prefix_reuse=%d\n", options.gen,
                    options.graph ? 1 : 0, options.greedy ? 1 : 0, options.prefix_reuse ? 1 : 0);
        std::printf("steady window %.3f s, %zu tokens: aggregate %.2f tok/s, per request %.2f "
                    "tok/s (%.3f ms/round)\n",
                    window, tokens, tokens / window, tokens / window / options.batch,
                    1000.0 * window * options.batch / static_cast<double>(tokens));
        for (std::uint32_t row = 0; row < options.batch; ++row) {
            const auto& result = results[row];
            std::printf("request %u: generated %zu, decode %.3f s (%.2f tok/s), prefill %.3f s\n",
                        row, result.generated_token_ids.size(), result.timings.decode_seconds,
                        (result.generated_token_ids.size() - 1) / result.timings.decode_seconds,
                        result.timings.prefill_seconds);
        }
        std::printf("cuda graph observed %.1f MiB of %.1f MiB allowance\n",
                    memory.cuda_graph_observed_bytes / 1048576.0,
                    memory.cuda_graph_allowance_bytes / 1048576.0);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
