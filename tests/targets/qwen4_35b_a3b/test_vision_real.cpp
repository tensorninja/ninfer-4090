// Qwen4-35B-A3B Vision through the public Engine on the real artifact.
//
//   on, dynamic   An image prompt names the square's colour. A text follow-up continues the
//                 retained lane past the image without running the tower, a different image runs
//                 it again, and after the lane is erased the follow-up restores from L2 at the
//                 same depth. A cold rerun repeats a cold answer exactly; the L1 and L2 answers'
//                 agreement with it is reported, not asserted. A one-frame video names the colour
//                 too. Dynamic (BF16 pool) also leases and returns the KV tail across consecutive
//                 cold images, refuses a cold image behind a full-pool prompt, and serves that
//                 conversation from its retained image turn without a lease.
//   auto          8 lanes x 262,144 rk4v4, with MTP off and with K = 2, resolves Vision on or
//                 dynamic and answers an image and a video.
//   memory        Prints the memory summary of on and dynamic at 1 and 8 lanes, MTP off and K = 2.
//
//   ninfer_qwen4_35b_a3b_vision_real_test [memory]
//
// NINFER_QWEN4_VIDEO optionally names an MP4 whose greedy description is printed.
// Needs NINFER_QWEN4_35B_A3B_WEIGHTS and about 22 GB of free device memory; skips otherwise.

#include "ninfer/engine.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

constexpr int kSkip = 77;
int failures        = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

const char* vision_mode_name(VisionMode mode) {
    switch (mode) {
    case VisionMode::Off:
        return "off";
    case VisionMode::On:
        return "on";
    case VisionMode::Dynamic:
        return "dynamic";
    case VisionMode::Auto:
        break;
    }
    return "auto";
}

double gib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

// A 640 x 480 PPM: a centred red or blue square on white.
std::vector<std::uint8_t> square(bool red) {
    constexpr int w = 640, h = 480;
    const std::string header = "P6\n640 480\n255\n";
    std::vector<std::uint8_t> bytes(header.begin(), header.end());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool inside = std::abs(x - w / 2) < 160 && std::abs(y - h / 2) < 160;
            bytes.push_back(!inside || red ? 255 : 0);
            bytes.push_back(!inside ? 255 : 0);
            bytes.push_back(!inside || !red ? 255 : 0);
        }
    }
    return bytes;
}

PromptInput ask(MediaKind kind, std::vector<std::uint8_t> bytes, std::string media_type,
                const std::string& question) {
    MessagePart media{.kind = MessagePartKind::Media};
    media.media.kind       = kind;
    media.media.bytes      = std::move(bytes);
    media.media.media_type = std::move(media_type);
    PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role = "user", .parts = {std::move(media), {.text = question}}});
    return input;
}

PromptInput colour(bool red, MediaKind kind = MediaKind::Image) {
    return ask(kind, square(red), "image/x-portable-pixmap",
               "What color is the square? Answer with a single color word.");
}

// The first turn, the model's answer, then a text-only follow-up question.
PromptInput follow_up(PromptInput first, const std::string& answer, const std::string& question) {
    first.messages.push_back({.role = "assistant", .parts = {{.text = answer}}});
    first.messages.push_back({.role = "user", .parts = {{.text = question}}});
    return first;
}

RequestOptions greedy(std::uint32_t outputs, bool reuse,
                      std::optional<std::string> session = std::nullopt) {
    RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.routing_hint            = std::move(session);
    options.stop.include_model_defaults       = true;
    return options;
}

bool names(const GenerationResult& result, bool red) {
    std::string text = result.content;
    std::ranges::transform(text, text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text.find(red ? "red" : "blue") != std::string::npos;
}

std::string describe(const GenerationResult& result) {
    return "'" + result.content + "', " + std::to_string(result.prompt.prompt_tokens) +
           " prompt tokens, reused " + std::to_string(result.reused_prompt_tokens) + ", source " +
           std::string(continuation_source_name(result.continuation.source)) + ", tower " +
           std::to_string(result.timings.vision_seconds * 1e3) + " ms";
}

std::size_t agreement(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    std::size_t n = 0;
    while (n < std::min(a.size(), b.size()) && a[n] == b[n]) { ++n; }
    return n;
}

void print_memory(const Engine& engine) {
    const LoadSummary load     = engine.load_summary();
    const MemorySummary memory = engine.memory_summary();
    std::cout << "  vision " << vision_mode_name(load.vision_mode) << " ("
              << load.vision_mode_reason << "); weights " << gib(memory.weights.capacity_bytes)
              << " GiB, sequence " << gib(memory.sequence.capacity_bytes) << " GiB, workspace "
              << gib(memory.workspace.capacity_bytes) << " GiB, transient "
              << gib(memory.request_transient.capacity_bytes) << " GiB, KV " << memory.kv_capacity
              << " tokens (" << memory.kv_capacity_page_groups << " groups), available after "
              << "startup " << gib(memory.available_after_startup_bytes) << " GiB\n";
}

void optional_video(Engine& engine) {
    const char* path = std::getenv("NINFER_QWEN4_VIDEO");
    if (path == nullptr || *path == '\0') { return; }
    std::ifstream file(path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    const auto result =
        engine.generate(engine.prepare(ask(MediaKind::Video, std::move(bytes), "video/mp4",
                                           "Describe this video in two sentences.")),
                        greedy(96, false));
    std::cout << "  video " << path << ": " << describe(result) << '\n';
}

void placement(const char* weights, VisionMode mode) {
    std::cout << (mode == VisionMode::On ? "on" : "dynamic") << '\n';
    EngineOptions options;
    options.artifact_path = weights;
    // The dynamic lease (BF16 encoder weights and scratch) borrows the pool's tail pages, so its
    // pool is a BF16 one that holds the lease beside an image prompt.
    options.max_context              = mode == VisionMode::Dynamic ? 131072 : 16384;
    options.kv_capacity              = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.max_concurrency          = 1;
    options.kv_cache                 = mode == VisionMode::Dynamic ? KvCacheStorage::BFloat16
                                                                   : KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.vision_mode              = mode;
    options.prefill_chunk            = 128; // the image's placeholder rows cross chunk boundaries
    options.continuation_cache.tiers = ContinuationCacheTiers::L1L2;
    options.continuation_cache.l2_capacity_mib = 4096;
    options.continuation_cache.l1_capacity_mib = 4096;
    Engine engine(options);
    print_memory(engine);
    expect(engine.load_summary().vision_mode == mode, "the explicit Vision mode was not honored");
    const std::string session  = std::string("vision-") + vision_mode_name(mode);
    const std::string question = "Is the square smaller than the whole image? Answer yes or no.";

    // A cold image turn, then a follow-up that continues its retained lane past the image.
    auto prepared = engine.prepare(colour(true));
    expect(prepared.summary().has_media &&
               prepared.summary().prompt_tokens == engine.count_tokens(colour(true)),
           "wrong media prompt count");
    const GenerationResult first = engine.generate(std::move(prepared), greedy(16, true, session));
    std::cout << "  red cold: " << describe(first) << '\n';
    expect(names(first, true) && first.timings.vision_seconds > 0.0, "red cold: wrong answer");
    const PromptInput next = follow_up(colour(true), first.content, question);
    const GenerationResult resident =
        engine.generate(engine.prepare(next), greedy(16, true, session));
    std::cout << "  follow-up (L1): " << describe(resident) << '\n';
    expect(resident.timings.vision_seconds == 0.0 &&
               resident.reused_prompt_tokens >= first.prompt.prompt_tokens,
           "the follow-up did not continue the retained lane past its image");

    // A different image runs the tower; after erasing, the session restores from L2.
    const GenerationResult blue = engine.generate(engine.prepare(colour(false)), greedy(16, true));
    std::cout << "  blue cold: " << describe(blue) << '\n';
    expect(names(blue, false) && blue.timings.vision_seconds > 0.0, "blue cold: wrong answer");
    (void)engine.erase_slot(0);
    const GenerationResult l2 = engine.generate(engine.prepare(next), greedy(16, true, session));
    std::cout << "  follow-up after erase (L2): " << describe(l2) << '\n';
    expect(l2.continuation.source == ContinuationSource::L2 && l2.timings.vision_seconds == 0.0 &&
               l2.reused_prompt_tokens == resident.reused_prompt_tokens,
           "the image session did not restore from L2 at its depth");

    // Restored turns reproduce the input semantics of a cold prefill, not its arithmetic: their
    // agreement with the cold answer is reported beside the cold-vs-cold floor (exact).
    (void)engine.erase_slot(0);
    const GenerationResult cold  = engine.generate(engine.prepare(next), greedy(16, false));
    const GenerationResult again = engine.generate(engine.prepare(next), greedy(16, false));
    std::cout << "  cold follow-up: " << describe(cold) << "; agreement with cold: cold rerun "
              << agreement(again.generated_token_ids, cold.generated_token_ids) << ", L1 "
              << agreement(resident.generated_token_ids, cold.generated_token_ids) << ", L2 "
              << agreement(l2.generated_token_ids, cold.generated_token_ids) << " of "
              << cold.generated_token_ids.size() << '\n';
    expect(again.generated_token_ids == cold.generated_token_ids,
           "a cold image prefill is not reproducible");

    for (const bool red : {true, false}) {
        const auto video =
            engine.generate(engine.prepare(colour(red, MediaKind::Video)), greedy(16, false));
        std::cout << "  one-frame video (" << (red ? "red" : "blue") << "): " << describe(video)
                  << '\n';
        expect(names(video, red) && video.timings.vision_seconds > 0.0,
               "the one-frame video did not name its colour");
    }
    optional_video(engine);
    if (mode != VisionMode::Dynamic) { return; }

    // Consecutive cold images each lease the KV tail and return it.
    for (int i = 0; i < 4; ++i) {
        const bool red   = i % 2 == 0;
        const auto image = engine.generate(engine.prepare(colour(red)), greedy(8, false));
        expect(names(image, red) && image.timings.vision_seconds > 0.0,
               "a repeated cold lease answered wrongly");
    }
    std::cout << "  4 consecutive cold leases answered\n";

    // The image stays in the transcript; text after it fills the pool to its last page. Cold, the
    // lease and the prompt cannot both fit. Continuing the cached image turn needs no lease.
    auto full        = follow_up(colour(true), first.content, "Read:");
    auto& suffix     = full.messages.back().parts.front().text;
    const auto words = options.max_context - engine.count_tokens(full) - 8;
    for (std::size_t i = 0; i < words; ++i) { suffix += " cat"; }
    const auto count = engine.count_tokens(full);
    expect(count > options.max_context - 64 && count <= options.max_context,
           "the pressure fixture did not reach the last KV page");
    try {
        (void)engine.generate(engine.prepare(full), greedy(1, false));
        expect(false, "a cold image and a full-pool prompt were both admitted");
    } catch (const RequestError& error) {
        std::cout << "  cold full-pool image turn refused: " << error.what() << '\n';
        expect(error.kind() == RequestErrorKind::ContextLengthExceeded, "wrong cold lease error");
    }
    const std::string pressure = session + "-pressure";
    (void)engine.generate(engine.prepare(colour(true)), greedy(16, true, pressure));
    const auto result = engine.generate(engine.prepare(full), greedy(1, true, pressure));
    std::cout << "  full-pool turn (L1): " << describe(result) << '\n';
    expect(result.timings.vision_seconds == 0.0 &&
               result.reused_prompt_tokens >= first.prompt.prompt_tokens,
           "a cached image was charged a lease under tail pressure");
}

void automatic(const char* weights, std::uint32_t drafts) {
    std::cout << "auto, 8 x 262144 rk4v4, MTP K=" << drafts << '\n';
    EngineOptions options;
    options.artifact_path   = weights;
    options.max_context     = 262144;
    options.kv_capacity     = KvCapacityPolicy::automatic();
    options.max_concurrency = 8;
    options.kv_cache        = KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    if (drafts != 0) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = drafts;
    }
    Engine engine(options);
    print_memory(engine);
    expect(engine.load_summary().vision_mode != VisionMode::Off,
           "automatic Vision resolved off on a Vision artifact");
    for (const MediaKind kind : {MediaKind::Image, MediaKind::Video}) {
        const auto result = engine.generate(engine.prepare(colour(true, kind)), greedy(16, false));
        std::cout << "  " << (kind == MediaKind::Image ? "image" : "video") << ": "
                  << describe(result) << '\n';
        expect(names(result, true), "automatic Vision answered the wrong colour");
    }
}

void memory_table(const char* weights) {
    for (const VisionMode mode : {VisionMode::On, VisionMode::Dynamic}) {
        for (const std::uint32_t lanes : {1U, 8U}) {
            for (const std::uint32_t drafts : {0U, 2U}) {
                std::cout << vision_mode_name(mode) << ", " << lanes
                          << " x 262144 rk4v4, K=" << drafts << '\n';
                EngineOptions options;
                options.artifact_path   = weights;
                options.max_context     = 262144;
                options.kv_capacity     = KvCapacityPolicy::automatic();
                options.max_concurrency = lanes;
                options.kv_cache        = KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
                options.vision_mode     = mode;
                if (drafts != 0) {
                    options.speculative.backend      = SpeculativeBackend::Mtp;
                    options.speculative.draft_tokens = drafts;
                }
                try {
                    const Engine engine(options);
                    print_memory(engine);
                } catch (const std::exception& error) {
                    std::cout << "  does not start: " << error.what() << '\n';
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        if (argc == 2 && std::string(argv[1]) == "memory") {
            memory_table(weights);
            return 0;
        }
        placement(weights, VisionMode::On);
        placement(weights, VisionMode::Dynamic);
        automatic(weights, 0);
        automatic(weights, 2);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
