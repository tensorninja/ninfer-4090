// Reproduce the Vision capacity table without running prefill. One invocation owns the GPU
// for one placement: sample free bytes after real materialization, then use the production curve.
#include "product/vision_options.h"
#include "artifact/materializer.h"
#include <ninfer/engine.h>
#include "runtime/engine/kv_capacity.h"
#if VISION_TEST_INKLING
#    include <ninfer/targets/inkling2_mini/package.h>
#endif
#if VISION_TEST_QWEN
#    include <ninfer/targets/qwen3_8_27b/package.h>
#endif
#include <iostream>

using namespace ninfer;

template <class Package>
void measure(artifact::Reader& reader, EngineOptions options, DeviceContext& device) {
    options.kv_capacity = KvCapacityPolicy::automatic(Package::automatic_kv_headroom_bytes);
    auto profile        = Package::resolve_weights(reader.identity());
    artifact::Binder binder(reader);
    auto plan    = Package::plan_load(binder, options, profile);
    auto weights = artifact::materialize(reader, plan.materialization(), device);
    device.synchronize();
    std::size_t free, total;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    for (unsigned lanes : {1U, 3U}) {
        options.max_concurrency = lanes;
        for (auto codec :
             {KvCacheStorage::BFloat16, KvCacheStorage::RotatedInt4KeyInt4ValueGroup64}) {
            options.kv_cache = codec;
            unsigned lo = 0, hi = 262144 / 64;
            while (lo < hi) {
                const auto pages    = (lo + hi + 1) / 2;
                options.max_context = pages * 64;
                auto planner        = Package::make_sequence_planner(device, options, profile);
                auto& curve         = planner.capacity_curve();
                if (curve.reservation_bytes(pages * lanes) + Package::automatic_kv_headroom_bytes <=
                    free) {
                    lo = pages;
                } else {
                    hi = pages - 1;
                }
            }
            if (lo) {
                options.max_context = lo * 64;
                auto planner        = Package::make_sequence_planner(device, options, profile);
                auto resolution     = runtime::resolve_kv_capacity(options.kv_capacity,
                                                                   planner.capacity_curve(), free);
                std::cout << (codec == KvCacheStorage::BFloat16 ? "bf16" : "rk4v4")
                          << " B=" << lanes << " max-context=" << lo * 64
                          << " kv-auto=" << resolution.resolved_tokens << '\n';
            }
        }
    }
}

// One process, no continuation cache or prefix reuse. Fill the complete main KV pool with
// a real text prefill between warm and re-uploaded images. Short text decodes exercise graph
// replay before and after the alias has changed owners.
void measure_ttft(const char* path, bool qwen) {
    EngineOptions options;
    options.artifact_path            = path;
    options.vision_mode              = VisionMode::Dynamic;
    options.vision_max_tokens        = 256;
    options.max_context              = qwen ? 8192 : 24576;
    options.kv_cache                 = KvCacheStorage::BFloat16;
    options.kv_capacity              = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.continuation_cache.tiers = ContinuationCacheTiers::Off;
    Engine engine(options);
    RequestOptions req;
    req.execution.allow_prefix_reuse      = false;
    req.execution.requested_output_tokens = 3;
    req.execution.sampling.temperature    = 0;
    req.stop.include_model_defaults       = false;
    const std::string header              = "P6\n80 80\n255\n";
    MessagePart part{.kind = MessagePartKind::Media};
    part.media.bytes.assign(header.begin(), header.end());
    for (int i = 0; i < 80 * 80 * 3; ++i) {
        part.media.bytes.push_back(static_cast<std::uint8_t>(i));
    }
    part.media.media_type = "image/x-portable-pixmap";
    PromptInput image;
    image.options.enable_thinking = false;
    image.messages.push_back({.role = "user", .parts = {part, {.text = "Describe this image."}}});
    auto run = [&](const char* label) {
        auto r = engine.generate(engine.prepare(image), req);
        std::cout << label << "_ttft_ms=" << r.timings.first_token_seconds * 1000
                  << " image_tokens=" << r.prompt.prompt_tokens << std::endl;
        return r.generated_token_ids;
    };
    auto text = [&] {
        return engine.generate(engine.prepare_tokens({1234, 2345, 3456}), req).generated_token_ids;
    };
    auto first  = run("cold");
    auto before = text();
    if (run("warm") != first) { throw std::runtime_error("warm image output changed"); }
    std::vector<TokenId> pressure(options.max_context - 3, 1234);
    (void)engine.generate(engine.prepare_tokens(std::move(pressure)), req);
    if (run("reupload") != first || text() != before) {
        throw std::runtime_error("output changed after tail reuse");
    }
}

int main(int argc, char** argv) {
    try {
        const char* path = argc == 3 ? argv[1] : std::getenv("NINFER_WEIGHTS");
        if ((argc != 2 && argc != 3) || !path || !*path) {
            throw std::invalid_argument(
                "usage: vision_capacity [ARTIFACT] off|on|dynamic|ttft (default: NINFER_WEIGHTS)");
        }
        artifact::Reader reader(path);
        const std::string_view mode = argv[argc - 1];
        auto run                    = [&]<class Package>(bool qwen) {
            if (mode == "ttft") {
                measure_ttft(path, qwen);
                return;
            }
            EngineOptions options;
            options.vision_mode = ninfer::product::parse_vision_mode(mode);
            DeviceContext device(0);
            measure<Package>(reader, options, device);
        };
#if VISION_TEST_QWEN
        if (reader.identity().model_id == targets::qwen3_8_27b::Package::model_id) {
            run.template operator()<targets::qwen3_8_27b::Package>(true);
            return 0;
        }
#endif
#if VISION_TEST_INKLING
        if (reader.identity().model_id == targets::inkling2_mini::Package::model_id) {
            run.template operator()<targets::inkling2_mini::Package>(false);
            return 0;
        }
#endif
        throw std::invalid_argument("artifact is not a built Vision lease target");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
