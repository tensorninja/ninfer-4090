// Qwen4-35B-A3B Vision dumps for the FP32 oracle (tools/parity/qwen4_35b_a3b/vision.py).
//
//   ninfer_qwen4_35b_a3b_vision_runner OUT_DIR MAX_NEW image|video|text PATH QUESTION
//
// Prepares one user turn (the media, then QUESTION; thinking off; `text` reads no PATH and is the
// Text-only control) with the package frontend,
// encodes its Vision items with the product tower (Vision on, eager Program, BF16 KV), then
// prefills and decodes greedily up to MAX_NEW tokens or a stop token. OUT_DIR receives:
//
//   prompt.json   token_ids, axis-major positions [3, L], rope_delta, items (kind, grid
//                 [t, h, w], patch_begin, patch_count, merged_count) and the generated ids
//   patches.f32   the processor's patches [P, 1536] in merger order
//   merged.bf16   the tower's merged embeddings [N, 2048], items in prompt order
//   logits.bf16   [G, 248320]: row i is the logits column that produced generated[i]
//
// Reads NINFER_QWEN4_35B_A3B_WEIGHTS; skips (77) without it.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"
#include "targets/qwen_vl/vision_control.h"
#include "targets/qwen_vl/vision_encoder.h"

#include "targets/qwen4/impl/runtime/api_impl.h"
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::TokenId;
using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;
namespace family  = ninfer::targets::qwen4;
namespace qwen_vl = ninfer::targets::qwen_vl;
using Program     = family::detail::ProgramImpl<Variant>;
using Encoder     = qwen_vl::VisionEncoder<TextConfig::hidden>;

constexpr int kDomain = TextConfig::token_domain;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

std::vector<std::uint16_t> column(const ninfer::Tensor& logits, std::int64_t index) {
    std::vector<std::uint16_t> out(kDomain);
    check(cudaDeviceSynchronize(), "logits synchronize");
    check(cudaMemcpy(out.data(),
                     static_cast<const std::uint16_t*>(logits.data) + index * logits.ne[0],
                     kDomain * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
          "logits copy");
    return out;
}

// The prefill readout of the prompt's last position.
class LastLogits final : public family::detail::SpanObserver {
public:
    void readout(std::uint32_t, const ninfer::Tensor&, const ninfer::Tensor& logits) override {
        last = column(logits, 0);
    }

    std::vector<std::uint16_t> last;
};

template <class T>
void write_raw(const std::filesystem::path& path, const std::vector<T>& values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(T)));
}

template <class T>
std::string json_array(const std::vector<T>& values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        out += (i == 0 ? "" : ",") + std::to_string(values[i]);
    }
    return out + "]";
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return 77;
    }
    const std::string kind = argc == 6 ? argv[3] : "";
    if (kind != "image" && kind != "video" && kind != "text") {
        std::cerr << "usage: " << argv[0] << " OUT_DIR MAX_NEW image|video|text PATH QUESTION\n";
        return 2;
    }
    try {
        const std::filesystem::path out_dir = argv[1];
        const auto max_new                  = static_cast<std::uint32_t>(std::stoul(argv[2]));
        std::filesystem::create_directories(out_dir);

        ninfer::DeviceContext device{0};
        ninfer::artifact::Reader reader{std::filesystem::path(weights)};
        ninfer::EngineOptions options;
        options.max_context     = 16384;
        options.max_concurrency = 1;
        options.prefill_chunk   = 2048;
        options.kv_cache        = ninfer::KvCacheStorage::BFloat16;
        options.vision_mode     = ninfer::VisionMode::On;
        options.use_cuda_graph  = false;
        ninfer::artifact::Binder binder(reader);
        auto plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
        auto materialized =
            ninfer::artifact::materialize(reader, plan.materialization(), device, nullptr);
        auto loaded = Package::construct_loaded_model(std::move(plan), std::move(materialized));
        const RuntimeModelView& model = loaded->impl().data.runtime;

        ninfer::PromptInput input;
        input.options.enable_thinking = false;
        input.messages.push_back({.role = "user"});
        if (kind != "text") {
            std::ifstream media_file(argv[4], std::ios::binary);
            if (!media_file) { throw std::runtime_error(std::string("cannot read ") + argv[4]); }
            ninfer::MessagePart media{.kind = ninfer::MessagePartKind::Media};
            media.media.kind =
                kind == "video" ? ninfer::MediaKind::Video : ninfer::MediaKind::Image;
            media.media.bytes       = {std::istreambuf_iterator<char>(media_file), {}};
            media.media.source_name = std::filesystem::path(argv[4]).filename().string();
            input.messages.back().parts.push_back(std::move(media));
        }
        input.messages.back().parts.push_back({.text = argv[5]});
        const auto frontend                  = Package::make_frontend(*loaded);
        family::PreparedPrompt prepared      = frontend.prepare(input);
        const qwen_vl::VisionControl control = qwen_vl::build_vision_control(prepared);

        // The tower, item by item, on the resident weights.
        std::vector<std::uint16_t> merged;
        std::string items = "[";
        for (std::size_t i = 0; i < control.items.size(); ++i) {
            const auto& item = control.items[i];
            const std::span<const float> patches(prepared.patches.data() + item.patch_begin * 1536,
                                                 item.patch_count * 1536);
            ninfer::WorkspaceArena work(Encoder::workspace_bytes(item));
            ninfer::DeviceBuffer rows(item.merged_count * TextConfig::hidden * 2);
            ninfer::Tensor output(
                rows.p, ninfer::DType::BF16,
                {TextConfig::hidden, static_cast<std::int64_t>(item.merged_count)});
            // The minimum of five timed encodes after one warmup (each encode is identical).
            Encoder encoder(device, *model.vision);
            cudaEvent_t begin, end;
            check(cudaEventCreate(&begin), "event");
            check(cudaEventCreate(&end), "event");
            float best = 0.0F;
            for (int run = 0; run < 6; ++run) {
                check(cudaEventRecord(begin, device.stream), "event record");
                encoder.encode({patches, &item}, output, work);
                check(cudaEventRecord(end, device.stream), "event record");
                check(cudaEventSynchronize(end), "event sync");
                float ms = 0.0F;
                check(cudaEventElapsedTime(&ms, begin, end), "event time");
                if (run == 1 || (run > 1 && ms < best)) { best = ms; }
            }
            check(cudaEventDestroy(begin), "event");
            check(cudaEventDestroy(end), "event");
            std::cout << "item " << i << ": " << item.patch_count << " patches, encoder "
                      << best << " ms\n";
            std::vector<std::uint16_t> host(output.numel());
            check(cudaMemcpyAsync(host.data(), output.data, output.bytes(),
                                  cudaMemcpyDeviceToHost, device.stream),
                  "merged copy");
            check(cudaStreamSynchronize(device.stream), "merged copy sync");
            merged.insert(merged.end(), host.begin(), host.end());
            items += std::string(i == 0 ? "" : ",") + "{\"kind\":\"" +
                     (item.modality == qwen_vl::PromptModality::Video ? "video" : "image") +
                     "\",\"grid\":[" + std::to_string(item.grid.temporal) + "," +
                     std::to_string(item.grid.height) + "," + std::to_string(item.grid.width) +
                     "],\"patch_begin\":" + std::to_string(item.patch_begin) +
                     ",\"patch_count\":" + std::to_string(item.patch_count) +
                     ",\"merged_count\":" + std::to_string(item.merged_count) + "}";
        }
        items += "]";
        write_raw(out_dir / "patches.f32", prepared.patches);
        write_raw(out_dir / "merged.bf16", merged);

        // Prefill and greedy decode on an eager Program.
        auto planner               = family::make_sequence_planner<Variant>(device, options, {});
        const std::uint32_t groups = planner.capacity_curve().maximum_main_page_groups;
        auto sequence              = std::move(planner).finalize(groups);
        Program program(model, *sequence.impl_, device, Package::model_id, "groupwise-int",
                        std::span<const std::uint8_t>{});
        const std::vector<TokenId> token_ids      = prepared.token_ids;
        const std::vector<std::int32_t> positions = prepared.positions;
        const std::int32_t rope_delta             = prepared.rope_delta;
        ninfer::runtime::ResolvedExecutionOptions execution;
        execution.requested_output_tokens = max_new + 1;
        execution.allow_prefix_reuse      = false;
        execution.sampling.temperature    = 0.0F;
        auto base                         = program.plan_request_base(prepared, execution);
        auto lane_plan                    = program.plan_request_for_lane(0, prepared, base, {});
        // The resident tower writes merged rows into the request's transient region.
        std::unique_ptr<ninfer::DeviceBuffer> transient;
        ninfer::runtime::TransientRegion region;
        if (const std::size_t bytes = lane_plan.summary().transient_bytes; bytes != 0) {
            transient = std::make_unique<ninfer::DeviceBuffer>(bytes);
            region = ninfer::runtime::TransientRegion{static_cast<std::byte*>(transient->p), bytes,
                                                      lane_plan.summary().transient_alignment};
        }
        LastLogits last;
        program.observer = &last;
        auto step =
            program.start_prefill_lane(0, std::move(prepared), std::move(lane_plan), region);
        while (!step.complete) { step = program.advance_prefill_lane(0); }
        program.observer = nullptr;
        std::vector<TokenId> generated{step.round.tokens[0]};
        std::vector<std::uint16_t> logits = last.last;
        program.resolve_prefill_lane(0, false);
        const std::vector<std::uint32_t> lanes{0};
        const std::vector<std::uint8_t> zero{0};
        const std::vector<ninfer::runtime::RoundBudget> budget{{1}};
        const std::vector<std::uint32_t> accepted{1};
        while (generated.size() < max_new && generated.back() != 248044 &&
               generated.back() != 248046) {
            const auto result = program.decode_batch(lanes, budget);
            const auto col    = column(program.round_readouts[0].logits, 0);
            logits.insert(logits.end(), col.begin(), col.end());
            generated.push_back(result.tokens[0]);
            program.resolve_pending_batch(lanes, accepted, zero, zero);
        }
        program.retire_lane(0);
        write_raw(out_dir / "logits.bf16", logits);

        std::ofstream json(out_dir / "prompt.json");
        json << "{\"token_ids\":" << json_array(token_ids)
             << ",\"positions\":" << json_array(positions) << ",\"rope_delta\":" << rope_delta
             << ",\"items\":" << items << ",\"generated\":" << json_array(generated) << "}\n";
        std::cout << token_ids.size() << " prompt tokens, " << control.items.size() << " items, "
                  << merged.size() / TextConfig::hidden << " merged rows, " << generated.size()
                  << " generated\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
