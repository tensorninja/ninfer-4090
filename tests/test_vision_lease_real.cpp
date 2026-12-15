#include "runtime/contract/vision_lease.h"
#if VISION_TEST_INKLING
#    include "targets/inkling2_mini/impl/load/bindings.h"
#    include <ninfer/targets/inkling2/vision.h>

#endif
#if VISION_TEST_QWEN
#    include "targets/qwen3_8_27b/impl/variant.h"
#    include "targets/qwen_vl/vision_encoder.h"

#endif
#if VISION_TEST_QWEN4
#    include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#    include "targets/qwen_vl/vision_encoder.h"

#endif
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {
using namespace ninfer;
#if VISION_TEST_INKLING
namespace ink = targets::inkling2_mini::detail;
#endif
#if VISION_TEST_QWEN
namespace qwen      = targets::qwen3_8_27b::detail;
using VisionEncoder = targets::qwen_vl::VisionEncoder<qwen::VisionConfig::output_hidden>;

#endif
// Return actual BF16 boundary bits. Both placements use the product's package bindings and
// tower; the dynamic destination is backed only by the test pool, not a second device upload.
template <class Model, class Encode>
auto project(const Model& model, std::size_t scratch, int hidden, DeviceContext& ctx,
             Encode encode) {
    auto run = [&](const auto& weights, WorkspaceArena& arena, DeviceSpan out) {
        Tensor rows(out.data, DType::BF16, {hidden, 4});
        encode(weights, arena, rows);
        std::vector<std::uint16_t> bits(rows.numel());
        CUDA_CHECK(cudaMemcpyAsync(bits.data(), rows.data, rows.bytes(), cudaMemcpyDeviceToHost,
                                   ctx.stream));
        ctx.synchronize();
        return bits;
    };
    const std::size_t bytes = hidden * 4 * sizeof(std::uint16_t);
    if (model.vision) {
        WorkspaceArena work(scratch);
        DeviceBuffer output(bytes);
        return run(*model.vision, work, {output.p, bytes});
    }
    runtime::VisionLeaseLayout layout(model.pinned_vision, scratch, bytes);
    LayoutBuilder builder;
    const auto pool_layout = plan_paged_kv_pool(builder, {.page_group_count      = 2048,
                                                          .logical_page_capacity = 2048,
                                                          .table_rows            = 1,
                                                          .planes = {{DType::BF16, 512, 8}}});
    auto n                 = builder.finish(256);
    PagedKVTailBacking tail(n, pool_layout, layout.bytes);
    auto arena = tail.persistent_arena(n);
    PagedKVPool pool(arena.alloc_bytes(n), pool_layout);
    pool.configure_tail(tail.tail_pages());
    auto dst = layout.weights.bind(tail.alias());
    runtime::VisionLease lease(pool, *model.pinned_vision, dst, ctx.stream);
    WorkspaceArena work(layout.scratch.bind(tail.alias()));
    return run(model.bind_vision(dst), work, layout.output.bind(tail.alias()));
}

#if VISION_TEST_QWEN || VISION_TEST_QWEN4
// One 4x4-patch item: 16 patches merging into 4 tokens.
targets::qwen_vl::VisionItemControl qwen_item() {
    targets::qwen_vl::VisionItemControl item;
    item.patch_count    = 16;
    item.merged_count   = 4;
    item.segment_count  = 1;
    item.segment_length = 16;
    item.cu_seqlens     = {0, 16};
    item.position_ids.resize(32);
    item.position_table_indices.resize(64);
    item.position_table_weights.resize(64);
    for (int p = 0; p < 16; ++p) {
        item.position_ids[p]               = p / 4;
        item.position_ids[p + 16]          = p % 4;
        item.position_table_indices[4 * p] = p;
        item.position_table_weights[4 * p] = 1;
    }
    return item;
}

std::vector<float> qwen_patches() {
    std::vector<float> patches(1536 * 16);
    for (int i = 0; i < static_cast<int>(patches.size()); ++i) {
        patches[i] = (i % 127 - 63) / 64.f;
    }
    return patches;
}

#endif
#if VISION_TEST_QWEN4
auto qwen4_rows(const artifact::Reader& reader, EngineOptions opts, DeviceContext& ctx) {
    namespace q4  = targets::qwen4_35b_a3b::detail;
    using Encoder = targets::qwen_vl::VisionEncoder<q4::TextConfig::hidden>;
    artifact::Binder binder(reader);
    auto plan = q4::bind_artifact(binder, targets::qwen4::startup_features(opts), false);
    q4::LoadedModelData loaded(std::move(plan.bindings),
                               artifact::materialize(reader, plan.materialization, ctx));
    const auto item    = qwen_item();
    const auto patches = qwen_patches();
    return project(loaded.runtime, Encoder::workspace_bytes(item), q4::TextConfig::hidden, ctx,
                   [&](const auto& w, WorkspaceArena& work, Tensor& out) {
                       Encoder(ctx, w).encode({patches, &item}, out, work);
                   });
}

#endif
#if VISION_TEST_QWEN
auto qwen_rows(const artifact::Reader& reader, EngineOptions opts, DeviceContext& ctx) {
    artifact::Binder binder(reader);
    auto plan = qwen::bind_artifact(
        binder, targets::qwen3_8_27b::Package::resolve_weights(reader.identity()),
        targets::qwen3_8::startup_features(opts));
    qwen::LoadedModelData loaded(std::move(plan.bindings),
                                 artifact::materialize(reader, plan.materialization, ctx));
    const auto item    = qwen_item();
    const auto patches = qwen_patches();
    return project(loaded.runtime, VisionEncoder::workspace_bytes(item), 5120, ctx,
                   [&](const auto& w, WorkspaceArena& work, Tensor& out) {
                       VisionEncoder(ctx, w).encode({patches, &item}, out, work);
                   });
}

#endif
#if VISION_TEST_INKLING
auto inkling_rows(const artifact::Reader& reader, EngineOptions opts, DeviceContext& ctx) {
    artifact::Binder binder(reader);
    auto plan = ink::bind_artifact(binder, targets::inkling2::startup_features(opts));
    ink::LoadedModelData loaded(plan.bindings,
                                artifact::materialize(reader, plan.materialization, ctx));
    std::vector<std::uint16_t> input(1200 * 16);
    for (std::size_t i = 0; i < input.size(); ++i) { input[i] = 0x3e00U + i % 512; }
    DeviceBuffer pixels(input.size() * 2);
    pixels.copy_from_host(input.data(), pixels.bytes);
    Tensor patches(pixels.p, DType::BF16, {1200, 16});
    return project(loaded.runtime, targets::inkling2::vision_workspace_bytes(4, 4), 2304, ctx,
                   [&](const auto& w, WorkspaceArena& work, Tensor& out) {
                       targets::inkling2::encode_image(w, patches, 4, 4, work, out, ctx.stream);
                   });
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view family = argc == 2 ? argv[1] : "";
        const bool qwen               = family == "qwen";
        const bool qwen4              = family == "qwen4";
        auto* path = std::getenv(qwen    ? "NINFER_QWEN3_8_27B_WEIGHTS"
                                 : qwen4 ? "NINFER_QWEN4_35B_A3B_WEIGHTS"
                                         : "NINFER_INKLING2_MINI_WEIGHTS");
        if (qwen && (!path || !*path)) { path = std::getenv("NINFER_WEIGHTS"); }
        if (!path || !*path) { return 77; }
        artifact::Reader reader(path);
        DeviceContext ctx(0);
        EngineOptions opts;
        using Project =
            std::vector<std::uint16_t> (*)(const artifact::Reader&, EngineOptions, DeviceContext&);
        Project rows = nullptr;
#if VISION_TEST_QWEN
        if (qwen) { rows = qwen_rows; }
#endif
#if VISION_TEST_QWEN4
        if (qwen4) { rows = qwen4_rows; }
#endif
#if VISION_TEST_INKLING
        if (family == "inkling") { rows = inkling_rows; }
#endif
        if (!rows) { throw std::invalid_argument("requested family not built"); }
        opts.vision_mode = VisionMode::On;
        auto resident    = rows(reader, opts, ctx);
        opts.vision_mode = VisionMode::Dynamic;
        if (resident != rows(reader, opts, ctx)) {
            throw std::runtime_error("projected BF16 embeddings differ");
        }
        std::cout << resident.size() << " BF16 values identical\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
