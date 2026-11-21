#include "artifact/reader.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/targets/inkling2/image.h"
#include "ninfer/targets/inkling2/vision.h"
#include "targets/inkling2_mini/impl/load/vision_bindings.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace ninfer;
using namespace targets::inkling2;

namespace {
// Walk the package's actual binding inventory without loading text or DSpark.
struct VisionOnly {
    const artifact::Reader& reader;
    std::vector<DeviceBuffer> buffers;
    using Shape = std::initializer_list<uint64_t>;

    void* upload(const std::string& name, Shape shape) {
        auto* obj = reader.find(name);
        auto* d   = obj ? std::get_if<artifact::TensorDescriptor>(obj) : nullptr;
        if (!d || d->format != artifact::NumericFormat::BF16 ||
            d->layout != artifact::StorageLayout::ContiguousLeV1 ||
            !std::ranges::equal(d->shape, shape))
            throw std::runtime_error("unexpected vision binding: " + name);
        auto bytes = reader.payload(*obj).data;
        auto& buf  = buffers.emplace_back(bytes.size());
        buf.copy_from_host(bytes.data(), bytes.size());
        return buf.p;
    }

    void tensor(Tensor& t, const std::string& name, artifact::NumericFormat, Shape shape) {
        auto p = upload(name, shape);
        int a  = *shape.begin();
        t      = Tensor(p, DType::BF16,
                        {shape.size() == 2 ? int(*(shape.begin() + 1)) : a, shape.size() == 2 ? a : 1});
    }

    void weight(Weight& w, const std::string& name, Shape shape) {
        w.payload = w.qdata = upload(name, shape);
        w.n = w.shape[0] = w.padded_shape[0] = *shape.begin();
        w.k = w.shape[1] = w.padded_shape[1] = *(shape.begin() + 1);
        w.ndim                               = 2;
        w.qtype                              = QType::BF16_CTRL;
        w.layout                             = QuantLayout::Contiguous;
        w.payload_bytes                      = buffers.back().bytes;
    }
};

void run(const VisionWeights<23>& weights, int width, int height, const std::filesystem::path& dir,
         const DeviceContext& ctx) {
    std::vector<uint8_t> rgb(width * height * 3);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            auto* p = &rgb[(y * width + x) * 3];
            p[0]    = x + y / 7;
            p[1]    = y + x / 11;
            p[2]    = (x ^ y) + x * y / 41;
        }
    auto im = preprocess_rgb(rgb, width, height);
    int w = im.patch_width, h = im.patch_height;
    DeviceBuffer pixels(im.pixels.size() * 2), emb(size_t(2304) * w * h / 4 * 2);
    pixels.copy_from_host(im.pixels.data(), pixels.bytes);
    Tensor patches(pixels.p, DType::BF16, {1200, w * h}),
        out(emb.p, DType::BF16, {2304, w * h / 4});
    WorkspaceArena scratch(vision_workspace_bytes(w, h));
    DecodeGraphDefinition graph;
    graph.capture(ctx.stream,
                  [&] { encode_image(weights, patches, w, h, scratch, out, ctx.stream); });
    DecodeGraphExecutable exe;
    exe.instantiate(graph);
    exe.launch(ctx.stream);
    ctx.synchronize();
    CudaEventTimer timer(ctx);
    std::array<float, 5> ms{};
    for (auto& t : ms) {
        timer.start();
        exe.launch(ctx.stream);
        t = timer.stop_ms();
    }
    std::sort(ms.begin(), ms.end());
    std::cout << width << "x" << height << " CUDA graph median_ms=" << ms[2]
              << " scratch=" << scratch.peak_used() << " bytes\n";
    std::vector<uint16_t> bits(out.numel());
    emb.copy_to_host(bits.data(), emb.bytes);
    std::ofstream f(dir / ("vision-" + std::to_string(width) + ".bf16"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(bits.data()), emb.bytes);
    if (!f) throw std::runtime_error("cannot write embeddings");
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: vision_runner ARTIFACT OUTPUT_DIRECTORY\n";
        return 2;
    }
    artifact::Reader reader(argv[1]);
    DeviceContext ctx;
    VisionOnly fixture{reader, {}};
    VisionWeights<23> weights;
    targets::inkling2_mini::detail::walk_vision(fixture, weights);
    for (int factor : {1, 2}) run(weights, 640 * factor, 480 * factor, argv[2], ctx);
}
