// Standalone Vision qualification. Set NINFER_MUSE_GLIMMER_WEIGHTS and
// NINFER_MUSE_GLIMMER_VISION_FIXTURES (see tools/reference/.../vision.py).
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "targets/muse_glimmer/impl/vision/encoder.h"
#include "targets/muse_glimmer_1_5_30b/impl/variant.h"

#include <bit>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>

namespace {
using namespace ninfer;
namespace muse = targets::muse_glimmer;
using namespace targets::muse_glimmer_1_5_30b::detail;
using Encoder = muse::VisionEncoder<Variant>;
namespace fs  = std::filesystem;

template <class T = std::uint8_t>
std::vector<T> read(const fs::path& path) {
    const auto bytes = fs::file_size(path);
    std::vector<T> values(bytes / sizeof(T));
    if (bytes % sizeof(T) || !std::ifstream(path, std::ios::binary)
                                  .read(reinterpret_cast<char*>(values.data()), bytes)) {
        throw std::runtime_error("invalid Vision fixture: " + path.string());
    }
    return values;
}

struct Fixture {
    std::string name;
    int h, w, groups = 1;
    bool video = false;
};

void check_control(const Fixture& f) {
    const int patches = f.h * f.w * f.groups;
    const muse::vision::Control plan(f.h, f.w, f.groups, 32);
    // Independent raster-to-window oracle: stable sort by (group, window y, window x).
    auto key = [&](int p) { return std::array{p / (f.h * f.w), p / f.w % f.h / 32, p % f.w / 32}; };
    std::vector<int> order(patches), cu{0};
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, {}, key);
    for (int i = 0; i < patches; ++i) {
        const int p = order[i], y = p / f.w, x = p % f.w;
        if (i && key(p) != key(order[i - 1])) { cu.push_back(i); }
        const int merged = y / 2 * (f.w / 2) + x / 2;
        if (plan.positions[i] != x + 1 || plan.positions[patches + i] != y % f.h + 1 ||
            plan.shuffle[4 * merged + 2 * (y % 2) + x % 2] != i) {
            throw std::runtime_error(f.name + ": wrong axial position or inverse shuffle");
        }
    }
    cu.push_back(patches);
    if (order != plan.order || cu != plan.cu) {
        throw std::runtime_error(f.name + ": wrong window order or boundaries");
    }
}

bool run(const Fixture& f, const fs::path& dir, DeviceContext& device,
         const Encoder::Weights& weights, WorkspaceArena& workspace, DeviceBuffer& output,
         bool bench) {
    check_control(f);
    auto path         = [&](const char* suffix) { return dir / (f.name + suffix); };
    const auto source = read(path(f.video ? ".mkv" : ".png"));
    const auto start  = std::chrono::steady_clock::now();
    auto item         = media::muse_glimmer::preprocess(source, f.video, Encoder::max_rows);
    const auto prepare =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (item.height != f.h || item.width != f.w || int(item.groups.size()) != f.groups) {
        throw std::runtime_error(f.name + ": unexpected grid or group count");
    }
    const auto rgb = read(path(".u8"));
    if (rgb != item.patches) {
        const auto i =
            std::mismatch(rgb.begin(), rgb.end(), item.patches.begin(), item.patches.end()).first -
            rgb.begin();
        throw std::runtime_error(f.name + ": RGB mismatch at " + std::to_string(i));
    }
    if (f.name == "movie" && item.groups.front().last_frame != 52) {
        throw std::runtime_error("source sample mismatch");
    }
    if (f.name == "batch") {
        for (int i = 0; i < 16; ++i) {
            auto g = item.groups[i];
            if (g.timestamp != i || g.first_frame != 2 * i ||
                g.last_frame != (i == 15 ? 32 : 2 * i + 1)) {
                throw std::runtime_error("video timestamp mismatch");
            }
        }
    }
    Tensor features(output.p, DType::BF16, {TextConfig::hidden, item.rows() * f.groups});
    auto encode = [&] {
        Encoder::encode(weights, item, 0, f.groups, workspace, features, device.stream);
    };
    encode();
    device.synchronize();
    const auto ref = read<float>(path(".f32"));
    double limit   = 0;
    if (ref.size() != std::size_t(features.numel()) || !(std::ifstream(path(".limit")) >> limit)) {
        throw std::runtime_error(f.name + ": invalid reference");
    }
    std::vector<std::uint16_t> result(ref.size());
    output.copy_to_host(result.data(), features.bytes());
    double delta = 0, energy = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
        const double value = std::bit_cast<float>(std::uint32_t(result[i]) << 16);
        delta += (value - ref[i]) * (value - ref[i]);
        energy += double(ref[i]) * ref[i];
    }
    const auto error = std::sqrt(delta / energy);
    std::cout << f.name << " relL2=" << error << " limit=" << limit << " prepare_ms=" << prepare;
    if (bench) {
        CudaEventTimer timer(device);
        std::array<float, 5> times{};
        for (auto& time : times) {
            timer.start();
            encode();
            time = timer.stop_ms();
        }
        std::ranges::sort(times);
        std::cout << " encode_ms=" << times[2] << " groups/s=" << 1000 * f.groups / times[2];
    }
    std::cout << std::endl;
    if (!(error <= limit)) { std::cerr << f.name << ": exceeds native envelope\n"; }
    return error <= limit;
}
} // namespace

int main(int argc, char** argv) try {
    const auto* path = std::getenv("NINFER_MUSE_GLIMMER_WEIGHTS");
    const auto* dir  = std::getenv("NINFER_MUSE_GLIMMER_VISION_FIXTURES");
    if (!path || !dir) { return 77; }
    const std::span<char*> args(argv + 1, argc - 1);
    const bool dynamic = std::ranges::find(args, std::string_view("--staged")) != args.end();
    const bool bench   = std::ranges::find(args, std::string_view("--bench")) != args.end();
    DeviceContext device;
    artifact::Reader reader{fs::path(path)};
    artifact::Binder binder(reader);
    auto plan = bind_artifact(binder, {.vision = true, .dynamic_vision = dynamic});
    // Keep the package inventory check and all pinned placements. The materializer
    // requires a nonempty device region; retain only its first tensor, not 13 GiB of Text.
    if (dynamic) {
        plan.materialization.device_objects.resize(1);
        plan.materialization.device_capacity_bytes =
            plan.materialization.device_objects.front().bytes;
        plan.materialization.mapped_objects.clear();
        plan.materialization.mapped_capacity_bytes = 0;
    }
    auto storage = artifact::materialize(reader, plan.materialization, device, nullptr);
    std::optional<LoadedModelData> resident;
    RuntimeModelView staged_view;
    DeviceBuffer staged;
    if (dynamic) {
        staged_view.vision_source  = &storage;
        staged_view.vision_objects = plan.bindings.vision_objects;
        staged_view.pinned_vision  = storage.pinned_tensors();
        staged                     = DeviceBuffer(staged_view.pinned_vision->size());
        CudaEventTimer timer(device);
        timer.start();
        staged_view.vision = Encoder::upload(staged_view, {staged.p, staged.bytes}, device.stream);
        std::cout << "upload_ms=" << timer.stop_ms() << " bytes=" << staged.bytes << std::endl;
    } else {
        resident.emplace(plan.bindings, std::move(storage));
        media::muse_glimmer::validate_processor(resident->frontend.processor_config_json);
    }
    device.synchronize();
    const auto& view = dynamic ? staged_view : resident->runtime;
    bool passed      = true;
    WorkspaceArena workspace(Encoder::workspace_bytes());
    DeviceBuffer output(2 * TextConfig::hidden * Encoder::max_rows);
    std::cout << "scratch=" << workspace.capacity() << " output=" << output.bytes << std::endl;
    for (auto f : {Fixture{"ramp", 32, 32}, Fixture{"odd", 34, 54}, Fixture{"contrast", 72, 108},
                   Fixture{"medium", 64, 64}, Fixture{"maximum", 128, 128},
                   Fixture{"single", 8, 12, 1, true}, Fixture{"movie", 24, 38, 1, true},
                   Fixture{"batch", 32, 32, 16, true}}) {
        passed &= run(f, dir, device, *view.vision, workspace, output, bench);
    }
    return passed ? 0 : 1;
} catch (const std::exception& e) {

    std::cerr << e.what() << '\n';
    return 1;
}
