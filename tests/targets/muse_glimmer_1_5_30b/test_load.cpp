// Real-artifact load of the Muse Glimmer 1.5 30B package. The binding accounts for every artifact
// object with and without the optional DFlash-2 assistant and Vision regions, places the token
// table in mapped host memory and everything else enabled on the device, and the loaded views
// address their objects. With NINFER_MUSE_GLIMMER_CHECKPOINT (and NINFER_MUSE_GLIMMER_ASSISTANT)
// it also packs a few source rows independently from Meta's safetensors planes and compares them
// with the resident bytes.
//
// Needs NINFER_MUSE_GLIMMER_WEIGHTS and about 17 GB of free device memory plus 0.7 GiB of
// page-locked host memory; skips otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"

#include <ninfer/targets/muse_glimmer_1_5_30b/package.h>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::targets::muse_glimmer_1_5_30b::Package;
using namespace ninfer::targets::muse_glimmer_1_5_30b::detail;
namespace artifact     = ninfer::artifact;
namespace muse_glimmer = ninfer::targets::muse_glimmer;

constexpr int kSkip                     = 77;
constexpr std::size_t kTextDevice       = 52 * 12 + 2;
constexpr std::size_t kAssistantObjects = 2 + 5 * 15 + 4;
constexpr std::size_t kVisionObjects    = 4 + 50 * 16 + 5;
constexpr std::size_t kResources        = 5;
constexpr std::uint64_t kEmbeddingBytes = 202048ULL * 3328 + 202048ULL * 26 * 4;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

double gib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

std::vector<std::uint8_t> read_device(const void* address, std::size_t bytes) {
    std::vector<std::uint8_t> host(bytes);
    if (cudaMemcpy(host.data(), address, bytes, cudaMemcpyDefault) != cudaSuccess) {
        throw std::runtime_error("device read failed");
    }
    return host;
}

// The view's first bytes are its artifact object's.
void expect_view(const artifact::Reader& reader, const void* address, std::size_t bytes,
                 const std::string& name) {
    const auto payload = reader.payload(name).data;
    expect(payload.size() == bytes, name + " view size differs from its object");
    const std::size_t count = std::min<std::size_t>(bytes, 1U << 16U);
    expect(std::memcmp(read_device(address, count).data(), payload.data(), count) == 0,
           name + " view holds other bytes than its object");
}

void expect_weight(const artifact::Reader& reader, const ninfer::Weight& weight,
                   const std::string& name) {
    expect_view(reader, weight.payload, weight.payload_bytes, name);
}

void expect_tensor(const artifact::Reader& reader, const ninfer::Tensor& tensor,
                   const std::string& name) {
    expect_view(reader, tensor.data, tensor.bytes(), name);
}

// Rows of one safetensors tensor, read from the serialized file.
class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::filesystem::path& path) : file_(path, std::ios::binary) {
        std::uint64_t length = 0;
        file_.read(reinterpret_cast<char*>(&length), 8);
        std::string header(length, '\0');
        file_.read(header.data(), static_cast<std::streamsize>(length));
        if (!file_) { throw std::runtime_error("cannot read " + path.string()); }
        header_ = nlohmann::json::parse(header);
        base_   = 8 + length;
    }

    [[nodiscard]] bool has(const std::string& name) const { return header_.contains(name); }

    // `count` rows from `row` of a rank-two tensor, as raw bytes.
    std::vector<std::uint8_t> rows(const std::string& name, std::uint64_t row,
                                   std::uint64_t count) {
        const auto& entry           = header_.at(name);
        const auto columns          = entry.at("shape").at(1).get<std::uint64_t>();
        const auto dtype            = entry.at("dtype").get<std::string>();
        const std::uint64_t element = dtype == "F16" || dtype == "BF16" ? 2 : 1;
        const auto begin            = entry.at("data_offsets").at(0).get<std::uint64_t>();
        const auto stride           = columns * element;
        std::vector<std::uint8_t> out(count * stride);
        file_.seekg(static_cast<std::streamoff>(base_ + begin + row * stride));
        file_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
        if (!file_) { throw std::runtime_error("cannot read rows of " + name); }
        return out;
    }

private:
    std::ifstream file_;
    nlohmann::json header_;
    std::uint64_t base_ = 0;
};

// Shards are named by the index; the few probed tensors are looked up across all of them.
class Checkpoint {
public:
    explicit Checkpoint(const std::filesystem::path& root) {
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (entry.path().extension() == ".safetensors") { files_.emplace_back(entry.path()); }
        }
    }

    SafetensorsFile& file(const std::string& name) {
        for (auto& file : files_) {
            if (file.has(name)) { return file; }
        }
        throw std::runtime_error("no checkpoint tensor " + name);
    }

private:
    std::vector<SafetensorsFile> files_;
};

std::uint8_t nibble(const std::vector<std::uint8_t>& packed, std::uint64_t half_k,
                    std::uint64_t row, std::uint64_t column) {
    return (packed[row * half_k + column / 2] >> ((column % 2) * 4)) & 15U;
}

// First row tile of an affine-n8-k128-v1 weight, packed here from the checkpoint planes:
// byte [h,i,l,j,b] holds row i, column 128h+32j+4l+b low and the column 16 places later high;
// the pairs are [K/G,8,2].
void expect_affine_tile(Checkpoint& checkpoint, const ninfer::Weight& weight,
                        const std::string& module, const std::string& second) {
    const std::uint64_t k = static_cast<std::uint64_t>(weight.k), g = weight.group;
    const auto packed =
        checkpoint.file(module + ".weight_packed").rows(module + ".weight_packed", 0, 8);
    const auto scale =
        checkpoint.file(module + ".weight_scale").rows(module + ".weight_scale", 0, 8);
    const auto other = checkpoint.file(module + second).rows(module + second, 0, 8);
    std::vector<std::uint8_t> codes(k * 4);
    for (std::uint64_t h = 0; h < k / 128; ++h) {
        for (std::uint64_t i = 0; i < 8; ++i) {
            for (std::uint64_t l = 0; l < 4; ++l) {
                for (std::uint64_t j = 0; j < 4; ++j) {
                    for (std::uint64_t b = 0; b < 4; ++b) {
                        const std::uint64_t column = 128 * h + 32 * j + 4 * l + b;
                        codes[(((h * 8 + i) * 4 + l) * 4 + j) * 4 + b] = static_cast<std::uint8_t>(
                            nibble(packed, k / 2, i, column) |
                            (nibble(packed, k / 2, i, column + 16) << 4U));
                    }
                }
            }
        }
    }
    const std::uint64_t groups = k / g;
    std::vector<std::uint8_t> pairs(groups * 8 * 4);
    for (std::uint64_t group = 0; group < groups; ++group) {
        for (std::uint64_t i = 0; i < 8; ++i) {
            std::uint8_t* word = pairs.data() + ((group * 8 + i) * 2) * 2;
            std::memcpy(word, scale.data() + (i * groups + group) * 2, 2);
            std::memcpy(word + 2, other.data() + (i * groups + group) * 2, 2);
        }
    }
    expect(read_device(weight.qdata, codes.size()) == codes, module + " code tile differs");
    expect(read_device(weight.scales, pairs.size()) == pairs, module + " parameter tile differs");
}

void expect_table_row(Checkpoint& checkpoint, const ninfer::Weight& table, std::uint64_t row) {
    const std::string module = "model.language_model.embed_tokens";
    const std::uint64_t k = static_cast<std::uint64_t>(table.k), groups = k / 256;
    const auto packed =
        checkpoint.file(module + ".weight_packed").rows(module + ".weight_packed", row, 1);
    const auto scale =
        checkpoint.file(module + ".weight_scale").rows(module + ".weight_scale", row, 1);
    const auto offset =
        checkpoint.file(module + ".weight_offset").rows(module + ".weight_offset", row, 1);
    std::vector<std::uint8_t> pairs(groups * 4);
    for (std::uint64_t group = 0; group < groups; ++group) {
        std::memcpy(pairs.data() + group * 4, scale.data() + group * 2, 2);
        std::memcpy(pairs.data() + group * 4 + 2, offset.data() + group * 2, 2);
    }
    const auto* codes  = static_cast<const std::byte*>(table.qdata) + row * (k / 2);
    const auto* params = static_cast<const std::byte*>(table.scales) + row * groups * 4;
    expect(read_device(codes, k / 2) == packed, "token table row codes differ");
    expect(read_device(params, pairs.size()) == pairs, "token table row parameters differ");
}

void expect_w8_row(Checkpoint& checkpoint, const ninfer::Weight& weight,
                   const std::string& module) {
    const std::uint64_t k = static_cast<std::uint64_t>(weight.k);
    const auto codes      = checkpoint.file(module + ".weight").rows(module + ".weight", 0, 1);
    const auto scale =
        checkpoint.file(module + ".weight_scale").rows(module + ".weight_scale", 0, 1);
    expect(read_device(weight.qdata, k) == codes, module + " W8 codes differ");
    expect(read_device(weight.scales, k / 16) == scale, module + " W8 scales differ");
}

void expect_planes(const artifact::Reader& reader) {
    const auto& table = std::get<artifact::TensorDescriptor>(*reader.find("text/embedding"));
    const auto rows =
        artifact::describe_weight(table, ninfer::WeightPlacement::MappedHost, nullptr);
    expect(rows.planes.size() == 2 &&
               rows.planes[0].shape == std::vector<std::uint64_t>{202048, 3328} &&
               rows.planes[1].offset_bytes == 202048ULL * 3328 &&
               rows.planes[1].row_pitch_bytes == 26 * 4 && rows.planes[1].suffix == "scale_offset",
           "token table planes are not [N,K/2] codes and [N,K/256,2] pairs");
    const auto& key =
        std::get<artifact::TensorDescriptor>(*reader.find("text/layers/0/attention/key"));
    const auto tiles = artifact::describe_weight(key, ninfer::WeightPlacement::Device, nullptr);
    expect(tiles.planes.size() == 2 &&
               tiles.planes[0].shape == std::vector<std::uint64_t>{32, 52, 8, 64} &&
               tiles.planes[0].row_pitch_bytes == 6656 * 4 &&
               tiles.planes[1].shape == std::vector<std::uint64_t>{32, 26, 8, 2} &&
               tiles.planes[1].offset_bytes == 256ULL * 3328,
           "affine-n8-k128-v1 planes are not row tiles");
}

struct Region {
    bool assistant;
    bool vision;
};

void check_plan(const artifact::Reader& reader, muse_glimmer::StartupFeatures features,
                std::size_t expected_device, std::size_t expected_pinned) {
    artifact::Binder binder(reader);
    const ArtifactLoadPlan plan = bind_artifact(binder, features);
    const auto& m               = plan.materialization;
    expect(m.object_count == reader.objects().size(), "plan does not account for every object");
    expect(m.host_objects.size() == kResources, "frontend resources are not all host");
    expect(m.mapped_objects.size() == 1 && m.mapped_capacity_bytes >= kEmbeddingBytes,
           "only the token table is mapped host memory");
    expect(m.device_objects.size() == expected_device,
           "device objects: " + std::to_string(m.device_objects.size()) + ", expected " +
               std::to_string(expected_device));
    expect(m.pinned_objects.size() == expected_pinned, "pinned Vision object count");
}

void load(const artifact::Reader& reader, muse_glimmer::StartupFeatures features,
          std::optional<Checkpoint>& checkpoint, std::optional<Checkpoint>& assistant) {
    ninfer::DeviceContext device(0);
    std::uint64_t planned = 0;
    {
        artifact::Binder binder(reader);
        planned = bind_artifact(binder, features).materialization.device_capacity_bytes;
    }
    std::size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo failed");
    }
    if (free_bytes < planned + (512ULL << 20U)) {
        std::cout << "SKIP load: " << gib(free_bytes) << " GiB free, needs " << gib(planned)
                  << '\n';
        return;
    }
    artifact::Binder binder(reader);
    auto plan         = Package::plan_load(binder, features, WeightsProfile::Int4);
    auto materialized = artifact::materialize(reader, plan.materialization(), device, nullptr);
    const auto model  = Package::construct_loaded_model(std::move(plan), std::move(materialized));
    device.synchronize();
    const LoadInventory inventory = Package::inventory(*model);
    const RuntimeModelView& view  = model->impl().data.runtime;
    const std::size_t expected    = kTextDevice + (features.assistant ? kAssistantObjects : 0) +
                                 (features.vision && !features.dynamic_vision ? kVisionObjects : 0);
    std::cout << "loaded assistant=" << features.assistant << " vision=" << features.vision << ": "
              << inventory.device_objects << " device objects, " << inventory.device_bytes << " B ("
              << gib(inventory.device_bytes) << " GiB) device, " << inventory.mapped_host_bytes
              << " B mapped host\n";
    expect(inventory.device_objects == expected, "loaded device object count");
    expect(inventory.device_bytes == planned, "arena use differs from the plan");
    expect(inventory.mapped_host_bytes >= kEmbeddingBytes, "mapped host bytes");
    expect(inventory.artifact_has_assistant && inventory.artifact_has_vision,
           "the artifact's optional regions were not detected");
    expect(view.assistant.has_value() == features.assistant, "assistant view presence");
    expect(view.vision.has_value() == features.vision, "Vision view presence");

    cudaPointerAttributes attributes{};
    expect(cudaPointerGetAttributes(&attributes, view.embedding.qdata) == cudaSuccess &&
               attributes.type == cudaMemoryTypeHost,
           "the token table is not page-locked host memory");
    expect(view.embedding.layout == ninfer::QuantLayout::AffineRow &&
               view.output_head.layout == ninfer::QuantLayout::AffineN8K128 &&
               view.output_head.qtype == ninfer::QType::Q4G256_F16SO &&
               view.output_head.group == 256,
           "Q4 weights are not bound in their affine layouts");
    expect_weight(reader, view.embedding, "text/embedding");
    expect_weight(reader, view.output_head, "text/output_head");
    expect_tensor(reader, view.final_norm, "text/final_norm");
    expect_weight(reader, view.sliding[0].attention.query, "text/layers/0/attention/query");
    expect_weight(reader, view.global[0].attention.gate, "text/layers/3/attention/gate");
    expect_weight(reader, view.global[12].feed_forward.down, "text/layers/51/mlp/down");
    expect_tensor(reader, view.sliding[38].post_feedforward_norm,
                  "text/layers/50/post_feedforward_norm");
    if (checkpoint) {
        expect_affine_tile(*checkpoint, view.sliding[0].attention.key,
                           "model.language_model.layers.0.self_attn.k_proj", ".weight_offset");
        expect_affine_tile(*checkpoint, view.global[12].feed_forward.down,
                           "model.language_model.layers.51.mlp.down_proj", ".weight_offset");
        expect_affine_tile(*checkpoint, view.output_head, "lm_head", ".weight_offset");
        expect_table_row(*checkpoint, view.embedding, 0);
        expect_table_row(*checkpoint, view.embedding, 200092);
    }
    if (features.assistant) {
        const auto& a = *view.assistant;
        expect_weight(reader, a.feature_projection, "assistant/feature_projection");
        expect_weight(reader, a.layers[4].projection.down, "assistant/layers/4/mlp/down");
        expect_tensor(reader, a.selector_successor_codebook,
                      "assistant/selector/successor_codebook");
        expect_weight(reader, a.layers[2].mlp_convolution_projection,
                      "assistant/layers/2/mlp_convolution/projection");
        if (assistant) {
            expect_affine_tile(*assistant, a.feature_projection, "fc", ".weight_offset");
            expect_affine_tile(*assistant, a.layers[1].projection.key, "layers.1.self_attn.k_proj",
                               ".weight_offset");
        }
    }
    if (features.vision && !features.dynamic_vision) {
        const auto& v = *view.vision;
        expect_weight(reader, v.layers[0].query, "vision/layers/0/attention/query");
        expect_weight(reader, v.layers[49].fc2, "vision/layers/49/mlp/fc2");
        expect_weight(reader, v.projection, "vision/projection");
        expect_tensor(reader, v.position_embedding, "vision/position_embedding");
        expect(v.layers[0].query.qtype == ninfer::QType::Q4G32_F16SM &&
                   v.layers[0].value.qtype == ninfer::QType::W8G32_F16S,
               "Vision formats");
        if (checkpoint) {
            expect_affine_tile(*checkpoint, v.layers[0].query,
                               "model.vision_tower.layers.0.attn.q_proj", ".weight_min");
            expect_affine_tile(*checkpoint, v.layers[17].fc1,
                               "model.vision_tower.layers.17.mlp.fc1", ".weight_min");
            expect_w8_row(*checkpoint, v.layers[0].value,
                          "model.vision_tower.layers.0.attn.v_proj");
            expect_w8_row(*checkpoint, v.layers[49].fc2, "model.vision_tower.layers.49.mlp.fc2");
        }
    }
}

std::optional<Checkpoint> checkpoint_from(const char* variable) {
    const char* root = std::getenv(variable);
    if (root == nullptr || *root == '\0' || !std::filesystem::is_directory(root)) {
        std::cout << "note: " << variable << " unset; source packing checks skipped\n";
        return std::nullopt;
    }
    return Checkpoint(root);
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_MUSE_GLIMMER_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_MUSE_GLIMMER_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        artifact::Reader reader{std::filesystem::path(weights)};
        expect(Package::resolve_weights(reader.identity()) == WeightsProfile::Int4,
               "muse-glimmer-1.5-30b/int4 did not resolve");
        expect(reader.objects().size() ==
                   kResources + kTextDevice + 1 + kAssistantObjects + kVisionObjects,
               "the artifact does not hold the complete inventory with both regions");
        expect_planes(reader);

        muse_glimmer::StartupFeatures text{};
        muse_glimmer::StartupFeatures full{
            .vision = true, .assistant = true, .assistant_draft_tokens = 15};
        muse_glimmer::StartupFeatures dynamic{.vision = true, .dynamic_vision = true};
        check_plan(reader, text, kTextDevice, 0);
        check_plan(reader, full, kTextDevice + kAssistantObjects + kVisionObjects, 0);
        check_plan(reader, dynamic, kTextDevice, kVisionObjects);

        auto checkpoint = checkpoint_from("NINFER_MUSE_GLIMMER_CHECKPOINT");
        auto assistant  = checkpoint_from("NINFER_MUSE_GLIMMER_ASSISTANT");
        load(reader, text, checkpoint, assistant);
        load(reader, full, checkpoint, assistant);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
