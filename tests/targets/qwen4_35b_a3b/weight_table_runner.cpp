#include "artifact/sha256.h"
#include "ninfer/engine.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

std::string_view dtype_name(ninfer::WeightDtype dtype) {
    using enum ninfer::WeightDtype;
    switch (dtype) {
    case BF16:
        return "BF16";
    case FP32:
        return "F32";
    case I32:
        return "I32";
    case F16:
        return "F16";
    case I8:
        return "I8";
    case U8:
        return "U8";
    }
    throw std::logic_error("unknown weight dtype");
}

std::string plane_hash(const ninfer::WeightObject& weight, const ninfer::WeightPlane& plane,
                       std::span<std::byte> buffer) {
    const auto rows = plane.shape.size() < 2 ? 1 : plane.shape.front();
    if (plane.offset_bytes > weight.bytes || !rows ||
        plane.row_pitch_bytes > (weight.bytes - plane.offset_bytes) / rows) {
        throw std::runtime_error("plane outside " + weight.name);
    }
    std::span<const std::byte> data(weight.base + plane.offset_bytes, rows * plane.row_pitch_bytes);
    ninfer::artifact::Sha256 hash;
    if (weight.placement == ninfer::WeightPlacement::MappedHost) {
        hash.update(data);
    } else {
        while (!data.empty()) {
            const auto chunk = buffer.first(std::min(data.size(), buffer.size()));
            const auto status =
                cudaMemcpy(chunk.data(), data.data(), chunk.size(), cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
            hash.update(chunk);
            data = data.subspan(chunk.size());
        }
    }
    return ninfer::artifact::sha256_hex(hash.finish());
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) { throw std::invalid_argument("expected one .ninfer path"); }
        ninfer::EngineOptions options;
        options.artifact_path = argv[1];
        options.vision_mode   = ninfer::VisionMode::Off;
        ninfer::Engine engine(options);
        std::vector<std::byte> buffer(16 << 20);
        auto objects = nlohmann::json::array();
        for (const auto& weight : engine.weight_table()) {
            auto planes = nlohmann::json::array();
            for (const auto& p : weight.planes) {
                planes.push_back({{"suffix", p.suffix},
                                  {"dtype", dtype_name(p.dtype)},
                                  {"shape", p.shape},
                                  {"offset", p.offset_bytes},
                                  {"pitch", p.row_pitch_bytes},
                                  {"sha256", plane_hash(weight, p, buffer)}});
            }
            objects.push_back({{"name", weight.name},
                               {"shape", weight.shape},
                               {"format", weight.format},
                               {"mapped", weight.placement == ninfer::WeightPlacement::MappedHost},
                               {"bytes", weight.bytes},
                               {"planes", std::move(planes)}});
        }
        const auto fingerprint =
            ninfer::artifact::sha256_hex(engine.load_summary().artifact_fingerprint);
        std::cout << nlohmann::json{{"sha256", fingerprint}, {"objects", std::move(objects)}}
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
