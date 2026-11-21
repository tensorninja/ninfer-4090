#include "artifact/reader.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer::artifact;
using Json = nlohmann::json;

void check_artifact(const std::filesystem::path& path) {
    Reader reader(path);
    if (reader.identity() != ArtifactIdentity{"inkling-2-mini", "native"}) {
        throw std::runtime_error("expected inkling-2-mini/native");
    }
    const auto report = Json::parse(std::ifstream(path.string() + ".conversion.json"));
    std::ostringstream hex;
    for (const auto byte : reader.content_fingerprint()) {
        hex << std::hex << std::setw(2) << std::setfill('0') << unsigned(byte);
    }
    if (hex.str() != report.at("artifact").at("sha256").get<std::string>()) {
        throw std::runtime_error("reader fingerprint differs from full-file hashlib SHA-256");
    }

    std::set<std::string> expected;
    for (const auto& [suffix, length] :
         std::initializer_list<std::pair<std::string_view, std::uint64_t>>{
             {"tokenizer.json", 26178678},
             {"tokenizer_config.json", 13235},
             {"special_tokens_map.json", 529},
             {"chat_template.jinja", 6868},
             {"generation_config.json", 98},
             {"processor_config.json", 461},
             {"tiktoken/tokenizer.model", 3386494}}) {
        auto name       = "frontend/" + std::string(suffix);
        const auto* obj = reader.find(name);
        const auto* r   = obj ? std::get_if<ResourceDescriptor>(obj) : nullptr;
        if (!r || r->encoding != ResourceEncoding::RawBytesV1 || r->bytes != length) {
            throw std::runtime_error("unexpected resource descriptor: " + name);
        }
        expected.insert(name);
    }

    const auto table = Json::parse(std::ifstream(std::filesystem::path(NINFER_SOURCE_DIR) /
                                                 "tools/convert/inkling2_mini/bindings.json"));
    for (const auto& group : table) {
        for (const auto& [pattern, signature] : group.at("tensors").items()) {
            if ((pattern.starts_with("dspark/") &&
                 !report.at("arguments").at("dspark").get<bool>()) ||
                (pattern.starts_with("vision/") &&
                 !report.at("arguments").at("vision").get<bool>())) {
                continue;
            }
            const auto format = signature.at(0).get<std::string>();
            const auto layout = format == "FP32" || format == "BF16"
                                    ? StorageLayout::ContiguousLeV1
                                    : StorageLayout::ExpertPlaneRowMajorV1;
            for (const auto& index : group.at("indices")) {
                auto name = pattern;
                if (auto pos = name.find('#'); pos != std::string::npos) {
                    name.replace(pos, 1, std::to_string(index.get<int>()));
                }
                const auto* obj    = reader.find(name);
                const auto* tensor = obj ? std::get_if<TensorDescriptor>(obj) : nullptr;
                if (!tensor || format_name(tensor->format) != format || tensor->layout != layout ||
                    tensor->shape != signature.at(2).get<std::vector<std::uint64_t>>()) {
                    throw std::runtime_error("unexpected tensor descriptor: " + name);
                }
                expected.insert(name);
            }
        }
    }
    if (reader.objects().size() != expected.size()) {
        throw std::runtime_error("unexpected extra objects");
    }
    std::cout << expected.size() << " descriptors; SHA-256 " << hex.str() << '\n';
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_INKLING2_MINI_WEIGHTS");
    if (!path || !*path) { return 77; }
    try {
        check_artifact(path);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
