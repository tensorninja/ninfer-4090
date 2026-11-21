// Real-artifact load of the Inkling 2 Mini package: every feature subset binds and accounts for
// the whole artifact, a full load places each view slot on the object it names, and the Engine
// refuses at the Program boundary after validating the load.
//
// Needs NINFER_INKLING2_MINI_WEIGHTS and about 20 GB of free device memory; skips otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "ninfer/engine.h"
#include "targets/inkling2_mini/impl/load/bindings.h"

#include <ninfer/targets/inkling2_mini/package.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::targets::inkling2::StartupFeatures;
using ninfer::targets::inkling2_mini::Package;
using namespace ninfer::targets::inkling2_mini::detail;

constexpr int kSkip = 77;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::size_t bound_bytes(const ninfer::artifact::Reader& reader, StartupFeatures features,
                        std::size_t* device_objects) {
    ninfer::artifact::Binder binder(reader);
    const ArtifactLoadPlan plan = bind_artifact(binder, features);
    expect(plan.materialization.object_count == reader.objects().size(),
           "binding plan does not account for every artifact object");
    expect(plan.materialization.host_objects.size() == 7, "frontend resources are not all host");
    expect(plan.bindings.device_objects.size() == plan.materialization.device_objects.size(),
           "view handles and device placements disagree");
    *device_objects = plan.materialization.device_objects.size();
    return plan.materialization.device_capacity_bytes;
}

// The device bytes of a view slot equal its named artifact object, compared over a prefix.
void expect_object(const ninfer::artifact::Reader& reader, const void* device, std::size_t bytes,
                   const std::string& name) {
    const auto payload = reader.payload(name);
    expect(payload.data.size() == bytes, name + " view size differs from its object");
    const std::size_t compared = std::min<std::size_t>(bytes, 1U << 16U);
    std::vector<std::byte> host(compared);
    if (cudaMemcpy(host.data(), device, compared, cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("device read of " + name + " failed");
    }
    expect(std::memcmp(host.data(), payload.data.data(), compared) == 0,
           name + " view holds other bytes than its object");
}

void expect_tensor(const ninfer::artifact::Reader& reader, const ninfer::Tensor& tensor,
                   const std::string& name) {
    expect_object(reader, tensor.data, tensor.bytes(), name);
}

void expect_weight(const ninfer::artifact::Reader& reader, const ninfer::Weight& weight,
                   const std::string& name) {
    expect_object(reader, weight.payload, weight.payload_bytes, name);
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_INKLING2_MINI_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_INKLING2_MINI_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        const std::filesystem::path path(weights);
        ninfer::artifact::Reader reader(path);
        expect(Package::resolve_weights(reader.identity()) == WeightsProfile::Native,
               "native identity resolved to the wrong profile");

        std::size_t text_objects = 0, dspark_objects = 0, vision_objects = 0, all_objects = 0;
        const std::size_t text   = bound_bytes(reader, {}, &text_objects);
        const std::size_t dspark = bound_bytes(reader, {.dspark = true}, &dspark_objects);
        const std::size_t vision = bound_bytes(reader, {.vision = true}, &vision_objects);
        const std::size_t all = bound_bytes(reader, {.vision = true, .dspark = true}, &all_objects);
        expect(text < dspark && text < vision && dspark < all && vision < all,
               "optional regions do not add device bytes");
        expect(all - text == (dspark - text) + (vision - text),
               "region byte accounting is not additive");
        expect(all_objects == dspark_objects + vision_objects - text_objects,
               "region object accounting is not additive");
        std::cout << "bound: text " << text_objects << " objects " << text << " B, +dspark "
                  << dspark - text << " B, +vision " << vision - text << " B, all " << all_objects
                  << " objects " << all << " B\n";

        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            throw std::runtime_error("cudaMemGetInfo failed");
        }
        if (free_bytes < all + (512U << 20U)) {
            std::cout << "SKIP: " << free_bytes << " device bytes free, the load needs " << all
                      << '\n';
            return failures == 0 ? kSkip : 1;
        }

        {
            ninfer::DeviceContext device(0);
            const StartupFeatures features{.vision = true, .dspark = true};
            const auto started = std::chrono::steady_clock::now();
            ninfer::artifact::Binder binder(reader);
            auto plan = Package::plan_load(binder, features, WeightsProfile::Native);
            auto materialized =
                ninfer::artifact::materialize(reader, plan.materialization(), device, nullptr);
            const auto stats = materialized.stats();
            const auto model =
                Package::construct_loaded_model(std::move(plan), std::move(materialized));
            device.synchronize();
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            const LoadInventory inventory = Package::inventory(*model);
            std::cout << "loaded: " << stats.tensor_count << " tensors, " << stats.h2d_bytes
                      << " H2D bytes, arena " << inventory.device_bytes << " B, " << seconds
                      << " s\n";
            expect(inventory.device_objects == all_objects, "loaded object count differs");
            expect(inventory.device_bytes >= stats.h2d_bytes && inventory.device_bytes <= all,
                   "weights arena does not hold the uploaded bytes");
            expect(inventory.artifact_has_dspark && inventory.artifact_has_vision,
                   "artifact regions not detected");
            expect(inventory.features == features, "load did not keep its features");
            expect(inventory.vocabulary == 200058, "tokenizer vocabulary is not the token domain");

            const RuntimeModelView& view = model->impl().data.runtime;
            expect_tensor(reader, view.embedding_norm, "text/embed_norm/weight");
            expect_tensor(reader, view.sliding[0].post_mixer.router_bias,
                          "text/layers/0/mlp/gate/bias");
            expect_tensor(reader, view.global[0].key_conv_static_taps,
                          "text/layers/5/attn/k_sconv/static_w");
            expect_weight(reader, view.global[3].projection.value_taps,
                          "text/layers/23/attn/v_sconv/weight_proj");
            expect_tensor(reader, view.global[3].post_mixer.down.scales,
                          "text/layers/23/mlp/experts/w2_weight_scale");
            expect_tensor(reader, view.sliding[0].post_mixer.gate_up.denominator,
                          "text/layers/0/mlp/experts/w13_weight_outer_scale_denominator");
            expect_tensor(reader, view.controllers[11].streams[3].gain,
                          "text/layers/17/controllers/mlp/gain_weight");
            expect_tensor(reader, view.queries.output, "text/attn_res/output_query");
            expect_weight(reader, view.unembed, "text/unembed/weight");
            expect_tensor(reader, view.dspark->hidden_out_bias,
                          "dspark/markov_head/hidden_out/bias");
            expect_weight(reader, view.vision->projection_out, "vision/proj_out/weight");
        }

        ninfer::EngineOptions options;
        options.artifact_path = path;
        try {
            ninfer::Engine engine(options);
            expect(false, "Engine served a target without a Program");
        } catch (const std::runtime_error& error) {
            const std::string message = error.what();
            expect(message.find("no Program") != std::string::npos,
                   "Engine refused for another reason: " + message);
            std::cout << "engine: " << message << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
