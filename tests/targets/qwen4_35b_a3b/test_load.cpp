// Real-artifact load of the Qwen4-35B-A3B package: the Text binding accounts for every artifact
// object, places the n-gram table in mapped host memory and everything the Text Program reads on
// the device, and a full load places each view slot on the object it names. The PLE table is
// read back through the device-visible address the Program uses.
//
// Needs NINFER_QWEN4_35B_A3B_WEIGHTS and about 21 GB of free device memory plus 10.2 GiB of
// page-locked host memory; skips otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"

#include <ninfer/targets/qwen4_35b_a3b/package.h>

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

using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;

constexpr int kSkip = 77;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

// `bytes` of device-visible memory at `device` equal the artifact payload at `offset`.
void expect_bytes(const ninfer::artifact::Reader& reader, const void* device, std::size_t offset,
                  std::size_t bytes, const std::string& name) {
    const auto payload = reader.payload(name);
    expect(offset + bytes <= payload.data.size(), name + " compared range is out of bounds");
    std::vector<std::byte> host(bytes);
    if (cudaMemcpy(host.data(), static_cast<const std::byte*>(device) + offset, bytes,
                   cudaMemcpyDefault) != cudaSuccess) {
        throw std::runtime_error("device read of " + name + " failed");
    }
    expect(std::memcmp(host.data(), payload.data.data() + offset, bytes) == 0,
           name + " view holds other bytes than its object");
}

void expect_object(const ninfer::artifact::Reader& reader, const void* device, std::size_t bytes,
                   const std::string& name) {
    expect(reader.payload(name).data.size() == bytes, name + " view size differs from its object");
    expect_bytes(reader, device, 0, std::min<std::size_t>(bytes, 1U << 16U), name);
}

void expect_tensor(const ninfer::artifact::Reader& reader, const ninfer::Tensor& tensor,
                   const std::string& name) {
    expect_object(reader, tensor.data, tensor.bytes(), name);
}

void expect_weight(const ninfer::artifact::Reader& reader, const ninfer::Weight& weight,
                   const std::string& name) {
    expect_object(reader, weight.payload, weight.payload_bytes, name);
}

double gib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        ninfer::artifact::Reader reader{std::filesystem::path(weights)};
        expect(Package::resolve_weights(reader.identity()) == WeightsProfile::GroupwiseInt,
               "groupwise-int identity resolved to the wrong profile");

        ninfer::EngineOptions options;
        std::size_t device_capacity = 0, pinned_capacity = 0;
        {
            ninfer::artifact::Binder binder(reader);
            const ArtifactLoadPlan plan = bind_artifact(binder, {}, false);
            const auto& m               = plan.materialization;
            expect(m.object_count == reader.objects().size(),
                   "binding plan does not account for every artifact object");
            expect(m.host_objects.size() == 5, "frontend resources are not all host");
            expect(m.mapped_objects.size() == 1, "only the n-gram table is mapped host memory");
            device_capacity = m.device_capacity_bytes;
            pinned_capacity = m.mapped_capacity_bytes;
            std::cout << "plan: " << m.device_objects.size() << " device objects "
                      << device_capacity << " B (" << gib(device_capacity) << " GiB), mapped "
                      << pinned_capacity << " B (" << gib(pinned_capacity) << " GiB), of "
                      << reader.objects().size() << " objects\n";
        }

        std::size_t free_before = 0, total = 0;
        if (cudaMemGetInfo(&free_before, &total) != cudaSuccess) {
            throw std::runtime_error("cudaMemGetInfo failed");
        }
        if (free_before < device_capacity + (512U << 20U)) {
            std::cout << "SKIP: " << free_before << " device bytes free, the load needs "
                      << device_capacity << '\n';
            return failures == 0 ? kSkip : 1;
        }

        ninfer::DeviceContext device(0);
        const auto started = std::chrono::steady_clock::now();
        ninfer::artifact::Binder binder(reader);
        auto plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
        auto materialized =
            ninfer::artifact::materialize(reader, plan.materialization(), device, nullptr);
        const auto stats = materialized.stats();
        const auto model = Package::construct_loaded_model(std::move(plan), std::move(materialized));
        device.synchronize();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::size_t free_after = 0;
        if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) {
            throw std::runtime_error("cudaMemGetInfo failed");
        }
        const RuntimeModelView& view = model->impl().data.runtime;
        const std::size_t arena      = view.weights_arena->capacity();
        std::cout << "loaded: " << stats.tensor_count << " tensors, arena " << arena << " B ("
                  << gib(arena) << " GiB), H2D " << stats.h2d_bytes << " B, mapped host "
                  << stats.mapped_host_bytes << " B (" << gib(stats.mapped_host_bytes)
                  << " GiB), " << seconds << " s, free VRAM " << gib(free_before) << " -> "
                  << gib(free_after) << " GiB of " << gib(total) << '\n';
        expect(arena >= stats.h2d_bytes && arena <= device_capacity,
               "weights arena does not hold the uploaded bytes");
        expect(stats.mapped_host_bytes == pinned_capacity, "mapped bytes differ from the plan");

        expect_weight(reader, view.token_embedding, "text/token_embedding");
        expect_tensor(reader, view.gdn_layers[0].attention_hc.norm,
                      "text/layers/0/attention_hc/norm");
        expect_tensor(reader, view.gdn_layers[0].attention_hc.inject,
                      "text/layers/0/attention_hc/inject");
        expect_weight(reader, view.gdn_layers[29].projection.query_key_value_z,
                      "text/layers/38/gdn/query_key_value_z");
        expect_tensor(reader, view.gdn_layers[5].projection.a_log, "text/layers/6/gdn/a_log");
        expect_weight(reader, view.qsa_layers[0].projection.query_key_gate_value,
                      "text/layers/3/attention/query_key_gate_value_index");
        expect_tensor(reader, view.qsa_layers[9].index_key_norm,
                      "text/layers/39/attention/index_key_norm");
        expect_weight(reader, view.qsa_layers[9].post_mixer.op.routed_down,
                      "text/layers/39/moe/routed_down");
        expect_weight(reader, view.qsa_layers[9].post_mixer.op.routed_gate_up,
                      "text/layers/39/moe/routed_gate_up");
        expect(view.qsa_layers[9].post_mixer.op.routed_gate_up.layout ==
                       ninfer::QuantLayout::SuperBlockK256,
               "routed gate/up is not bound as an NL4 super-block weight");
        expect_weight(reader, view.ple.key_projection, "text/ple/key_projection");
        expect_tensor(reader, view.ple.mix.conv, "text/ple/convolution");
        expect_weight(reader, view.output_head, "text/output_head");
        expect_tensor(reader, view.final_mixer.norm, "text/final_mixer/norm");
        expect(view.final_mixer.inject.data == nullptr, "the final mixer has an inject matrix");

        // The index projection is the fused parent's last 640 rows: W8G32 rows of 64 groups, 32
        // code bytes and one binary16 scale per group, in two row-split planes.
        const auto& qsa            = view.qsa_layers[0].projection;
        const std::size_t parent_rows = TextConfig::qkgv_rows;
        expect(qsa.query_key_gate_value.n == TextConfig::qkgv_rows &&
                   qsa.index.n == TextConfig::index_rows,
               "fused QSA row views have the wrong heights");
        expect(static_cast<const std::byte*>(qsa.index.qdata) ==
                       static_cast<const std::byte*>(qsa.query_key_gate_value.qdata) +
                           parent_rows * 64 * 32 &&
                   static_cast<const std::byte*>(qsa.index.scales) ==
                       static_cast<const std::byte*>(qsa.query_key_gate_value.scales) +
                           parent_rows * 64 * 2,
               "index rows do not follow the attention rows in the fused parent");

        // The mapped table through its device-visible address: first and last records.
        const ninfer::ops::PleRowTable& table = view.ple.table;
        const std::size_t record = table.bytes / static_cast<std::size_t>(table.rows);
        expect(table.bytes == reader.payload("text/ple/table").data.size(),
               "PLE table size differs from its object");
        expect_bytes(reader, table.records, 0, 1U << 16U, "text/ple/table");
        expect_bytes(reader, table.records, table.bytes - 64 * record, 64 * record,
                     "text/ple/table");
        cudaPointerAttributes attributes{};
        expect(cudaPointerGetAttributes(&attributes, table.records) == cudaSuccess &&
                   attributes.type == cudaMemoryTypeHost,
               "PLE table is not page-locked host memory");
        std::cout << "PLE table: " << table.rows << " rows x " << record << " B, mapped host\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
