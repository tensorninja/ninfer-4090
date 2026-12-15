#pragma once

#include "artifact/binder.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/releasable_device.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

struct LoadProgress {
    std::function<void(std::string_view, std::uint64_t, std::uint64_t)> callback;
};

struct MaterializationStats {
    std::uint64_t file_bytes              = 0;
    std::uint64_t h2d_bytes               = 0;
    std::uint64_t device_capacity_bytes   = 0;
    std::uint64_t retained_resource_bytes = 0;
    std::uint64_t peak_staging_bytes      = 0;
    std::uint64_t mapped_host_bytes       = 0;
    std::uint64_t releasable_bytes        = 0;
    std::size_t tensor_count              = 0;
    std::size_t resource_count            = 0;
    double upload_seconds                 = 0.0;
};

WeightObject describe_weight(const TensorDescriptor& tensor, WeightPlacement placement,
                             const std::byte* base, const std::byte* host_copy = nullptr);

class MaterializedArtifact {
public:
    MaterializedArtifact()                                           = default;
    ~MaterializedArtifact()                                          = default;
    MaterializedArtifact(MaterializedArtifact&&) noexcept            = default;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept = default;
    MaterializedArtifact(const MaterializedArtifact&)                = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&)     = delete;

    void* device_data(ObjectHandle handle) const;
    std::span<const std::byte> resource_bytes(ObjectHandle handle) const;
    std::vector<std::byte> take_resource_bytes(ObjectHandle handle);

    const MaterializationStats& stats() const noexcept { return stats_; }
    std::span<const WeightObject> weight_table() const noexcept { return weights_; }

    DeviceArena& device_arena();

    const PinnedHostBuffer* pinned_tensors() const noexcept { return pinned_.get(); }

    // Reconstruct non-owning typed device views at a Program-specific upload destination.
    MaterializedArtifact pinned_views(DeviceSpan destination) const;

    // ReleasableDevice tensors: device bytes and whether they are currently backed. Release
    // requires that no device work reads them; restore re-uploads the immutable host copy to the
    // same addresses and throws, still released, when the device lacks memory.
    std::uint64_t releasable_bytes() const noexcept;
    bool releasable_resident() const noexcept;
    void release_releasable() noexcept;
    void restore_releasable(cudaStream_t stream);

private:
    friend MaterializedArtifact materialize(const Reader&, const MaterializationPlan&,
                                            DeviceContext&, LoadProgress*);

    struct ObjectStorage {
        void* device = nullptr;
        std::vector<std::byte> resource;
    };

    std::unique_ptr<DeviceArena> device_arena_;
    std::unique_ptr<PinnedHostBuffer> pinned_;
    std::vector<DeviceMaterialization> pinned_objects_;
    // Mapped-host tensors resolve through device_data() to their device-visible address.
    std::unique_ptr<MappedPinnedHostBuffer> mapped_;
    // ReleasableDevice tensors at the same offsets in both.
    std::unique_ptr<MappedPinnedHostBuffer> releasable_host_;
    std::unique_ptr<ReleasableDeviceBuffer> releasable_device_;
    std::vector<ObjectStorage> objects_;
    WeightTable weights_;
    MaterializationStats stats_;
};

MaterializedArtifact materialize(const Reader& reader, const MaterializationPlan& plan,
                                 DeviceContext& device, LoadProgress* progress = nullptr);

} // namespace ninfer::artifact
