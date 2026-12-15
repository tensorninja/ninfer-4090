#pragma once

#include "artifact/reader.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

enum class TensorPlacement : std::uint8_t {
    Device,
    PinnedHost,
    // Page-locked host memory mapped into the device address space; kernels read it over PCIe.
    MappedHost,
    // Device memory with an immutable page-locked host copy; the device memory can be released
    // and restored from the copy at the same address.
    ReleasableDevice,
    ValidateOnly,
};

struct ObjectHandle {
    std::size_t index = 0;
};

struct DeviceMaterialization {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 0;
};

struct HostMaterialization {
    ObjectHandle object;
};

struct MaterializationPlan {
    std::size_t object_count            = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::uint64_t pinned_capacity_bytes = 0;
    std::uint64_t mapped_capacity_bytes = 0;
    std::uint64_t releasable_capacity_bytes = 0;
    std::vector<DeviceMaterialization> pinned_objects;
    std::vector<DeviceMaterialization> mapped_objects;
    std::vector<DeviceMaterialization> device_objects;
    std::vector<DeviceMaterialization> releasable_objects;
    std::vector<HostMaterialization> host_objects;
    bool expose_weights = false;
};

class Binder {
public:
    explicit Binder(const Reader& reader);

    [[nodiscard]] bool has_object(std::string_view name) const noexcept;
    // The stored format of a tensor object, for targets whose contract admits more than one.
    [[nodiscard]] NumericFormat tensor_format(std::string_view name) const;

    ObjectHandle require_tensor(std::string_view name, NumericFormat format, StorageLayout layout,
                                std::span<const std::uint64_t> shape);
    ObjectHandle require_resource(std::string_view name, ResourceEncoding encoding);

    const ObjectDescriptor& descriptor(ObjectHandle handle) const;
    PayloadSpan payload(ObjectHandle handle) const;
    void materialize_tensor(ObjectHandle handle, TensorPlacement placement);
    void retain_on_host(ObjectHandle handle);
    void validate_only(ObjectHandle handle);
    MaterializationPlan finish();

private:
    ObjectHandle find_unconsumed(std::string_view name);

    const Reader& reader_;
    std::vector<bool> consumed_;
    std::vector<bool> planned_;
    MaterializationPlan materialization_;
};

} // namespace ninfer::artifact
