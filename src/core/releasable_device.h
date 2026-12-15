#pragma once

#include <cstddef>
#include <memory>

namespace ninfer {

// Device memory at a virtual address reserved for the buffer's lifetime, whose physical pages can
// be released and committed again. Release discards the contents; the owner rewrites them after
// commit. Kernels and graphs may keep the address across a release, but nothing may access the
// range until commit() returns.
class ReleasableDeviceBuffer {
public:
    // Reserves the range on `device` and commits it.
    ReleasableDeviceBuffer(int device, std::size_t bytes);
    ~ReleasableDeviceBuffer();

    ReleasableDeviceBuffer(const ReleasableDeviceBuffer&)            = delete;
    ReleasableDeviceBuffer& operator=(const ReleasableDeviceBuffer&) = delete;

    [[nodiscard]] void* data() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool committed() const noexcept;

    // The caller has finished every device access to the range.
    void release() noexcept;
    // Throws std::runtime_error when the device cannot back the range; the buffer stays released.
    void commit();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
