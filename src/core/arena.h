#pragma once

#include "core/dtype.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <span>

namespace ninfer {

struct DeviceSpan {
    void* data        = nullptr;
    std::size_t bytes = 0;
};

// Owning device allocation for long-lived buffers. DeviceArena remains the
// suballocation primitive for workspaces; this type owns exactly one cudaMalloc.
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t size_bytes);
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void fill(int byte_value = 0);
    void copy_from_host(const void* source, std::size_t count, std::size_t byte_offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t byte_offset = 0) const;

    // Raw access is intentional: Tensor and Weight are non-owning views.
    void* p           = nullptr;
    std::size_t bytes = 0;

private:
    void require_range(std::size_t byte_offset, std::size_t count, const char* operation) const;
};

class DeviceArena {
public:
    class Scope {
    public:
        ~Scope() noexcept;

        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&&) = delete;

    private:
        friend class DeviceArena;

        explicit Scope(DeviceArena& arena) noexcept;

        DeviceArena* arena_       = nullptr;
        std::size_t saved_offset_ = 0;
    };

    // Lowers the end allocations may reach until destroyed; the bytes above it stay untouched.
    class Limit {
    public:
        ~Limit() noexcept;

        Limit(const Limit&)            = delete;
        Limit& operator=(const Limit&) = delete;
        Limit(Limit&& other) noexcept;
        Limit& operator=(Limit&&) = delete;

    private:
        friend class DeviceArena;

        Limit(DeviceArena& arena, std::size_t end) noexcept;

        DeviceArena* arena_    = nullptr;
        std::size_t saved_end_ = 0;
    };

    explicit DeviceArena(std::size_t capacity_bytes);
    // Non-owning arena over an already allocated device region.
    explicit DeviceArena(DeviceSpan storage);
    ~DeviceArena();

    DeviceArena(const DeviceArena&)            = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&& other) noexcept;
    DeviceArena& operator=(DeviceArena&& other) noexcept;

    DeviceSpan alloc_bytes(std::size_t bytes, std::size_t align = 256);
    Tensor alloc(DType dtype, std::initializer_list<std::int32_t> shape, std::size_t align = 256);
    [[nodiscard]] Scope scope() noexcept;
    // Throws std::invalid_argument when `end` exceeds the current limit or lies below used().
    [[nodiscard]] Limit limit(std::size_t end);
    void reset() noexcept;

    void* base() const noexcept;
    std::size_t used() const noexcept;
    std::size_t capacity() const noexcept;
    std::size_t peak_used() const noexcept;
    void reset_peak() noexcept;

private:
    void* base_       = nullptr;
    std::size_t cap_  = 0;
    std::size_t end_  = 0; // allocation limit, at most cap_
    std::size_t off_  = 0;
    std::size_t peak_ = 0;
    bool owns_        = true;
};

class PinnedHostBuffer {
public:
    explicit PinnedHostBuffer(std::size_t size_bytes);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    void* data() const noexcept;
    std::size_t size() const noexcept;

private:
    void* data_       = nullptr;
    std::size_t size_ = 0;
};

// CPU-writable pinned storage with a stable CUDA address. Keep it alive (and do not
// modify it on the host) until all stream/graph consumers have finished.
class MappedPinnedHostBuffer {
public:
    // `fill` writes the initial contents into pageable memory before the pages are locked, so
    // the page faults of a multi-GiB buffer happen inside it, where its caller can report
    // progress. Bytes `fill` leaves unwritten are zero.
    explicit MappedPinnedHostBuffer(std::size_t bytes,
                                    const std::function<void(std::span<std::byte>)>& fill = {});
    ~MappedPinnedHostBuffer();
    MappedPinnedHostBuffer(const MappedPinnedHostBuffer&)            = delete;
    MappedPinnedHostBuffer& operator=(const MappedPinnedHostBuffer&) = delete;
    MappedPinnedHostBuffer(MappedPinnedHostBuffer&&) noexcept;
    MappedPinnedHostBuffer& operator=(MappedPinnedHostBuffer&&) noexcept;

    void* data() const noexcept { return host_; }

    void* device_data() const noexcept { return device_; }

    std::size_t size() const noexcept { return bytes_; }

private:
    void release() noexcept;

    void* host_        = nullptr;
    void* device_      = nullptr;
    std::size_t bytes_ = 0;
};

using WorkspaceArena = DeviceArena;

} // namespace ninfer
