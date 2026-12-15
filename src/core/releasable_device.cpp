#include "core/releasable_device.h"

#include <cuda.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer {
namespace {

// Physical memory is committed in chunks of this size, so a commit needs no contiguous free
// block as large as the whole range.
constexpr std::size_t kChunkBytes = std::size_t{1} << 30;

void check(CUresult status, const char* op) {
    if (status == CUDA_SUCCESS) { return; }
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(op) + ": " + (message ? message : "CUDA driver error"));
}

} // namespace

struct ReleasableDeviceBuffer::Impl {
    CUmemAllocationProp prop{};
    CUdeviceptr base     = 0;
    std::size_t bytes    = 0;
    std::size_t reserved = 0;
    std::vector<std::size_t> mapped; // byte size of each mapped chunk, in address order

    void unmap() noexcept {
        std::size_t offset = 0;
        for (const std::size_t size : mapped) {
            cuMemUnmap(base + offset, size);
            offset += size;
        }
        mapped.clear();
    }

    ~Impl() {
        unmap();
        if (base) { cuMemAddressFree(base, reserved); }
    }
};

ReleasableDeviceBuffer::ReleasableDeviceBuffer(int device, std::size_t bytes)
    : impl_(std::make_unique<Impl>()) {
    if (bytes == 0) { throw std::invalid_argument("releasable device buffer must be nonempty"); }
    auto& v                 = *impl_;
    v.prop.type             = CU_MEM_ALLOCATION_TYPE_PINNED;
    v.prop.location.type    = CU_MEM_LOCATION_TYPE_DEVICE;
    v.prop.location.id      = device;
    std::size_t granularity = 0;
    check(cuMemGetAllocationGranularity(&granularity, &v.prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "get releasable granularity");
    v.bytes    = bytes;
    v.reserved = (bytes + granularity - 1) / granularity * granularity;
    check(cuMemAddressReserve(&v.base, v.reserved, 0, 0, 0), "reserve releasable address space");
    commit();
}

ReleasableDeviceBuffer::~ReleasableDeviceBuffer() = default;

void* ReleasableDeviceBuffer::data() const noexcept { return reinterpret_cast<void*>(impl_->base); }

std::size_t ReleasableDeviceBuffer::size() const noexcept { return impl_->bytes; }

bool ReleasableDeviceBuffer::committed() const noexcept { return !impl_->mapped.empty(); }

void ReleasableDeviceBuffer::release() noexcept { impl_->unmap(); }

void ReleasableDeviceBuffer::commit() {
    auto& v = *impl_;
    if (!v.mapped.empty()) { return; }
    CUmemAccessDesc access{};
    access.location = v.prop.location;
    access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    try {
        for (std::size_t offset = 0; offset < v.reserved; offset += kChunkBytes) {
            const std::size_t size = std::min(kChunkBytes, v.reserved - offset);
            CUmemGenericAllocationHandle handle;
            check(cuMemCreate(&handle, size, &v.prop, 0), "allocate releasable device memory");
            const CUresult mapped = cuMemMap(v.base + offset, size, 0, handle, 0);
            // The mapping keeps the physical allocation alive; unmapping frees it.
            cuMemRelease(handle);
            check(mapped, "map releasable device memory");
            v.mapped.push_back(size);
            check(cuMemSetAccess(v.base + offset, size, &access, 1), "set releasable access");
        }
    } catch (...) {
        v.unmap();
        throw;
    }
}

} // namespace ninfer
