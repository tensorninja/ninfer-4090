#include "core/paged_kv_tail.h"

#include <cuda.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer {
namespace {
void check(CUresult status, const char* op) {
    if (status == CUDA_SUCCESS) { return; }
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(op) + ": " + (message ? message : "CUDA driver error"));
}

struct Address {
    CUdeviceptr base  = 0;
    std::size_t bytes = 0;

    void reserve(std::size_t size) {
        check(cuMemAddressReserve(&base, size, 0, 0, 0), "reserve KV address space");
        bytes = size;
    }

    ~Address() {
        if (base) { cuMemAddressFree(base, bytes); }
    }
};

struct Range {
    std::size_t start, size;
};

CUmemAllocationProp device_properties() {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    check(cuCtxGetDevice(&prop.location.id), "get KV device");
    return prop;
}

// Finds the fewest trailing page groups whose whole VMM chunks hold `requested` bytes, leaving at
// least `min_prompt_pages` groups below them. Returns false when the pool is too small.
bool plan_tail(const PagedKVPoolLayout& layout, std::size_t requested,
               std::uint32_t min_prompt_pages, std::size_t gran, std::vector<Range>& ranges,
               std::uint32_t& pages) {
    auto up          = [gran](std::size_t n) { return (n + gran - 1) / gran * gran; };
    const auto count = layout.spec.page_group_count;
    auto collect     = [&](std::uint32_t tail) {
        ranges.clear();
        std::size_t total = 0;
        for (const auto& plane : layout.planes) {
            // Head-major slabs have one disjoint suffix per head. Do not include rounding
            // fragments that may contain another head, live low pages, or non-KV state.
            const int slabs   = layout.spec.plane_order == PagedKVPlaneOrder::PageMajor
                                    ? 1
                                    : plane.spec.head_extent;
            const auto stride = plane.storage.region.bytes / slabs;
            for (int i = 0; i < slabs; ++i) {
                const auto end   = plane.storage.region.offset + (i + 1) * stride;
                const auto start = up(end - (stride / count) * tail);
                const auto limit = end / gran * gran;
                if (limit <= start) { continue; }
                const auto size = std::min(limit - start, up(requested) - total);
                ranges.push_back({start, size});
                total += size;
                if (total >= requested) { return true; }
            }
        }
        return false;
    };
    std::uint32_t lo = 1, hi = count;
    while (lo < hi) {
        auto mid = lo + (hi - lo) / 2;
        if (collect(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (count - lo < min_prompt_pages || !collect(lo)) { return false; }
    pages = lo;
    return true;
}
} // namespace

struct PagedKVTailBacking::Impl {
    Address persistent, alias;
    std::vector<std::pair<CUdeviceptr, std::size_t>> mappings;
    std::uint32_t pages = 0;

    ~Impl() {
        for (auto [address, bytes] : mappings) { cuMemUnmap(address, bytes); }
    }
};

std::size_t PagedKVTailBacking::allocation_granularity() {
    auto prop = device_properties();
    std::size_t gran;
    check(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "get KV granularity");
    return gran;
}

PagedKVTailBacking::PagedKVTailBacking(std::size_t bytes, const PagedKVPoolLayout& layout,
                                       std::size_t requested, std::uint32_t min_prompt_pages) {
    if (!requested) { return; }
    impl_           = std::make_unique<Impl>();
    auto& v         = *impl_;
    auto prop       = device_properties();
    const auto gran = allocation_granularity();
    auto up         = [gran](std::size_t n) { return (n + gran - 1) / gran * gran; };
    std::vector<Range> ranges;
    if (!plan_tail(layout, requested, min_prompt_pages, gran, ranges, v.pages)) {
        throw std::invalid_argument(
            "dynamic Vision needs more KV capacity for its lease and an image prompt");
    }
    v.persistent.reserve(up(bytes));
    v.alias.reserve(up(requested));
    v.mappings.reserve(3 * ranges.size() + 1);
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    auto map        = [&](CUdeviceptr addr, std::size_t n, CUmemGenericAllocationHandle h) {
        check(cuMemMap(addr, n, 0, h, 0), "map KV backing");
        v.mappings.emplace_back(addr, n);
        check(cuMemSetAccess(addr, n, &access, 1), "set KV access");
    };
    std::size_t offset = 0, alias_offset = 0;
    auto chunk = [&](std::size_t n, bool alias) {
        if (!n) { return; }
        CUmemGenericAllocationHandle h;
        check(cuMemCreate(&h, n, &prop, 0), "allocate KV backing");
        try {
            map(v.persistent.base + offset, n, h);
            if (alias) {
                map(v.alias.base + alias_offset, n, h);
                alias_offset += n;
            }
        } catch (...) {
            cuMemRelease(h);
            throw;
        }
        check(cuMemRelease(h), "release KV backing handle");
        offset += n;
    };
    for (auto r : ranges) {
        chunk(r.start - offset, false);
        chunk(r.size, true);
    }
    chunk(v.persistent.bytes - offset, false);
}

bool PagedKVTailBacking::fits(const PagedKVPoolLayout& layout, std::size_t alias_bytes,
                              std::uint32_t min_prompt_pages) {
    if (!alias_bytes) { return true; }
    std::vector<Range> ranges;
    std::uint32_t pages = 0;
    return plan_tail(layout, alias_bytes, min_prompt_pages, allocation_granularity(), ranges,
                     pages);
}

PagedKVTailBacking::~PagedKVTailBacking() = default;

DeviceArena PagedKVTailBacking::persistent_arena(std::size_t bytes) const {
    return impl_ ? DeviceArena(DeviceSpan{reinterpret_cast<void*>(impl_->persistent.base), bytes})
                 : DeviceArena(bytes);
}

DeviceSpan PagedKVTailBacking::alias() const noexcept {
    return impl_ ? DeviceSpan{reinterpret_cast<void*>(impl_->alias.base), impl_->alias.bytes}
                 : DeviceSpan{};
}

std::uint32_t PagedKVTailBacking::tail_pages() const noexcept { return impl_ ? impl_->pages : 0; }
} // namespace ninfer
