#pragma once

#include "core/paged_kv_cache.h"

#include <memory>

namespace ninfer {

// Physical backing for a persistent arena with a second contiguous VA over whole VMM chunks
// inside the main KV pool's last page groups. Both views retain their addresses for the Program's
// lifetime. The caller may access the alias only while it owns those page groups.
class PagedKVTailBacking {
public:
    static std::size_t allocation_granularity(); // current device, same property as the backing

    static std::size_t padding(std::size_t bytes, std::size_t gran) {
        return (gran - bytes % gran) % gran;
    }

    // Whether the constructor would find a tail for `alias_bytes`, without reserving anything.
    static bool fits(const PagedKVPoolLayout& layout, std::size_t alias_bytes,
                     std::uint32_t min_prompt_pages = 1);

    PagedKVTailBacking(std::size_t persistent_bytes, const PagedKVPoolLayout& layout,
                       std::size_t alias_bytes, std::uint32_t min_prompt_pages = 1);
    ~PagedKVTailBacking();
    DeviceArena persistent_arena(std::size_t bytes) const;
    DeviceSpan alias() const noexcept;
    std::uint32_t tail_pages() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
