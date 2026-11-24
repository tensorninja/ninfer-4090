#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <span>

namespace ninfer {

// One contiguous device range to stage into L2.
struct L2PrefetchRange {
    const void* data  = nullptr;
    std::size_t bytes = 0;
};

inline constexpr std::size_t kL2PrefetchMaxRanges = 8;

// Asks L2 to fetch every 128-byte line of `ranges` from DRAM, ahead of a bandwidth-bound reader,
// so the transfer overlaps latency-bound work that leaves DRAM idle. It is a cache hint: it
// writes nothing and reads nothing back, so its completion orders no data and it never changes a
// result. Lines the reader requests before their prefetch lands are fetched once, by whichever
// request comes first.
//
// The launch uses three CTAs on purpose. On sm_89 (RTX 4090) a few CTAs keep DRAM busy, and more
// issuers make the memory system drop prefetches: a 40 MiB range with a 20 us head start lost
// about 70% of its benefit at 32 CTAs. Inkling decode was fastest at three CTAs (3-6 tried).
void l2_prefetch(std::span<const L2PrefetchRange> ranges, cudaStream_t stream);

} // namespace ninfer
