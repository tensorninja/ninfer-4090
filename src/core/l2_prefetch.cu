#include "core/l2_prefetch.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer {
namespace {

constexpr std::size_t kLineBytes = 128;
constexpr int kCtas              = 3;
constexpr int kThreads           = 128;

struct PrefetchRanges {
    const char* data[kL2PrefetchMaxRanges];
    std::uint64_t lines[kL2PrefetchMaxRanges];
    int count;
};

__global__ void __launch_bounds__(kThreads) l2_prefetch_kernel(PrefetchRanges ranges) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    const std::uint64_t first  = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int r = 0; r < ranges.count; ++r) {
        const char* base = ranges.data[r];
        for (std::uint64_t line = first; line < ranges.lines[r]; line += stride) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(base + line * kLineBytes));
        }
    }
}

} // namespace

void l2_prefetch(std::span<const L2PrefetchRange> ranges, cudaStream_t stream) {
    if (ranges.size() > kL2PrefetchMaxRanges) {
        throw std::invalid_argument("l2_prefetch takes at most 8 ranges");
    }
    PrefetchRanges packed{};
    for (const L2PrefetchRange& range : ranges) {
        if (range.data == nullptr || range.bytes == 0) { continue; }
        packed.data[packed.count]  = static_cast<const char*>(range.data);
        packed.lines[packed.count] = (range.bytes + kLineBytes - 1) / kLineBytes;
        ++packed.count;
    }
    if (packed.count == 0) { return; }
    l2_prefetch_kernel<<<kCtas, kThreads, 0, stream>>>(packed);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
