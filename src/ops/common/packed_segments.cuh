#pragma once

namespace ninfer::ops::detail {
// Last ordered (first,length) pair starting no later than the packed column.
__device__ __forceinline__ int packed_segment(const int* pairs, int count, int column) {
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        if (pairs[2LL * mid] <= column)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}
} // namespace ninfer::ops::detail
