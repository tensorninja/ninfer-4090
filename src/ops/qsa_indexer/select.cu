// Adapted from Don-Chad/ninfer-3090 src/ops/qsa/select_tiled.cu (Apache-2.0),
// itself adapted from Infernix src/ops/qsa/qsa_select.cu: MMA scoring and exact radix threshold.
#include "ops/qsa_indexer/launch.h"

#include "ops/common/memory.cuh"
#include "ops/common/packed_segments.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kDi       = 128;
constexpr int kR        = 4;
constexpr int kTop      = 512;
constexpr int kHeads    = 4;
constexpr unsigned kAll = 0xffffffffU;

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("qsa ") + what + ": " + cudaGetErrorString(error));
    }
}

// ------------------------------------------------------------------------------------- scores

constexpr int kScoreThreads = 128; // four warps

constexpr int kTileBlocks = 64;      // 64 blocks, 16 per warp
constexpr int kRowStride  = kDi + 8; // BF16 elements; 272 B rows avoid bank conflicts

template <int Columns>
struct ScoreShared {
    bf16 q[Columns * kHeads][kRowStride];
    bf16 k[kTileBlocks][kRowStride];
};

__device__ __forceinline__ int complete_blocks(int position) { return (position + 1) / kR; }

// Stage the pooled keys of blocks [first, first + 64) of a tile; blocks at or past `limit` are
// zero-filled (their table entries need not exist).
template <bool Branch>
__device__ __forceinline__ void stage_keys(bf16 (*dst)[kRowStride], const bf16* __restrict__ pooled,
                                           const std::int32_t* __restrict__ table, int first,
                                           int limit, const bf16* own, int prefix,
                                           int first_column) {
    // 64 blocks x 256 B = 1024 chunks of 16 B.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int chunk = threadIdx.x + kScoreThreads * j;
        const int local = chunk >> 4, part = chunk & 15;
        const int block = first + local;
        const bool live = block < limit;
        const bf16* src = pooled;
        if (Branch && live && block >= prefix / 4) {
            src = own + (first_column + block * 4 + 3 - prefix) * kDi + part * 8;
        } else if (live) {
            const int token = block * kR;
            const int page  = paged_kv_physical_page(table, token);
            src = pooled + static_cast<std::int64_t>(kDi / kR) * kPagedKVPageSize * page +
                  static_cast<std::int64_t>(kDi / kR) * (token & kPagedKVPageMask) + part * 8;
        }
        cp_async_zfill<16>(&dst[local][part * 8], src, live ? 16 : 0);
    }
}

// z is the lane, y a consecutive query tile, x a tile of 64 compressed keys.
// A short call uses the identical m16n8k16 along K with fewer query tiles.
template <int kTileColumns, bool Branch>
__device__ __forceinline__ void
score_tile(ScoreShared<kTileColumns>& sh, const bf16* index_q, const int* table, const bf16* pooled,
           int column_begin, int columns, int tile_column0, int blocks_hi, int stride,
           float* scores, const bf16* own = nullptr, int prefix = 0, int first_column = 0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x;
    // Each query contributes four contiguous 128-word heads.
#pragma unroll
    for (int j = 0; j < kTileColumns / 2; ++j) {
        const int chunk = threadIdx.x + kScoreThreads * j;
        const int row = chunk >> 4, part = chunk & 15;
        const int column = tile_column0 + (row >> 2);
        const bool live  = column < columns;
        const bf16* src =
            live ? index_q +
                       (static_cast<std::int64_t>(column_begin + column) * kHeads + (row & 3)) *
                           kDi +
                       part * 8
                 : index_q;
        cp_async_zfill<16>(&sh.q[row][part * 8], src, live ? 16 : 0);
    }
    stage_keys<Branch>(sh.k, pooled, table, tile * kTileBlocks, blocks_hi, own, prefix,
                       first_column);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    float acc[kTileColumns / 4][2][4];
#pragma unroll
    for (int m = 0; m < kTileColumns / 4; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { acc[m][n][e] = 0.0F; }
        }
    }
#pragma unroll
    for (int s = 0; s < kDi / 16; ++s) {
        unsigned b[4];
        {
            const int mat = lane >> 3;
            const int row = warp * 16 + (lane & 7) + 8 * (mat >> 1);
            const int col = 16 * s + 8 * (mat & 1);
            ldmatrix_x4(b[0], b[1], b[2], b[3], smem_addr(&sh.k[row][col]));
        }
#pragma unroll
        for (int m = 0; m < kTileColumns / 4; ++m) {
            unsigned a[4];
            const int row = 16 * m + (lane & 15);
            const int col = 16 * s + 8 * (lane >> 4);
            ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(&sh.q[row][col]));
            mma_bf16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], a[0], a[1], a[2], a[3],
                     b[0], b[1]);
            mma_bf16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], a[0], a[1], a[2], a[3],
                     b[2], b[3]);
        }
    }

    // Epilogue: row 16 m + g is (column 4 m + g / 4, head g % 4), row 16 m + g + 8 is
    // (column 4 m + 2 + g / 4, head g % 4); the head sum crosses lanes 4 and 8 apart.
    const int g = lane >> 2, quad = lane & 3;
    const float scale = 0.08838834764831845F; // 1 / sqrt(128)
#pragma unroll
    for (int m = 0; m < kTileColumns / 4; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = fmaxf(acc[m][n][e], 0.0F);
                v += __shfl_xor_sync(kAll, v, 4);
                v += __shfl_xor_sync(kAll, v, 8);
                acc[m][n][e] = v * scale;
            }
            if ((g & 3) == 0) {
                const int block = tile * kTileBlocks + warp * 16 + n * 8 + 2 * quad;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int column = tile_column0 + 4 * m + 2 * half + (g >> 2);
                    if (column < columns) {
                        float2 pair = make_float2(acc[m][n][2 * half], acc[m][n][2 * half + 1]);
                        *reinterpret_cast<float2*>(
                            scores + static_cast<std::int64_t>(column) * stride + block) = pair;
                    }
                }
            }
        }
    }
}

template <int Columns>
__global__ void __launch_bounds__(kScoreThreads)
    score_kernel(const bf16* q, const int* starts, const int* rows, const int* tables, int pages,
                 const bf16* keys, int tokens, int begin, int length, int stride, float* scores) {
    __shared__ ScoreShared<Columns> sh;
    int b = blockIdx.z, col = blockIdx.y * Columns,
        hi = (starts[b] + begin + min(length, col + Columns)) / 4;
    if (hi <= kTop || blockIdx.x * kTileBlocks >= hi) return;
    score_tile<Columns, false>(sh, q, tables + int64_t(rows[b]) * pages, keys, b * tokens + begin,
                               length, col, hi, stride, scores + int64_t(b) * length * stride);
}

// A prefix-only key tile can serve queries from several branches. For a tile containing
// local keys, split the query tile only where its address mapping changes.
template <int Columns>
__global__ void __launch_bounds__(kScoreThreads)
    branch_score(const bf16* q, const int* row, const int* tables, int pages, const bf16* keys,
                 const int* seg, int count, int prefix, const bf16* own, int begin, int length,
                 int stride, float* scores) {
    __shared__ ScoreShared<Columns> sh;
    const int end = min(length, int(blockIdx.y + 1) * Columns);
    for (int col = blockIdx.y * Columns; col < end;) {
        bool shared_tile = (blockIdx.x + 1) * kTileBlocks <= prefix / 4 && prefix / 4 > kTop;
        int s            = shared_tile ? 0 : packed_segment(seg, count, begin + col);
        int first        = shared_tile ? 0 : seg[2 * s];
        int stop         = shared_tile ? end : min(end, first + seg[2 * s + 1] - begin);
        int hi           = shared_tile ? prefix / 4 : (prefix + begin + stop - first) / 4;
        if (hi > kTop && blockIdx.x * kTileBlocks < hi) {
            score_tile<Columns, true>(sh, q, tables + int64_t(row[0]) * pages, keys, begin, stop,
                                      col, hi, stride, scores, own, prefix, first);
            __syncthreads();
        }
        col = stop;
    }
}

// ------------------------------------------------------------------------------------- select

constexpr int kSelectThreads = 512;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kBins          = 2048;

// Monotone 32-bit order key of a score (+0 and -0 coincide).
__device__ __forceinline__ unsigned order_key(float score) {
    const unsigned u = __float_as_uint(score + 0.0F);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

// Block-wide inclusive scan of one int per thread (512 threads).
__device__ __forceinline__ int block_inclusive_scan(int value, int* warp_totals) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int other = __shfl_up_sync(kAll, value, o);
        if (lane >= o) { value += other; }
    }
    if (lane == 31) { warp_totals[warp] = value; }
    __syncthreads();
    if (warp == 0) {
        int total = lane < kSelectWarps ? warp_totals[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int other = __shfl_up_sync(kAll, total, o);
            if (lane >= o) { total += other; }
        }
        if (lane < kSelectWarps) { warp_totals[lane] = total; }
    }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_totals[warp - 1];
    __syncthreads();
    return value + before;
}

struct SelectShared {
    unsigned histogram[kBins];
    int warp_totals[kSelectWarps];
    int warp_above[kSelectWarps];
    int warp_equal[kSelectWarps];
    unsigned prefix;
    unsigned mask;
    int remaining;
    bool done;
};

// One CTA per column of the group.
template <bool Branch = false>
__global__ void __launch_bounds__(kSelectThreads)
    select_kernel(const float* __restrict__ scores, int stride, const int* starts, int tokens,
                  int begin, int columns, std::int32_t* __restrict__ selected,
                  std::int32_t* __restrict__ counts, int base_position = 0, int segments = 0) {
    __shared__ SelectShared sh;
    const int b       = blockIdx.y;
    const int column  = b * tokens + begin + blockIdx.x;
    const int n       = complete_blocks(Branch ? base_position + column -
                                                     starts[2 * packed_segment(starts, segments, column)]
                                               : starts[b] + begin + blockIdx.x);
    std::int32_t* out = selected + static_cast<std::int64_t>(column) * kTop;
    if (n <= kTop) {
        out[threadIdx.x] = threadIdx.x < n ? static_cast<int>(threadIdx.x) : -1;
        if (threadIdx.x == 0) { counts[column] = n; }
        return;
    }
    const float* row = scores + (static_cast<std::int64_t>(b) * columns + blockIdx.x) * stride;

    if (threadIdx.x == 0) {
        sh.prefix    = 0;
        sh.mask      = 0;
        sh.remaining = kTop;
        sh.done      = false;
    }
    // Three digits of the order key: bits [31:21], [20:10], [9:0].
    constexpr int kShift[3] = {21, 10, 0};
    constexpr int kWidth[3] = {11, 11, 10};
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift           = kShift[pass];
        const unsigned digit_mask = (1U << kWidth[pass]) - 1U;
        for (int i = threadIdx.x; i < kBins; i += kSelectThreads) { sh.histogram[i] = 0; }
        __syncthreads();
        if (sh.done) { break; }
        const unsigned prefix = sh.prefix, mask = sh.mask;
        for (int b = threadIdx.x; b < n; b += kSelectThreads) {
            const unsigned key = order_key(row[b]);
            if ((key & mask) == prefix) {
                atomicAdd(&sh.histogram[(key >> shift) & digit_mask], 1U);
            }
        }
        __syncthreads();
        // Thread i owns bins [4 i, 4 i + 4); scan them from the highest bin down.
        const int owner = kSelectThreads - 1 - threadIdx.x; // descending order of ownership
        int local       = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { local += static_cast<int>(sh.histogram[4 * owner + j]); }
        const int inclusive = block_inclusive_scan(local, sh.warp_totals);
        const int above     = inclusive - local; // keys in bins above this thread's range
        const int remaining = sh.remaining;
        __syncthreads();
        if (above < remaining && remaining <= inclusive) {
            int acc = above;
            for (int j = 3; j >= 0; --j) {
                const int bin   = 4 * owner + j;
                const int count = static_cast<int>(sh.histogram[bin]);
                if (acc + count >= remaining) {
                    sh.prefix    = prefix | (static_cast<unsigned>(bin) << shift);
                    sh.mask      = mask | (digit_mask << shift);
                    sh.remaining = remaining - acc;
                    sh.done      = count == remaining - acc; // the whole bin is taken
                    break;
                }
                acc += count;
            }
        }
        __syncthreads();
    }
    const unsigned prefix = sh.prefix, mask = sh.mask;
    const int take_equal = sh.remaining;

    // Ascending write: warp w owns the contiguous block range [w * span, (w + 1) * span).
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int span = (n + kSelectWarps - 1) / kSelectWarps;
    const int lo = min(n, warp * span), hi = min(n, lo + span);
    int above_count = 0, equal_count = 0;
    for (int base = lo; base < hi; base += 32) {
        const int b         = base + lane;
        const unsigned key  = b < hi ? order_key(row[b]) : 0U;
        const bool live     = b < hi;
        const unsigned high = key & mask;
        above_count += __popc(__ballot_sync(kAll, live && high > prefix));
        equal_count += __popc(__ballot_sync(kAll, live && high == prefix));
    }
    if (lane == 0) {
        sh.warp_above[warp] = above_count;
        sh.warp_equal[warp] = equal_count;
    }
    __syncthreads();
    int above_before = 0, equal_before = 0;
    for (int w = 0; w < warp; ++w) {
        above_before += sh.warp_above[w];
        equal_before += sh.warp_equal[w];
    }
    int written = above_before + min(equal_before, take_equal);
    for (int base = lo; base < hi; base += 32) {
        const int b               = base + lane;
        const bool live           = b < hi;
        const unsigned key        = live ? order_key(row[b]) : 0U;
        const unsigned high       = key & mask;
        const bool equal          = live && high == prefix;
        const unsigned equal_bits = __ballot_sync(kAll, equal);
        const int equal_rank      = equal_before + __popc(equal_bits & ((1U << lane) - 1U));
        const bool take           = live && (high > prefix || (equal && equal_rank < take_equal));
        const unsigned take_bits  = __ballot_sync(kAll, take);
        if (take) { out[written + __popc(take_bits & ((1U << lane) - 1U))] = b; }
        written += __popc(take_bits);
        equal_before += __popc(equal_bits);
    }
    if (threadIdx.x == 0) { counts[column] = kTop; }
}

} // namespace

void launch_index_select(const Tensor& q, const QsaIndexBatch& batch, int begin, int length,
                         int stride, float* scores, Tensor& ids, Tensor& counts,
                         cudaStream_t stream) {
    const int tokens = q.ne[1], lanes = q.ne[2];
    auto* starts = static_cast<const int*>(batch.starts.data);
    if (stride) {
        auto launch = [&]<int Columns>() {
            dim3 grid(stride / kTileBlocks, (length + Columns - 1) / Columns, lanes);
            score_kernel<Columns><<<grid, kScoreThreads, 0, stream>>>(
                static_cast<const bf16*>(q.data), starts, static_cast<const int*>(batch.rows.data),
                static_cast<const int*>(batch.tables.data), batch.tables.ne[0],
                static_cast<const bf16*>(batch.keys.data), tokens, begin, length, stride, scores);
        };
        if (length <= 4)
            launch.template operator()<4>();
        else
            launch.template operator()<16>();
        check_launch("scores");
    }
    select_kernel<false><<<dim3(length, lanes), kSelectThreads, 0, stream>>>(
        scores, stride, starts, tokens, begin, length, static_cast<int*>(ids.data),
        static_cast<int*>(counts.data));
    check_launch("select");
}

void launch_select_segmented(const Tensor& q, const Tensor& keys, const Tensor& tables,
                             const Tensor& row, const Tensor& seg, int prefix, const Tensor& local,
                             int begin, int length, int stride, float* scores, Tensor& ids,
                             Tensor& counts, cudaStream_t stream) {
    if (stride) {
        constexpr int Columns = 16;
        branch_score<Columns>
            <<<dim3(stride / kTileBlocks, (length + Columns - 1) / Columns), kScoreThreads, 0,
               stream>>>((const bf16*)q.data, (const int*)row.data, (const int*)tables.data,
                         tables.ne[0], (const bf16*)keys.data, (const int*)seg.data, seg.ne[1],
                         prefix, (const bf16*)local.data, begin, length, stride, scores);
        check_launch("segmented scores");
    }
    select_kernel<true><<<length, kSelectThreads, 0, stream>>>(
        scores, stride, (const int*)seg.data, q.ne[1], begin, length, (int*)ids.data,
        (int*)counts.data, prefix, seg.ne[1]);
    check_launch("segmented select");
}
} // namespace ninfer::ops::detail
