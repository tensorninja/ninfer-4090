// Decision-pass relative attention: the segmented prologue + attention of one visit against the
// ordinary pair at the same width continuing the same state (one sequence of N columns).
#include "core/device.h"
#include "ninfer/ops/relative_attention.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {
__global__ void fill(__nv_bfloat16* data, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned x = i + seed;
        x ^= x >> 16;
        x *= 0x7feb352d;
        x ^= x >> 15;
        x *= 0x846ca68b;
        x ^= x >> 16;
        data[i] = __float2bfloat16((int(x % 257) - 128) / 128.f);
    }
}

__global__ void fill_bytes(unsigned* p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned x = i + seed;
        x ^= x >> 16;
        x *= 0x7feb352d;
        x ^= x >> 15;
        x *= 0x846ca68b;
        p[i] = x ^ (x >> 16);
    }
}

struct Buffers {
    std::vector<DeviceBuffer> owned;

    Tensor make(DType type, std::initializer_list<int> dims, unsigned seed) {
        Tensor t(nullptr, type, dims);
        auto& d = owned.emplace_back(t.bytes());
        t.data  = d.p;
        if (type == DType::BF16)
            fill<<<1024, 256>>>(static_cast<__nv_bfloat16*>(t.data), t.numel(), seed);
        else if (type == DType::U8)
            fill_bytes<<<1024, 256>>>(static_cast<unsigned*>(t.data), t.bytes() / 4, seed);
        else if (type == DType::FP16) {
            std::vector<uint16_t> scales(t.numel(), 0x2c00);
            d.copy_from_host(scales.data(), t.bytes());
        }
        return t;
    }
};

enum class Kind { Ring, Bf16, Rk4v4 };

const char* name(Kind k) {
    return k == Kind::Ring ? "sliding" : k == Kind::Bf16 ? "global-BF16" : "global-rk4v4";
}

template <class Body>
float median_us(Body body, const Tensor& q, const DeviceBuffer& rawq, const Tensor& r,
                const DeviceBuffer& rawr) {
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<float> times;
    for (int i = -2; i < 15; ++i) {
        CUDA_CHECK(cudaMemcpy(q.data, rawq.p, rawq.bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(r.data, rawr.p, rawr.bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(start));
        body();
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        if (i >= 0) times.push_back(ms * 1000);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void measure(Kind kind, int frontier, const std::vector<int>& lengths) {
    const bool ring = kind == Kind::Ring, rk = kind == Kind::Rk4v4;
    const int n = std::accumulate(lengths.begin(), lengths.end(), 0), s = int(lengths.size());
    const int pages = (frontier + n + 63) / 64;
    Buffers b;
    Tensor q = b.make(DType::BF16, {3072, n}, 1), r = b.make(DType::BF16, {384, n}, 2),
           k = b.make(DType::BF16, {1024, n}, 3), v = b.make(DType::BF16, {1024, n}, 4),
           gate = b.make(DType::BF16, {3072, n}, 5), sinks = b.make(DType::BF16, {24, n}, 6),
           proj = b.make(DType::BF16, {1024, 16}, 7), qs = b.make(DType::BF16, {128, 24}, 8),
           rs = b.make(DType::BF16, {16, 24}, 9), out = b.make(DType::BF16, {3072, n}, 10);
    DeviceBuffer rawq(q.bytes()), rawr(r.bytes()), table(size_t(pages) * 4), sel(4), pos(n * 4),
        seg(size_t(s) * 8);
    CUDA_CHECK(cudaMemcpy(rawq.p, q.data, rawq.bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(rawr.p, r.data, rawr.bytes, cudaMemcpyDeviceToDevice));
    std::vector<int> idx(pages), p(n), segments;
    std::iota(idx.begin(), idx.end(), 0);
    std::iota(p.begin(), p.end(), frontier);
    for (int i = 0, c = 0; i < s; c += lengths[i++]) {
        segments.push_back(c);
        segments.push_back(lengths[i]);
    }
    table.copy_from_host(idx.data(), table.bytes);
    sel.copy_from_host(idx.data(), 4);
    pos.copy_from_host(p.data(), pos.bytes);
    seg.copy_from_host(segments.data(), seg.bytes);
    RelativeSegmentedState state;
    if (ring)
        state = CyclicKVCacheLayerView{b.make(DType::BF16, {128, 1152, 8, 1}, 11),
                                       b.make(DType::BF16, {128, 1152, 8, 1}, 12),
                                       1032,
                                       1152,
                                       8,
                                       128,
                                       1};
    else {
        auto type = rk ? DType::U8 : DType::BF16;
        int d     = rk ? 64 : 128;
        state     = PagedKVBatchLayerView{b.make(type, {d, 64, 8, pages}, 13),
                                      b.make(type, {d, 64, 8, pages}, 14),
                                      rk ? b.make(DType::FP16, {2, 64, 8, pages}, 0) : Tensor{},
                                      rk ? b.make(DType::FP16, {2, 64, 8, pages}, 0) : Tensor{},
                                      Tensor(table.p, DType::I32, {pages, 1}),
                                      128,
                                      8,
                                      rk ? DType::I8 : DType::BF16,
                                      rk ? 64 : 0,
                                      rk,
                                      rk,
                                      rk,
                                      rk,
                                      false};
    }
    DeviceArena own_arena(size_t(n + 64) * 8 * 512 + (4 << 20));
    RelativeSegmentedKV own = allocate_relative_segmented_kv(own_arena, state, n);
    RelativeSegmentedPass pass{Tensor(seg.p, DType::I32, {2, s}), Tensor(sel.p, DType::I32, {1}),
                               frontier};
    WorkspaceArena work(std::max(relative_attention_segmented_workspace_bytes(ring, frontier, n),
                                 relative_attention_workspace_bytes(ring, frontier + n, n, 1)));
    CUDA_CHECK(cudaDeviceSynchronize());
    const float segmented = median_us(
        [&] {
            relative_attention_segmented_prologue(q, k, v, r, qs, rs, pass, state, own, nullptr);
            relative_attention_segmented(q, r, proj, sinks, gate, pass, state, own, work, out,
                                         nullptr);
        },
        q, rawq, r, rawr);

    // The ordinary pair at the same width continuing the state as one sequence.
    DeviceBuffer dk(ring && n > 8 ? size_t(n) * 2048 : 0), dv(dk.bytes);
    RelativeAttentionCache cache;
    if (ring)
        cache = RelativeSlidingCache{std::get<CyclicKVCacheLayerView>(state),
                                     Tensor(dk.p, DType::BF16, {1024, n, 1}),
                                     Tensor(dv.p, DType::BF16, {1024, n, 1})};
    else
        cache = std::get<PagedKVBatchLayerView>(state);
    RelativeAttentionBatch batch{
        Tensor(pos.p, DType::I32, {n, 1}), Tensor(sel.p, DType::I32, {1}), {}};
    Tensor q3 = q.reshape({3072, n, 1}), r3 = r.reshape({384, n, 1}),
           out3          = out.reshape({3072, n, 1});
    const float ordinary = median_us(
        [&] {
            relative_attention_prologue(q3, k.reshape({1024, n, 1}), v.reshape({1024, n, 1}), r3,
                                        qs, rs, batch, cache, nullptr);
            relative_attention(q3, r3, proj, sinks.reshape({24, n, 1}), gate.reshape({3072, n, 1}),
                               batch, cache, frontier + n, work, out3, nullptr);
        },
        q, rawq, r, rawr);
    std::printf("%-13s F=%-6d S=%-3d N=%-4d segmented_us=%8.1f ordinary_us=%8.1f ratio=%.2f\n",
                name(kind), frontier, s, n, segmented, ordinary, segmented / ordinary);
    std::fflush(stdout);
}
} // namespace

int main() {
    const std::vector<int> mix16 = {12, 25, 8, 31, 19, 22, 40, 5, 17, 28, 14, 33, 9, 26, 21, 24};
    const std::vector<int> pair  = {17, 17};
    for (Kind kind : {Kind::Ring, Kind::Bf16, Kind::Rk4v4})
        for (int frontier : {8192, 65536})
            for (const auto* lengths : {&mix16, &pair}) measure(kind, frontier, *lengths);
}
