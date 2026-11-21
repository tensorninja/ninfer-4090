#include "core/device.h"
#include "core/decode_graph.h"
#include "ninfer/ops/relative_attention.h"

#include <cuda_bf16.h>
#include <cstdio>
#include <numeric>
#include <vector>
#include <algorithm>
#include <string_view>

using namespace ninfer;
using namespace ninfer::ops;

namespace {
// Separate input preparation from the timed complete Op pair. Vary cache bytes by position
// and dimension; do not benchmark a zero-filled, compressible 1.5 GiB page pool.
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

struct Input {
    Tensor t;
    DeviceBuffer memory;

    Input(std::initializer_list<int> dims, unsigned seed)
        : t(nullptr, DType::BF16, dims), memory(t.bytes()) {
        t.data = memory.p;
        fill<<<1024, 256>>>(static_cast<__nv_bfloat16*>(memory.p), t.numel(), seed);
    }
};

void measure(bool sliding, int context, int b, bool prompt) {
    int w = prompt ? 512 : 1, n = context / 64;
    Input q({3072, w, b}, 0), r({384, w, b}, 1), k({1024, w, b}, 2), v({1024, w, b}, 3),
        gate({3072, w, b}, 4), sinks({24, w, b}, 5), proj({1024, 16}, 6), qs({128, 24}, 7),
        rs({16, 24}, 8), out({3072, w, b}, 9);
    Input ck({128, sliding ? 1152 : 64, 8, sliding ? b : n * b}, 10),
        cv({128, sliding ? 1152 : 64, 8, sliding ? b : n * b}, 11);
    DeviceBuffer dk(sliding && w > 8 ? w * 2048 : 0), dv(dk.bytes), pos(w * b * 4), lane(b * 4),
        table(n * b * 4), rawq(q.memory.bytes), rawr(r.memory.bytes);
    CUDA_CHECK(cudaMemcpy(rawq.p, q.t.data, rawq.bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(rawr.p, r.t.data, rawr.bytes, cudaMemcpyDeviceToDevice));
    std::vector<int> idx(n * b);
    std::iota(idx.begin(), idx.end(), 0);
    lane.copy_from_host(idx.data(), lane.bytes);
    table.copy_from_host(idx.data(), table.bytes);
    RelativeAttentionCache cache;
    if (sliding)
        cache = RelativeSlidingCache{{ck.t, cv.t, 1032, 1152, 8, 128, b},
                                     Tensor(dk.p, DType::BF16, {1024, w, b}),
                                     Tensor(dv.p, DType::BF16, {1024, w, b})};
    else
        cache =
            PagedKVBatchLayerView{ck.t, cv.t, {}, {}, Tensor(table.p, DType::I32, {n, b}), 128, 8};
    RelativeAttentionBatch batch{
        Tensor(pos.p, DType::I32, {w, b}), Tensor(lane.p, DType::I32, {b}), {}};
    auto bytes = relative_attention_workspace_bytes(sliding, context, w, b);
    WorkspaceArena scratch(bytes);
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    double ms      = 0;
    int iterations = prompt ? 1 : 10;
    for (int it = -1; it < iterations; ++it) {
        for (int base = prompt ? 0 : context - 1; base < context; base += w) {
            std::vector<int> p(w * b);
            for (int i = 0; i < w * b; ++i) p[i] = base + i % w;
            pos.copy_from_host(p.data(), pos.bytes);
            CUDA_CHECK(cudaMemcpyAsync(q.t.data, rawq.p, rawq.bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(r.t.data, rawr.p, rawr.bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaEventRecord(start));
            relative_attention_prologue(q.t, k.t, v.t, r.t, qs.t, rs.t, batch, cache, nullptr);
            relative_attention(q.t, r.t, proj.t, sinks.t, gate.t, batch, cache, base + w, scratch,
                               out.t, nullptr);
            CUDA_CHECK(cudaEventRecord(end));
            CUDA_CHECK(cudaEventSynchronize(end));
            float elapsed;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, end));
            if (it >= 0) ms += elapsed;
            if (it == -1 && prompt) break;
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    ms /= iterations;
    printf("%s BF16 %s context=%d B=%d W=%d workspace=%zu us/call=%.1f tok/s=%.0f\n",
           sliding ? "ring" : "global", prompt ? "prefill" : "decode", context, b, w, bytes,
           1000 * ms / (prompt ? context / w : 1), 1000 * (prompt ? context : b) / ms);
    fflush(stdout);
}

__global__ void init_packed(unsigned* p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned x = i + seed;
        x ^= x >> 16;
        x *= 0x7feb352d;
        x ^= x >> 15;
        x *= 0x846ca68b;
        p[i] = x ^ (x >> 16);
    }
}

// Capture each visit on one stream. The same scratch can be reused, but all 48 live cache
// instances (including the eight global visits) and projections have distinct addresses.
void chain(int context, int b, bool rk) {
    const int n          = context / 64;
    const size_t rings   = size_t(40) * b * 1152 * 4096,
                 globals = size_t(8) * b * context * (rk ? 1088 : 4096);
    const bool global_only = rings + globals + (128ull << 20) > (2ull << 30);
    if (global_only) {
        printf("chain %s ctx=%d B=%d skip: caches %.1f MiB exceed process budget with overhead\n",
               rk ? "rk4v4" : "BF16", context, b, (rings + globals) / 1048576.);
        // Measure an actual global visit (not a substitute for the skipped chain).
        // In these cases one global cache alone exceeds the GPU's L2 capacity.
        if (globals / 8 + (128ull << 20) > (2ull << 30)) return;
    }
    std::vector<DeviceBuffer> buffers;
    auto tensor = [&](DType type, std::initializer_list<int> dims, int seed) {
        Tensor v(nullptr, type, dims);
        auto& d = buffers.emplace_back(v.bytes());
        v.data  = d.p;
        if (type == DType::BF16)
            fill<<<256, 128>>>(static_cast<__nv_bfloat16*>(v.data), v.numel(), seed);
        else if (type == DType::U8)
            init_packed<<<256, 128>>>(static_cast<unsigned*>(v.data), v.bytes() / 4, seed);
        else if (type == DType::FP16) {
            std::vector<uint16_t> scales(v.numel(), 0x2c00);
            d.copy_from_host(scales.data(), v.bytes());
        }
        return v;
    };
    std::vector<RelativeAttentionCache> caches;
    DeviceBuffer pos(4 * b), sel(4 * b), table(4 * n * b);
    std::vector<int> iota(n * b), positions(b, context - 1);
    std::iota(iota.begin(), iota.end(), 0);
    pos.copy_from_host(positions.data(), pos.bytes);
    sel.copy_from_host(iota.data(), sel.bytes);
    table.copy_from_host(iota.data(), table.bytes);
    RelativeAttentionBatch batch{
        Tensor(pos.p, DType::I32, {1, b}), Tensor(sel.p, DType::I32, {b}), {}};
    const int visits = global_only ? 1 : 48;
    for (int i = 0; i < visits; ++i) {
        if (!global_only && i % 6 != 5)
            caches.emplace_back(RelativeSlidingCache{
                {tensor(DType::BF16, {128, 1152, 8, b}, 99 + i),
                 tensor(DType::BF16, {128, 1152, 8, b}, 241 + i), 1032, 1152, 8, 128, b},
                {},
                {}});
        else {
            auto type = rk ? DType::U8 : DType::BF16;
            auto d    = rk ? 64 : 128;
            caches.emplace_back(PagedKVBatchLayerView{
                tensor(type, {d, 64, 8, n * b}, 17 + i), tensor(type, {d, 64, 8, n * b}, 111 + i),
                rk ? tensor(DType::FP16, {2, 64, 8, n * b}, 0) : Tensor{},
                rk ? tensor(DType::FP16, {2, 64, 8, n * b}, 0) : Tensor{},
                Tensor(table.p, DType::I32, {n, b}), 128, 8, rk ? DType::I8 : DType::BF16,
                rk ? 64 : 0, rk, rk, rk, rk, false});
        }
    }
    Input q({3072, b, 48}, 10), r({384, b, 48}, 11), k({1024, b, 48}, 12), v({1024, b, 48}, 13),
        gate({3072, b, 48}, 14), sink({24, b, 48}, 15), proj({1024, 16, 48}, 16),
        qs({128, 24, 48}, 17), rs({16, 24, 48}, 18), out({3072, b}, 19);
    DeviceBuffer rawq(q.t.bytes()), rawr(r.t.bytes());
    CUDA_CHECK(cudaMemcpy(rawq.p, q.t.data, rawq.bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(rawr.p, r.t.data, rawr.bytes, cudaMemcpyDeviceToDevice));
    WorkspaceArena work(relative_attention_workspace_bytes(false, context, 1, b));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto time = [&](int which) {
        DecodeGraphDefinition def;
        def.capture(stream, [&] {
            for (int i = 0; i < visits; ++i) {
                bool global = global_only || i % 6 == 5;
                if ((which == 1 && global) || (which == 2 && !global)) continue;
                auto slice = [&](Input& a, int d, int w, int lanes) {
                    return Tensor(static_cast<uint16_t*>(a.t.data) + size_t(i) * d * w * lanes,
                                  DType::BF16, {d, w, lanes});
                };
                auto qi = slice(q, 3072, 1, b), ri = slice(r, 384, 1, b),
                     oi = out.t.reshape({3072, 1, b});
                relative_attention_prologue(qi, slice(k, 1024, 1, b), slice(v, 1024, 1, b), ri,
                                            slice(qs, 128, 24, 1), slice(rs, 16, 24, 1), batch,
                                            caches[i], stream);
                relative_attention(qi, ri, slice(proj, 1024, 16, 1), slice(sink, 24, 1, b),
                                   slice(gate, 3072, 1, b), batch, caches[i], context, work, oi,
                                   stream);
            }
        });
        DecodeGraphExecutable graph;
        graph.instantiate(def);
        graph.upload(stream);
        std::vector<float> times;
        for (int i = -3; i < 15; ++i) {
            CUDA_CHECK(
                cudaMemcpyAsync(q.t.data, rawq.p, rawq.bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(
                cudaMemcpyAsync(r.t.data, rawr.p, rawr.bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaEventRecord(start, stream));
            graph.launch(stream);
            CUDA_CHECK(cudaEventRecord(end, stream));
            CUDA_CHECK(cudaEventSynchronize(end));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
            if (i >= 0) times.push_back(ms * 1000);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };
    double g;
    if (global_only) {
        g = time(2);
        printf("global-only %s ctx=%d B=%d global_us=%.2f", rk ? "rk4v4" : "BF16", context, b, g);
    } else {
        float us = time(0), s = time(1) / 40;
        g = time(2) / 8;
        printf("chain %s ctx=%d B=%d us/round=%.1f us/token=%.1f ring_us=%.2f global_us=%.2f",
               rk ? "rk4v4" : "BF16", context, b, us, us / b, s, g);
    }
    printf(" global_KV_GB/s=%.1f\n", (globals / 8) / (1000. * g));
    fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--chain") {
        for (int c : {4096, 32768, 131072})
            for (int b : {1, 3})
                for (bool rk : {false, true}) chain(c, b, rk);
        return 0;
    }
    for (bool s : {false, true}) {
        for (int c : {4096, 32768, 131072})
            for (int b : {1, 3}) measure(s, c, b, false);
        for (int c : {4096, 32768}) measure(s, c, 1, true);
    }
}
