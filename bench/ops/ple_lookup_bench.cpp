#include "core/device.h"
#include "ninfer/ops/ple.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {
constexpr int repetitions = 40;

void report(const char* fmt, int n, const char* path, double us, std::size_t bytes) {
    std::printf("%s %5d %-11s %9.2f us %6.2f GB/s\n", fmt, n, path, us, bytes / (us * 1e3));
}

void bench(DeviceContext& ctx, bool q4) {
    int stride        = q4 ? 68 : 136;
    int rows          = ((2ULL << 30) + stride - 1) / stride;
    const auto format = q4 ? QType::Q4G64_F16S : QType::W8G32_F16S;
    const char* fmt   = q4 ? "Q4" : "W8";
    MappedPinnedHostBuffer table(std::size_t(rows) * stride);
    std::memset(table.data(), 0x11, table.size());
    PleRowTable view{table.device_data(), table.size(), rows, format};
    CudaEventTimer timer(ctx);
    std::mt19937 rng(8743);
    for (int n : {1, 4, 8, 4096, 8192}) {
        int nr            = n * 16;
        std::size_t bytes = std::size_t(nr) * stride;
        // Distinct row list on every launch, chosen uniformly over the entire 2 GiB table.
        std::vector<int> draws((repetitions + 1) * nr);
        std::uniform_int_distribution<int> row(0, rows - 1);
        for (auto& x : draws) x = row(rng);
        DeviceBuffer ids(draws.size() * sizeof(int)), embedding(std::size_t(n) * 4096);
        ids.copy_from_host(draws.data(), ids.bytes);
        Tensor e(embedding.p, DType::BF16, {2048, n});
        double best = 1e30;
        for (int i = 0; i <= repetitions; ++i) {
            Tensor x(static_cast<int*>(ids.p) + i * nr, DType::I32, {16, n});
            timer.start();
            ple_lookup(view, x, e, ctx.stream);
            double us = timer.stop_ms() * 1000;
            if (i) best = std::min(best, us);
        }
        report(fmt, n, "mapped", best, bytes);
        if (n < 4096) continue;

        // Prefill-only staging prototype. Include the D2H row IDs, four CPU workers, one packed
        // H2D and the same public decoder with sequential row IDs. No overlap with other work.
        PinnedHostBuffer stage(bytes), row_ids(nr * sizeof(int));
        DeviceBuffer device_stage(bytes);
        std::vector<int> seq(nr);
        std::iota(seq.begin(), seq.end(), 0);
        DeviceBuffer remap(nr * sizeof(int));
        remap.copy_from_host(seq.data(), remap.bytes);
        Tensor x(remap.p, DType::I32, {16, n});
        PleRowTable local{device_stage.p, bytes, nr, format};
        double best_total = 1e30, best_copy = 0, best_gather = 0;
        for (int i = 0; i <= repetitions; ++i) {
            using clock = std::chrono::steady_clock;
            auto start  = clock::now();
            CUDA_CHECK(cudaMemcpyAsync(row_ids.data(), static_cast<int*>(ids.p) + i * nr,
                                       nr * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            auto gathered_begin = clock::now();
            auto gather         = [&](int worker) {
                for (int r = worker * nr / 4; r < (worker + 1) * nr / 4; ++r) {
                    int id = static_cast<int*>(row_ids.data())[r];
                    std::memcpy(static_cast<char*>(stage.data()) + r * stride,
                                        static_cast<char*>(table.data()) + std::size_t(id) * stride,
                                        stride);
                }
            };
            std::thread a(gather, 1), b(gather, 2), c(gather, 3);
            gather(0);
            a.join();
            b.join();
            c.join();
            auto gathered_end = clock::now();
            timer.start();
            CUDA_CHECK(cudaMemcpyAsync(device_stage.p, stage.data(), bytes, cudaMemcpyHostToDevice,
                                       ctx.stream));
            ple_lookup(local, x, e, ctx.stream);
            double copy = timer.stop_ms() * 1000;
            double us   = std::chrono::duration<double, std::micro>(clock::now() - start).count();
            if (i && us < best_total) {
                best_total = us;
                best_copy  = copy;
                best_gather =
                    std::chrono::duration<double, std::micro>(gathered_end - gathered_begin)
                        .count();
            }
        }
        report(fmt, n, "staged", best_total, bytes);
        std::printf("    CPU gather %.2f us, H2D+decode %.2f us (same sample)\n", best_gather,
                    best_copy);
    }
}
} // namespace

int main() {
    DeviceContext ctx;
    bench(ctx, true);
    bench(ctx, false);
}
