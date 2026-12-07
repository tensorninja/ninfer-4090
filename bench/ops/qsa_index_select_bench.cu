#include "ninfer/ops/qsa_indexer.h"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace ninfer;
using namespace ninfer::ops;

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

__global__ void fill(__nv_bfloat16* dst, unsigned n, unsigned seed) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        unsigned u = i + seed;
        u ^= u >> 16;
        u *= 0x21f0aaad;
        u ^= u >> 15;
        u *= 0x735a2d97;
        u ^= u >> 15;
        dst[i] = __float2bfloat16(static_cast<int>(u) * 0x1p-31f);
    }
}

void run(int b, int t, int context) {
    const int l = (context + 63) / 64, m = b * l;
    DeviceBuffer keys(m * 4096ULL), query(b * t * 1024ULL), out(b * t * 512ULL * 4), n(b * t * 4),
        tables(m * 4), rows(b * 4), starts(b * 4);
    Tensor q(query.p, DType::BF16, {512, t, b}), ids(out.p, DType::I32, {512, t, b}),
        counts(n.p, DType::I32, {t, b});
    QsaIndexBatch batch{{keys.p, DType::BF16, {128, 16, m}},
                        {tables.p, DType::I32, {l, b}},
                        {rows.p, DType::I32, {b}},
                        {starts.p, DType::I32, {b}}};
    std::vector<int> table(m), r(b), p(b, context - t);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), std::mt19937(123));
    std::iota(r.begin(), r.end(), 0);
    tables.copy_from_host(table.data(), tables.bytes);
    rows.copy_from_host(r.data(), rows.bytes);
    starts.copy_from_host(p.data(), starts.bytes);
    for (auto* buf : {&keys, &query})
        fill<<<(buf->bytes / 2 + 255) / 256, 256>>>(static_cast<__nv_bfloat16*>(buf->p),
                                                    buf->bytes / 2, buf == &keys ? 413 : 23);
    WorkspaceArena work(qsa_index_select_workspace_capacity_bytes(b, context, t, t));
    auto call = [&] { qsa_index_select(q, batch, context, ids, counts, work, nullptr); };
    for (int i = 0; i < 3; ++i) call();
    cudaEvent_t a, z;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&z));
    float best = 1e9f;
    for (int i = 0; i < (t == 1 ? 80 : 20); ++i) {
        check(cudaEventRecord(a));
        call();
        check(cudaEventRecord(z));
        check(cudaEventSynchronize(z));
        float ms;
        check(cudaEventElapsedTime(&ms, a, z));
        best = std::min(best, ms);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(z));
    std::printf("B=%d T=%d context=%d min_us=%.2f scratch=%zu\n", b, t, context, 1000 * best,
                work.capacity());
}
} // namespace

int main() {
    for (int b : {1, 8})
        for (int c : {4096, 32768, 131072, 262144}) run(b, 1, c);
    for (int c : {32768, 131072}) run(1, 4096, c);
}
