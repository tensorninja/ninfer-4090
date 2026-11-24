#include "ninfer/ops/embedding_rmsnorm.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kEps = 1.0e-6F;

constexpr ReductionCriterion embedding_rmsnorm_criterion() {
    return {/*relative_l2*/ 2.0e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 4.0e-3};
}

// Deterministic BF16 table value with a per-row scale, cheap enough for the real 201024 rows.
std::uint16_t table_bits(std::int64_t row, std::int32_t d) {
    std::uint32_t h = static_cast<std::uint32_t>(row) * 2654435761U ^ static_cast<std::uint32_t>(d) * 40503U;
    h ^= h >> 15;
    h *= 2246822519U;
    h ^= h >> 13;
    const float unit  = static_cast<float>(h & 0xffffU) / 32768.0F - 1.0F;
    const float scale = 0.01F + static_cast<float>(row % 97) * 0.05F;
    return f32_to_bf16(unit * scale);
}

struct Table {
    std::int32_t D = 0;
    std::int32_t V = 0;
    bool host     = false;
    std::uint16_t* host_ptr = nullptr;
    DeviceBuffer device;
    void* ptr = nullptr;

    Table(std::int32_t d, std::int32_t v, bool mapped_host) : D(d), V(v), host(mapped_host) {
        const std::size_t bytes = static_cast<std::size_t>(D) * V * 2;
        if (host) {
            cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host_ptr), bytes, cudaHostAllocMapped),
                       "cudaHostAlloc mapped");
            cuda_check(cudaHostGetDevicePointer(&ptr, host_ptr, 0), "cudaHostGetDevicePointer");
        } else {
            device = DeviceBuffer(bytes);
            ptr    = device.p;
        }
        std::vector<std::uint16_t> chunk;
        constexpr std::int64_t kRows = 4096;
        for (std::int64_t r0 = 0; r0 < V; r0 += kRows) {
            const std::int64_t rows = std::min<std::int64_t>(kRows, V - r0);
            chunk.resize(static_cast<std::size_t>(rows) * D);
            for (std::int64_t r = 0; r < rows; ++r) {
                for (std::int32_t d = 0; d < D; ++d) chunk[r * D + d] = table_bits(r0 + r, d);
            }
            if (host) {
                std::copy(chunk.begin(), chunk.end(), host_ptr + r0 * D);
            } else {
                device.copy_from_host(chunk.data(), chunk.size() * 2,
                                      static_cast<std::size_t>(r0) * D * 2);
            }
        }
    }
    ~Table() {
        if (host_ptr != nullptr) { cudaFreeHost(host_ptr); }
    }
    Table(const Table&)            = delete;
    Table& operator=(const Table&) = delete;
};

int run_case(const Table& table, const std::vector<int>& ids, std::uint32_t seed) {
    const std::int32_t D    = table.D;
    const std::string label = std::string("embedding_rmsnorm D=") + std::to_string(D) +
                              " V=" + std::to_string(table.V) + " T=" + std::to_string(ids.size()) +
                              (table.host ? " mapped-host" : " device");
    std::vector<float> weight(D);
    fill_uniform(weight, seed, 0.25F, 1.75F);
    round_to_bf16(weight);
    const std::int32_t T = static_cast<std::int32_t>(ids.size());
    std::vector<double> ref(static_cast<std::size_t>(D) * T);
    for (std::int32_t t = 0; t < T; ++t) {
        double ss = 0.0;
        std::vector<double> e(D);
        for (std::int32_t d = 0; d < D; ++d) {
            e[d] = bf16_to_f32(table_bits(ids[t], d));
            ss += e[d] * e[d];
        }
        const double r = 1.0 / std::sqrt(ss / D + static_cast<double>(kEps));
        for (std::int32_t d = 0; d < D; ++d) {
            ref[static_cast<std::size_t>(t) * D + d] = static_cast<double>(weight[d]) * e[d] * r;
        }
    }

    DeviceBuffer d_ids = to_device_i32(ids);
    DeviceBuffer d_w   = to_device_bf16(weight);
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(D) * T * 2);
    d_out.fill(0xff);
    Tensor t_ids(d_ids.p, DType::I32, {T});
    Tensor t_table(table.ptr, DType::BF16, {D, table.V});
    Tensor t_w(d_w.p, DType::BF16, {D});
    Tensor t_out(d_out.data(), DType::BF16, {D, T});
    ops::embedding_rmsnorm(t_ids, t_table, t_w, kEps, t_out, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(d_out.data(), ref.size()), ref,
                                    embedding_rmsnorm_criterion());
    failures += d_out.verify_guards(label);
    return failures;
}

std::vector<int> make_ids(std::int32_t T, std::int32_t V, std::uint32_t seed) {
    std::vector<int> ids(T);
    std::uint32_t s = seed;
    for (auto& id : ids) {
        s  = s * 1664525U + 1013904223U;
        id = static_cast<int>(s % static_cast<std::uint32_t>(V));
    }
    ids[0] = V - 1; // last padded row
    if (T > 1) { ids[1] = 0; }
    if (T > 2) { ids[2] = 200057; } // last real token
    return ids;
}

// BF16 output bits of one call over `ids`.
std::vector<std::uint16_t> embed_bits(const Table& table, const std::vector<int>& ids,
                                      const std::vector<float>& weight) {
    const std::int32_t T = static_cast<std::int32_t>(ids.size());
    DeviceBuffer d_ids   = to_device_i32(ids);
    DeviceBuffer d_w     = to_device_bf16(weight);
    DeviceBuffer d_out(static_cast<std::size_t>(table.D) * T * 2);
    Tensor t_ids(d_ids.p, DType::I32, {T});
    Tensor t_table(table.ptr, DType::BF16, {table.D, table.V});
    Tensor t_w(d_w.p, DType::BF16, {table.D});
    Tensor t_out(d_out.p, DType::BF16, {table.D, T});
    ops::embedding_rmsnorm(t_ids, t_table, t_w, kEps, t_out, nullptr);
    cuda_synchronize();
    return from_device<std::uint16_t>(d_out.p, static_cast<std::size_t>(table.D) * T);
}

// A token's output bits do not depend on the call width or on the column it occupies.
int run_call_invariance(const Table& table, std::uint32_t seed) {
    const std::string label = "embedding_rmsnorm invariance D=" + std::to_string(table.D);
    std::vector<float> weight(table.D);
    fill_uniform(weight, seed, 0.25F, 1.75F);
    round_to_bf16(weight);
    const std::vector<int> ids              = make_ids(4700, table.V, seed);
    const std::vector<std::uint16_t> full   = embed_bits(table, ids, weight);
    const std::size_t D                     = static_cast<std::size_t>(table.D);
    for (const std::int32_t width : {1, 2, 63, 64, 65, 513, 4096}) {
        for (const std::int32_t offset : {0, 5, 601}) {
            const std::vector<int> sub(ids.begin() + offset, ids.begin() + offset + width);
            const std::vector<std::uint16_t> part = embed_bits(table, sub, weight);
            for (std::size_t i = 0; i < part.size(); ++i) {
                if (part[i] != full[offset * D + i]) {
                    std::cerr << label << ": width " << width << " offset " << offset
                              << " element " << i << " differs from the full call\n";
                    return 1;
                }
            }
        }
    }
    std::cout << "    " << label
              << ": bit-identical across widths {1,2,63,64,65,513,4096} and offsets\n";
    return 0;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    constexpr std::int32_t kD = 2304;
    constexpr std::int32_t kV = 201024;
    int failures              = 0;
    std::uint32_t seed        = 3300U;
    if (!insufficient_cuda_memory(static_cast<std::size_t>(kD) * kV * 2)) {
        const Table device(kD, kV, false);
        for (const std::int32_t T : {1, 3, 8, 64, 513}) {
            failures += run_case(device, make_ids(T, kV, seed), seed);
            ++seed;
        }
    }
    {
        const Table host(kD, kV, true);
        failures += run_case(host, make_ids(4096, kV, seed), seed);
        failures += run_case(host, make_ids(2, kV, seed + 1), seed + 1);
        failures += run_call_invariance(host, seed + 3);
    }
    {
        const Table small(256, 300, false);
        failures += run_case(small, std::vector<int>{299, 0, 7, 7, 150}, seed + 2);
    }
    std::cout << (failures ? "FAIL" : "OK") << " embedding_rmsnorm\n";
    return failures ? 1 : 0;
}
