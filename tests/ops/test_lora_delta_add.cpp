// Qualification suite for ops::lora_delta_add.
//
// The oracle evaluates `destination + B * (A * x)` naively in FP64 from the
// represented BF16 inputs, per token and per site, honouring the same adapter
// routing the Op is given. It shares no staging, accumulation order, or
// workspace with the kernel.
//
// Three shapes of evidence:
//   * a canary whose delta is a single analytically known entry, which pins
//     factor orientation, row/column order and banked adapter indexing;
//   * dense random factors at registered site geometries, against the oracle;
//   * routing, including a negative index that must leave a column untouched.

#include "ninfer/ops/lora.h"
#include "ops/launcher/lora_delta.h"
#include "ops/op_tester.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// A rank-r contraction of BF16 factors accumulated in FP32. The rank bound is
// small, so the criterion follows BF16 output storage rather than depth.
constexpr PointwiseCriterion lora_bf16_criterion() {
    return {/*absolute*/ 3.0e-5, /*relative*/ 6.0e-3};
}

struct SiteShape {
    const char* name;
    std::int32_t n;
    std::int32_t k;
};

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

// x is [K,T] column-major over tokens; a is [rank,K]; b is [n,rank]; dest is [N,T].
// Every plane is banked: adapter i begins i * plane elements later.
std::vector<double> lora_oracle(const std::vector<float>& dest, const std::vector<float>& x,
                                const std::vector<float>& a, const std::vector<float>& b,
                                const std::vector<std::int32_t>& adapters, std::int32_t n,
                                std::int32_t k, std::int32_t rank, std::int32_t tokens) {
    std::vector<double> expected(dest.begin(), dest.end());
    const std::size_t a_plane = static_cast<std::size_t>(rank) * k;
    const std::size_t b_plane = static_cast<std::size_t>(n) * rank;
    const std::int32_t span   = tokens / static_cast<std::int32_t>(adapters.size());

    for (std::int32_t token = 0; token < tokens; ++token) {
        const std::int32_t adapter =
            adapters[adapters.size() == 1 ? 0 : static_cast<std::size_t>(token / span)];
        if (adapter < 0) { continue; }
        const std::size_t a_base = static_cast<std::size_t>(adapter) * a_plane;
        const std::size_t b_base = static_cast<std::size_t>(adapter) * b_plane;

        std::vector<double> temp(static_cast<std::size_t>(rank), 0.0);
        for (std::int32_t j = 0; j < rank; ++j) {
            double sum = 0.0;
            for (std::int32_t column = 0; column < k; ++column) {
                sum += static_cast<double>(a[a_base + static_cast<std::size_t>(j) * k + column]) *
                       static_cast<double>(x[static_cast<std::size_t>(token) * k + column]);
            }
            temp[static_cast<std::size_t>(j)] = sum;
        }
        for (std::int32_t row = 0; row < n; ++row) {
            double sum = 0.0;
            for (std::int32_t j = 0; j < rank; ++j) {
                sum += static_cast<double>(b[b_base + static_cast<std::size_t>(row) * rank + j]) *
                       temp[static_cast<std::size_t>(j)];
            }
            expected[static_cast<std::size_t>(token) * n + row] += sum;
        }
    }
    return expected;
}

struct SiteBuffers {
    GuardedDeviceBuffer a;
    GuardedDeviceBuffer b;
    GuardedDeviceBuffer dest;
    std::vector<float> host_a;
    std::vector<float> host_b;
    std::vector<float> host_dest;
    std::int32_t n = 0;
    std::int32_t k = 0;

    SiteBuffers(std::size_t a_bytes, std::size_t b_bytes, std::size_t dest_bytes)
        : a(a_bytes), b(b_bytes), dest(dest_bytes) {}
};

int run_dense_case(const char* label, const SiteShape& shape, std::int32_t rank,
                   std::int32_t tokens, std::int32_t adapter_count,
                   const std::vector<std::int32_t>& adapters, std::uint32_t seed) {
    const std::size_t a_count    = static_cast<std::size_t>(adapter_count) * rank * shape.k;
    const std::size_t b_count    = static_cast<std::size_t>(adapter_count) * shape.n * rank;
    const std::size_t x_count    = static_cast<std::size_t>(shape.k) * tokens;
    const std::size_t dest_count = static_cast<std::size_t>(shape.n) * tokens;

    std::vector<float> host_a(a_count), host_b(b_count), host_x(x_count), host_dest(dest_count);
    fill_uniform(host_a, seed, -0.08f, 0.08f);
    fill_uniform(host_b, seed + 1, -0.08f, 0.08f);
    fill_uniform(host_x, seed + 2, -4.0f, 4.0f);
    fill_uniform(host_dest, seed + 3, -6.0f, 6.0f);
    round_to_bf16(host_a);
    round_to_bf16(host_b);
    round_to_bf16(host_x);
    round_to_bf16(host_dest);

    const auto expected =
        lora_oracle(host_dest, host_x, host_a, host_b, adapters, shape.n, shape.k, rank, tokens);

    const auto a_bits    = encode_bf16(host_a);
    const auto b_bits    = encode_bf16(host_b);
    const auto x_bits    = encode_bf16(host_x);
    const auto dest_bits = encode_bf16(host_dest);

    GuardedDeviceBuffer device_a(a_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_b(b_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(x_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_dest(dest_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_index(adapters.size() * sizeof(std::int32_t));
    device_a.copy_from_host(a_bits.data(), device_a.bytes());
    device_b.copy_from_host(b_bits.data(), device_b.bytes());
    device_x.copy_from_host(x_bits.data(), device_x.bytes());
    device_dest.copy_from_host(dest_bits.data(), device_dest.bytes());
    device_index.copy_from_host(adapters.data(), device_index.bytes());

    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = rank;
    group.adapter_count = adapter_count;
    group.site_count    = 1;
    group.sites[0]      = ops::LoraSite{
        .a                = device_a.data(),
        .b                = device_b.data(),
        .n                = shape.n,
        .k                = shape.k,
        .a_adapter_stride = static_cast<std::size_t>(rank) * shape.k * sizeof(std::uint16_t),
        .b_adapter_stride = static_cast<std::size_t>(shape.n) * rank * sizeof(std::uint16_t),
    };

    Tensor x_tensor(device_x.data(), DType::BF16, {shape.k, tokens});
    Tensor dest_tensor(device_dest.data(), DType::BF16, {shape.n, tokens});
    Tensor index_tensor(device_index.data(), DType::I32,
                        {static_cast<std::int32_t>(adapters.size())});
    std::array<Tensor*, 1> destinations{&dest_tensor};

    DeviceArena workspace(ops::lora_delta_add_workspace_capacity_bytes(rank, 1, tokens, tokens) +
                          4096);
    ops::lora_delta_add(x_tensor, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_dest.data(), dest_count),
                                   expected, lora_bf16_criterion());
    failures += verify_exact("lora_delta_add x unchanged",
                             from_device<std::uint16_t>(device_x.data(), x_count), x_bits);
    failures += verify_exact("lora_delta_add A unchanged",
                             from_device<std::uint16_t>(device_a.data(), a_count), a_bits);
    failures += verify_exact("lora_delta_add B unchanged",
                             from_device<std::uint16_t>(device_b.data(), b_count), b_bits);
    failures += device_dest.verify_guards(label);
    failures += device_x.verify_guards("lora_delta_add x");
    return failures;
}

// A rank-one one-hot pair: A[slot,column]=1 and B[row,slot]=c, so the delta is
// exactly c*x[column,t] at output row `row` and nothing anywhere else.
int run_canary_case(const char* label, const SiteShape& shape, std::int32_t rank,
                    std::int32_t tokens, std::int32_t slot, std::int32_t row, std::int32_t column,
                    float constant) {
    const std::size_t a_count    = static_cast<std::size_t>(rank) * shape.k;
    const std::size_t b_count    = static_cast<std::size_t>(shape.n) * rank;
    const std::size_t x_count    = static_cast<std::size_t>(shape.k) * tokens;
    const std::size_t dest_count = static_cast<std::size_t>(shape.n) * tokens;

    std::vector<float> host_a(a_count, 0.0f), host_b(b_count, 0.0f);
    host_a[static_cast<std::size_t>(slot) * shape.k + column] = 1.0f;
    host_b[static_cast<std::size_t>(row) * rank + slot]       = constant;

    std::vector<float> host_x(x_count), host_dest(dest_count, 0.0f);
    fill_uniform(host_x, 4242, -4.0f, 4.0f);
    round_to_bf16(host_x);

    const auto a_bits    = encode_bf16(host_a);
    const auto b_bits    = encode_bf16(host_b);
    const auto x_bits    = encode_bf16(host_x);
    const auto dest_bits = encode_bf16(host_dest);

    GuardedDeviceBuffer device_a(a_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_b(b_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(x_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_dest(dest_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_index(sizeof(std::int32_t));
    const std::int32_t uniform = 0;
    device_a.copy_from_host(a_bits.data(), device_a.bytes());
    device_b.copy_from_host(b_bits.data(), device_b.bytes());
    device_x.copy_from_host(x_bits.data(), device_x.bytes());
    device_dest.copy_from_host(dest_bits.data(), device_dest.bytes());
    device_index.copy_from_host(&uniform, sizeof(uniform));

    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = rank;
    group.adapter_count = 1;
    group.site_count    = 1;
    group.sites[0]      = ops::LoraSite{
        .a                = device_a.data(),
        .b                = device_b.data(),
        .n                = shape.n,
        .k                = shape.k,
        .a_adapter_stride = static_cast<std::size_t>(rank) * shape.k * sizeof(std::uint16_t),
        .b_adapter_stride = static_cast<std::size_t>(shape.n) * rank * sizeof(std::uint16_t),
    };

    Tensor x_tensor(device_x.data(), DType::BF16, {shape.k, tokens});
    Tensor dest_tensor(device_dest.data(), DType::BF16, {shape.n, tokens});
    Tensor index_tensor(device_index.data(), DType::I32, {1});
    std::array<Tensor*, 1> destinations{&dest_tensor};

    DeviceArena workspace(ops::lora_delta_add_workspace_capacity_bytes(rank, 1, tokens, tokens) +
                          4096);
    ops::lora_delta_add(x_tensor, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();

    const auto observed = from_device_bf16(device_dest.data(), dest_count);
    std::vector<double> expected(dest_count, 0.0);
    for (std::int32_t token = 0; token < tokens; ++token) {
        expected[static_cast<std::size_t>(token) * shape.n + row] =
            static_cast<double>(constant) *
            static_cast<double>(host_x[static_cast<std::size_t>(token) * shape.k + column]);
    }

    int failures = verify_pointwise(label, observed, expected, lora_bf16_criterion());
    // Every other output row must remain exactly the zero it started as.
    std::int64_t stray = 0;
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t output = 0; output < shape.n; ++output) {
            if (output == row) { continue; }
            if (observed[static_cast<std::size_t>(token) * shape.n + output] != 0.0) { ++stray; }
        }
    }
    if (stray != 0) {
        std::cerr << label << ": " << stray << " entries outside the canary row were disturbed\n";
        ++failures;
    }
    failures += device_dest.verify_guards(label);
    return failures;
}

int run_group_routing_case(std::int32_t rank, std::int32_t tokens, std::int32_t adapter_count,
                           const std::vector<std::int32_t>& adapters, bool inkling = false) {
    const std::vector<SiteShape> shapes =
        inkling
            ? std::vector<SiteShape>{{"query", 3072, 2304}, {"relative", 384, 2304},
                                     {"gate", 3072, 2304},  {"sink", 24, 2304},
                                     {"key", 1024, 2304},   {"value", 1024, 2304}}
            : std::vector<SiteShape>{
                  {"query", 384, 512}, {"gate", 384, 512}, {"key", 128, 512}, {"value", 128, 512}};
    const int kColumns = shapes.front().k;
    // Distinct input views for K and V; the remaining sites share Q.
    const auto input_offset = [&](std::size_t i) -> std::size_t {
        return inkling && i >= 4 ? (i - 3) * kColumns * tokens : 0;
    };

    const std::size_t x_count = static_cast<std::size_t>(kColumns) * tokens;
    std::vector<float> host_x(x_count * (inkling ? 3 : 1));
    fill_uniform(host_x, 909, -4.0f, 4.0f);
    round_to_bf16(host_x);
    const auto x_bits = encode_bf16(host_x);
    GuardedDeviceBuffer device_x(host_x.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(x_bits.data(), device_x.bytes());

    GuardedDeviceBuffer device_index(adapters.size() * sizeof(std::int32_t));
    device_index.copy_from_host(adapters.data(), device_index.bytes());

    std::vector<std::unique_ptr<SiteBuffers>> buffers;
    std::vector<Tensor> dest_tensors;
    dest_tensors.reserve(shapes.size());

    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = rank;
    group.adapter_count = adapter_count;
    group.site_count    = static_cast<std::int32_t>(shapes.size());

    for (std::size_t index = 0; index < shapes.size(); ++index) {
        const SiteShape& shape       = shapes[index];
        const std::size_t a_count    = static_cast<std::size_t>(adapter_count) * rank * shape.k;
        const std::size_t b_count    = static_cast<std::size_t>(adapter_count) * shape.n * rank;
        const std::size_t dest_count = static_cast<std::size_t>(shape.n) * tokens;

        auto site = std::make_unique<SiteBuffers>(a_count * sizeof(std::uint16_t),
                                                  b_count * sizeof(std::uint16_t),
                                                  dest_count * sizeof(std::uint16_t));
        site->n = shape.n;
        site->k = shape.k;
        site->host_a.resize(a_count);
        site->host_b.resize(b_count);
        site->host_dest.resize(dest_count);
        fill_uniform(site->host_a, 100 + static_cast<std::uint32_t>(index) * 7, -0.08f, 0.08f);
        fill_uniform(site->host_b, 200 + static_cast<std::uint32_t>(index) * 7, -0.08f, 0.08f);
        fill_uniform(site->host_dest, 300 + static_cast<std::uint32_t>(index) * 7, -6.0f, 6.0f);
        round_to_bf16(site->host_a);
        round_to_bf16(site->host_b);
        round_to_bf16(site->host_dest);
        site->a.copy_from_host(encode_bf16(site->host_a).data(), site->a.bytes());
        site->b.copy_from_host(encode_bf16(site->host_b).data(), site->b.bytes());
        site->dest.copy_from_host(encode_bf16(site->host_dest).data(), site->dest.bytes());

        group.sites[index] = ops::LoraSite{
            .a                = site->a.data(),
            .b                = site->b.data(),
            .n                = shape.n,
            .k                = shape.k,
            .a_adapter_stride = static_cast<std::size_t>(rank) * shape.k * sizeof(std::uint16_t),
            .b_adapter_stride = static_cast<std::size_t>(shape.n) * rank * sizeof(std::uint16_t),
        };
        buffers.push_back(std::move(site));
    }
    for (auto& site : buffers) {
        dest_tensors.push_back(Tensor(site->dest.data(), DType::BF16, {site->n, tokens}));
    }

    std::vector<Tensor*> destinations;
    destinations.reserve(dest_tensors.size());
    for (auto& tensor : dest_tensors) { destinations.push_back(&tensor); }

    std::vector<Tensor> inputs;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        inputs.emplace_back(static_cast<std::uint16_t*>(device_x.data()) + input_offset(i),
                            DType::BF16, std::initializer_list<int>{kColumns, tokens});
    }
    Tensor index_tensor(device_index.data(), DType::I32,
                        {static_cast<std::int32_t>(adapters.size())});

    DeviceArena workspace(
        ops::lora_delta_add_workspace_capacity_bytes(
            rank, static_cast<std::int32_t>(shapes.size()), tokens, tokens) +
        4096);
    ops::lora_delta_add(inputs, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();

    int failures = 0;
    for (std::size_t index = 0; index < shapes.size(); ++index) {
        SiteBuffers& site            = *buffers[index];
        const std::size_t dest_count = static_cast<std::size_t>(site.n) * tokens;
        const auto begin             = host_x.begin() + input_offset(index);
        const auto expected = lora_oracle(site.host_dest, {begin, begin + x_count}, site.host_a,
                                          site.host_b, adapters, site.n, site.k, rank, tokens);
        const std::string label =
            std::string("lora_delta_add group site ") + shapes[index].name;
        failures += verify_pointwise(label.c_str(), from_device_bf16(site.dest.data(), dest_count),
                                     expected, lora_bf16_criterion());
        failures += site.dest.verify_guards(label.c_str());
        if (inkling) {
            // Replay the same tokens as singleton calls; check every output bit,
            // independently of the FP64 check of the grouped result above.
            const auto grouped = from_device<std::uint16_t>(site.dest.data(), dest_count);
            site.dest.copy_from_host(encode_bf16(site.host_dest).data(), site.dest.bytes());
            ops::LoraGroup one = group;
            one.site_count     = 1;
            one.sites[0]       = group.sites[index];
            for (int t = 0; t < tokens; ++t) {
                auto x    = inputs[index].slice(1, t, 1);
                auto y    = dest_tensors[index].slice(1, t, 1);
                auto slot = index_tensor.slice(0, t / (tokens / index_tensor.ne[0]), 1);
                std::array<Tensor*, 1> out{&y};
                ops::lora_delta_add(x, one, slot, out, workspace, nullptr);
            }
            failures +=
                verify_exact("grouped/singleton",
                             from_device<std::uint16_t>(site.dest.data(), dest_count), grouped);
        }
    }
    return failures;
}

// A negative index must leave its column bit-identical, not merely close.
int run_base_column_is_untouched_case() {
    constexpr std::int32_t kRank = 16;
    constexpr std::int32_t kN = 256, kK = 512, kTokens = 8;
    const std::vector<std::int32_t> adapters{-1, 0, 1, 0, -1, 1, 0, -1};

    const std::size_t a_count    = static_cast<std::size_t>(2) * kRank * kK;
    const std::size_t b_count    = static_cast<std::size_t>(2) * kN * kRank;
    const std::size_t x_count    = static_cast<std::size_t>(kK) * kTokens;
    const std::size_t dest_count = static_cast<std::size_t>(kN) * kTokens;

    std::vector<float> host_a(a_count), host_b(b_count), host_x(x_count), host_dest(dest_count);
    fill_uniform(host_a, 11, -0.1f, 0.1f);
    fill_uniform(host_b, 12, -0.1f, 0.1f);
    fill_uniform(host_x, 13, -4.0f, 4.0f);
    fill_uniform(host_dest, 14, -6.0f, 6.0f);
    round_to_bf16(host_a);
    round_to_bf16(host_b);
    round_to_bf16(host_x);
    round_to_bf16(host_dest);
    const auto dest_bits = encode_bf16(host_dest);

    GuardedDeviceBuffer device_a(a_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_b(b_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(x_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_dest(dest_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_index(adapters.size() * sizeof(std::int32_t));
    device_a.copy_from_host(encode_bf16(host_a).data(), device_a.bytes());
    device_b.copy_from_host(encode_bf16(host_b).data(), device_b.bytes());
    device_x.copy_from_host(encode_bf16(host_x).data(), device_x.bytes());
    device_dest.copy_from_host(dest_bits.data(), device_dest.bytes());
    device_index.copy_from_host(adapters.data(), device_index.bytes());

    ops::LoraGroup group;
    group.rank          = kRank;
    group.stored_rank   = kRank;
    group.adapter_count = 2;
    group.site_count    = 1;
    group.sites[0]      = ops::LoraSite{
        .a                = device_a.data(),
        .b                = device_b.data(),
        .n                = kN,
        .k                = kK,
        .a_adapter_stride = static_cast<std::size_t>(kRank) * kK * sizeof(std::uint16_t),
        .b_adapter_stride = static_cast<std::size_t>(kN) * kRank * sizeof(std::uint16_t),
    };

    Tensor x_tensor(device_x.data(), DType::BF16, {kK, kTokens});
    Tensor dest_tensor(device_dest.data(), DType::BF16, {kN, kTokens});
    Tensor index_tensor(device_index.data(), DType::I32,
                        {static_cast<std::int32_t>(adapters.size())});
    std::array<Tensor*, 1> destinations{&dest_tensor};

    DeviceArena workspace(
        ops::lora_delta_add_workspace_capacity_bytes(kRank, 1, kTokens, kTokens) + 4096);
    ops::lora_delta_add(x_tensor, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();

    const auto observed = from_device<std::uint16_t>(device_dest.data(), dest_count);
    int failures        = 0;
    for (std::int32_t token = 0; token < kTokens; ++token) {
        if (adapters[static_cast<std::size_t>(token)] >= 0) { continue; }
        for (std::int32_t row = 0; row < kN; ++row) {
            const std::size_t index = static_cast<std::size_t>(token) * kN + row;
            if (observed[index] != dest_bits[index]) {
                std::cerr << "lora_delta_add base column " << token << " row " << row
                          << " changed: " << dest_bits[index] << " -> " << observed[index] << "\n";
                ++failures;
                break;
            }
        }
    }
    const auto expected = lora_oracle(host_dest, host_x, host_a, host_b, adapters, kN, kK, kRank,
                                      kTokens);
    failures += verify_pointwise("lora_delta_add mixed routing",
                                 from_device_bf16(device_dest.data(), dest_count), expected,
                                 lora_bf16_criterion());
    failures += device_dest.verify_guards("lora_delta_add mixed routing");
    return failures;
}

// A bank stored at rank 64 evaluated at a leading rank of 16. The trailing rows of A and
// columns of B hold garbage, which the call must not read: the result follows the oracle over
// the leading factors alone. With that remainder zeroed, the full-rank call must then produce
// the same bits as the leading-rank call, which is what lets a caller that knows its adapter's
// rank skip the zero padding.
int run_leading_rank_case(std::int32_t tokens) {
    constexpr std::int32_t kStored = 64, kRank = 16, kN = 1024, kK = 5120;
    const std::vector<std::int32_t> adapters{1, -1, 0, 1};
    const std::int32_t adapter_count = 2;
    const std::size_t a_count        = static_cast<std::size_t>(adapter_count) * kStored * kK;
    const std::size_t b_count        = static_cast<std::size_t>(adapter_count) * kN * kStored;
    const std::size_t x_count        = static_cast<std::size_t>(kK) * tokens;
    const std::size_t dest_count     = static_cast<std::size_t>(kN) * tokens;

    std::vector<float> host_a(a_count), host_b(b_count), host_x(x_count), host_dest(dest_count);
    fill_uniform(host_a, 71, -0.08f, 0.08f);
    fill_uniform(host_b, 72, -0.08f, 0.08f);
    fill_uniform(host_x, 73, -4.0f, 4.0f);
    fill_uniform(host_dest, 74, -6.0f, 6.0f);
    round_to_bf16(host_a);
    round_to_bf16(host_b);
    round_to_bf16(host_x);
    round_to_bf16(host_dest);
    // Negative zeros in every column, so the arms below see a zero correction meet a signed zero.
    for (std::size_t index = 0; index < dest_count; index += 7) { host_dest[index] = -0.0f; }

    // The leading factors, packed at rank 16, are what the oracle sees.
    std::vector<float> lead_a(static_cast<std::size_t>(adapter_count) * kRank * kK);
    std::vector<float> lead_b(static_cast<std::size_t>(adapter_count) * kN * kRank);
    for (std::int32_t adapter = 0; adapter < adapter_count; ++adapter) {
        for (std::int32_t r = 0; r < kRank; ++r) {
            for (std::int32_t c = 0; c < kK; ++c) {
                lead_a[(static_cast<std::size_t>(adapter) * kRank + r) * kK + c] =
                    host_a[(static_cast<std::size_t>(adapter) * kStored + r) * kK + c];
            }
        }
        for (std::int32_t row = 0; row < kN; ++row) {
            for (std::int32_t r = 0; r < kRank; ++r) {
                lead_b[(static_cast<std::size_t>(adapter) * kN + row) * kRank + r] =
                    host_b[(static_cast<std::size_t>(adapter) * kN + row) * kStored + r];
            }
        }
    }
    const auto expected =
        lora_oracle(host_dest, host_x, lead_a, lead_b, adapters, kN, kK, kRank, tokens);

    const auto dest_bits = encode_bf16(host_dest);
    GuardedDeviceBuffer device_a(a_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_b(b_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(x_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_dest(dest_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_index(adapters.size() * sizeof(std::int32_t));
    device_a.copy_from_host(encode_bf16(host_a).data(), device_a.bytes());
    device_b.copy_from_host(encode_bf16(host_b).data(), device_b.bytes());
    device_x.copy_from_host(encode_bf16(host_x).data(), device_x.bytes());
    device_dest.copy_from_host(dest_bits.data(), device_dest.bytes());
    device_index.copy_from_host(adapters.data(), device_index.bytes());

    ops::LoraGroup group;
    group.rank          = kRank;
    group.stored_rank   = kStored;
    group.adapter_count = adapter_count;
    group.site_count    = 1;
    group.sites[0]      = ops::LoraSite{
             .a                = device_a.data(),
             .b                = device_b.data(),
             .n                = kN,
             .k                = kK,
             .a_adapter_stride = static_cast<std::size_t>(kStored) * kK * sizeof(std::uint16_t),
             .b_adapter_stride = static_cast<std::size_t>(kN) * kStored * sizeof(std::uint16_t),
    };
    Tensor x_tensor(device_x.data(), DType::BF16, {kK, tokens});
    Tensor dest_tensor(device_dest.data(), DType::BF16, {kN, tokens});
    Tensor index_tensor(device_index.data(), DType::I32,
                        {static_cast<std::int32_t>(adapters.size())});
    std::array<Tensor*, 1> destinations{&dest_tensor};
    DeviceArena workspace(ops::lora_delta_add_workspace_capacity_bytes(kStored, 1, tokens, tokens) +
                          4096);

    const std::string label = "lora_delta_add leading rank T=" + std::to_string(tokens);
    ops::lora_delta_add(x_tensor, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();
    const auto leading = from_device<std::uint16_t>(device_dest.data(), dest_count);
    int failures = verify_pointwise(label.c_str(), from_device_bf16(device_dest.data(), dest_count),
                                    expected, lora_bf16_criterion());

    // Zero the remainder, as a bank stages a lower-rank adapter, and evaluate at full rank.
    for (std::int32_t adapter = 0; adapter < adapter_count; ++adapter) {
        for (std::int32_t r = kRank; r < kStored; ++r) {
            for (std::int32_t c = 0; c < kK; ++c) {
                host_a[(static_cast<std::size_t>(adapter) * kStored + r) * kK + c] = 0.0f;
            }
        }
        for (std::int32_t row = 0; row < kN; ++row) {
            for (std::int32_t r = kRank; r < kStored; ++r) {
                host_b[(static_cast<std::size_t>(adapter) * kN + row) * kStored + r] = 0.0f;
            }
        }
    }
    device_a.copy_from_host(encode_bf16(host_a).data(), device_a.bytes());
    device_b.copy_from_host(encode_bf16(host_b).data(), device_b.bytes());
    device_dest.copy_from_host(dest_bits.data(), device_dest.bytes());
    group.rank = kStored;
    ops::lora_delta_add(x_tensor, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();
    failures += verify_exact((label + " equals zero-padded full rank").c_str(),
                             from_device<std::uint16_t>(device_dest.data(), dest_count), leading);

    // Adapter 1 never trained this site, so the union stages it as zeros. Its correction is then
    // exactly zero, and its columns must keep the destination's bits, negative zeros included, as
    // a call that skipped the site would.
    for (std::size_t index = a_count / 2; index < a_count; ++index) { host_a[index] = 0.0f; }
    for (std::size_t index = b_count / 2; index < b_count; ++index) { host_b[index] = 0.0f; }
    device_a.copy_from_host(encode_bf16(host_a).data(), device_a.bytes());
    device_b.copy_from_host(encode_bf16(host_b).data(), device_b.bytes());
    device_dest.copy_from_host(dest_bits.data(), device_dest.bytes());
    ops::lora_delta_add(x_tensor, group, index_tensor, destinations, workspace, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> skipped = leading;
    const std::int32_t span            = tokens / static_cast<std::int32_t>(adapters.size());
    for (std::int32_t token = 0; token < tokens; ++token) {
        if (adapters[static_cast<std::size_t>(token / span)] != 1) { continue; }
        for (std::int32_t row = 0; row < kN; ++row) {
            const std::size_t index = static_cast<std::size_t>(token) * kN + row;
            skipped[index]          = dest_bits[index];
        }
    }
    failures += verify_exact((label + " zero correction equals skipped site").c_str(),
                             from_device<std::uint16_t>(device_dest.data(), dest_count), skipped);
    failures += device_dest.verify_guards(label.c_str());
    return failures;
}

// lora_shrink_launch, the FP32 shrink linear_swiglu calls, at every blocked dispatch shape. Four
// active sites of distinct K with their own inputs and one inactive site; three adapters stored at
// `stored` rank, mixed within the four-column tiles with skips; T leaves 0 to 3 columns in the last
// tile. Each selected column must equal, word for word, a one-column call of the narrow kernel
// over the same column. Every entry of a skipped column or of the inactive site keeps its sentinel.
int run_shrink_route_case(std::int32_t rank, std::int32_t stored, std::int32_t tokens) {
    constexpr std::int32_t kAdapters = 3, kRows = 8;
    constexpr std::array<std::int32_t, 5> kColumns{5120, 2056, 0, 1024, 4104};
    constexpr std::int32_t kSites = static_cast<std::int32_t>(kColumns.size());
    constexpr int kSentinel       = 0x7b; // every temp word starts as 0x7b7b7b7b

    std::vector<std::int32_t> adapters(static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) { adapters[t] = t % 5 == 3 ? -1 : (t / 3) % 3; }
    GuardedDeviceBuffer device_index(adapters.size() * sizeof(std::int32_t));
    device_index.copy_from_host(adapters.data(), device_index.bytes());
    Tensor index_tensor(device_index.data(), DType::I32, {tokens});

    std::size_t x_count = 0;
    for (const std::int32_t k : kColumns) { x_count += static_cast<std::size_t>(k) * tokens; }
    std::vector<float> host_x(x_count);
    fill_uniform(host_x, 4001, -4.0f, 4.0f);
    round_to_bf16(host_x);
    GuardedDeviceBuffer device_x(x_count * sizeof(std::uint16_t));
    device_x.copy_from_host(encode_bf16(host_x).data(), device_x.bytes());

    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = stored;
    group.adapter_count = kAdapters;
    group.site_count    = kSites;
    std::vector<std::unique_ptr<SiteBuffers>> buffers;
    std::vector<Tensor> inputs;
    std::size_t offset = 0;
    for (std::int32_t i = 0; i < kSites; ++i) {
        const std::int32_t k = kColumns[i];
        auto* x              = static_cast<std::uint16_t*>(device_x.data()) + offset;
        inputs.emplace_back(x, DType::BF16, std::initializer_list<int>{k == 0 ? 8 : k, tokens});
        if (k == 0) continue;
        offset += static_cast<std::size_t>(k) * tokens;
        const std::size_t a_count = static_cast<std::size_t>(kAdapters) * stored * k;
        const std::size_t b_count = static_cast<std::size_t>(kAdapters) * kRows * stored;
        auto site                 = std::make_unique<SiteBuffers>(a_count * sizeof(std::uint16_t),
                                                                  b_count * sizeof(std::uint16_t), 16);
        site->host_a.resize(a_count);
        fill_uniform(site->host_a, 4100 + static_cast<std::uint32_t>(i), -0.08f, 0.08f);
        round_to_bf16(site->host_a);
        site->a.copy_from_host(encode_bf16(site->host_a).data(), site->a.bytes());
        site->b.fill(0);
        group.sites[i] = ops::LoraSite{
            .a                = site->a.data(),
            .b                = site->b.data(),
            .n                = kRows,
            .k                = k,
            .a_adapter_stride = static_cast<std::size_t>(stored) * k * sizeof(std::uint16_t),
            .b_adapter_stride = static_cast<std::size_t>(kRows) * stored * sizeof(std::uint16_t),
        };
        buffers.push_back(std::move(site));
    }

    const std::size_t per_column = static_cast<std::size_t>(kSites) * rank;
    const std::size_t words      = per_column * tokens;
    GuardedDeviceBuffer blocked(words * sizeof(float)), narrow(words * sizeof(float));
    blocked.fill(kSentinel);
    narrow.fill(kSentinel);
    ops::detail::lora_shrink_launch(inputs, group, index_tensor,
                                    static_cast<float*>(blocked.data()), nullptr);
    std::vector<Tensor> column(inputs.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        if (adapters[t] < 0) continue;
        for (std::size_t i = 0; i < inputs.size(); ++i) column[i] = inputs[i].slice(1, t, 1);
        ops::detail::lora_shrink_launch(column, group, index_tensor.slice(0, t, 1),
                                        static_cast<float*>(narrow.data()) + t * per_column,
                                        nullptr);
    }
    cuda_synchronize();

    const std::string label = "lora_shrink_launch r" + std::to_string(rank) + "/" +
                              std::to_string(stored) + " T=" + std::to_string(tokens);
    const auto observed = from_device<std::uint32_t>(blocked.data(), words);
    int failures =
        verify_exact(label.c_str(), observed, from_device<std::uint32_t>(narrow.data(), words));
    std::uint32_t sentinel = 0;
    std::memset(&sentinel, kSentinel, sizeof(sentinel));
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t s = 0; s < kSites; ++s) {
            const bool selected = adapters[t] >= 0 && kColumns[s] != 0;
            for (std::int32_t r = 0; r < rank; ++r) {
                if ((observed[t * per_column + s * rank + r] == sentinel) != selected) continue;
                std::cerr << label << ": entry t=" << t << " site " << s << " rank " << r
                          << (selected ? " was not written\n" : " was written\n");
                return failures + 1;
            }
        }
    }
    failures += blocked.verify_guards(label.c_str());
    failures += narrow.verify_guards(label.c_str());
    return failures;
}

int run_rejection_cases() {
    int failures = 0;
    GuardedDeviceBuffer buffer(1024);
    Tensor x(buffer.data(), DType::BF16, {64, 4});
    Tensor destination(buffer.data(), DType::BF16, {32, 4});
    Tensor index(buffer.data(), DType::I32, {4});
    std::array<Tensor*, 1> destinations{&destination};
    DeviceArena workspace(4096);

    ops::LoraGroup valid;
    valid.rank          = 16;
    valid.stored_rank   = 16;
    valid.adapter_count = 1;
    valid.site_count    = 1;
    valid.sites[0] = ops::LoraSite{.a                = buffer.data(),
                                   .b                = buffer.data(),
                                   .n                = 32,
                                   .k                = 64,
                                   .a_adapter_stride = 0,
                                   .b_adapter_stride = 0};

    const auto expect_throw = [&](const char* label, auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return; } catch (...) {
            std::cerr << label << ": wrong exception type\n";
            ++failures;
            return;
        }
        std::cerr << label << ": expected rejection\n";
        ++failures;
    };

    expect_throw("unregistered rank", [&] {
        ops::LoraGroup group = valid;
        group.rank           = 12;
        ops::lora_delta_add(x, group, index, destinations, workspace, nullptr);
    });
    expect_throw("rank above stored rank", [&] {
        ops::LoraGroup group = valid;
        group.rank           = 32;
        ops::lora_delta_add(x, group, index, destinations, workspace, nullptr);
    });
    expect_throw("site count above bound", [&] {
        ops::LoraGroup group = valid;
        group.site_count     = ops::kMaximumLoraSites + 1;
        ops::lora_delta_add(x, group, index, destinations, workspace, nullptr);
    });
    expect_throw("adapter index dtype", [&] {
        Tensor wrong(buffer.data(), DType::BF16, {4});
        ops::lora_delta_add(x, valid, wrong, destinations, workspace, nullptr);
    });
    expect_throw("adapter index extent", [&] {
        Tensor wrong(buffer.data(), DType::I32, {3});
        ops::lora_delta_add(x, valid, wrong, destinations, workspace, nullptr);
    });
    expect_throw("site K disagrees with activation", [&] {
        ops::LoraGroup group = valid;
        group.sites[0].k     = 63;
        ops::lora_delta_add(x, group, index, destinations, workspace, nullptr);
    });
    expect_throw("banked site without stride", [&] {
        ops::LoraGroup group = valid;
        group.adapter_count  = 2;
        ops::lora_delta_add(x, group, index, destinations, workspace, nullptr);
    });
    expect_throw("capacity query rejects an unordered interval",
                 [&] { (void)ops::lora_delta_add_workspace_capacity_bytes(16, 1, 8, 4); });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cerr << "lora_delta_add: no CUDA device; skipping\n";
        return 77;
    }

    int failures = 0;

    // Registered site geometries at the 27B target, decode and prefill widths.
    const std::array<SiteShape, 4> registered{SiteShape{"attention/query", 6144, 5120},
                                              SiteShape{"attention/key", 1024, 5120},
                                              SiteShape{"attention/output", 5120, 6144},
                                              SiteShape{"mlp/down", 5120, 17408}};
    for (const SiteShape& shape : registered) {
        for (const std::int32_t tokens : {1, 4, 8}) {
            const std::string label = std::string("lora_delta_add dense ") + shape.name + " T=" +
                                      std::to_string(tokens);
            failures += run_dense_case(label.c_str(), shape, 16, tokens, 1,
                                       std::vector<std::int32_t>{0}, 77 + tokens);
        }
    }
    {
        const SiteShape prefill{"attention/key", 1024, 5120};
        failures += run_dense_case("lora_delta_add dense attention/key T=1024", prefill, 16, 1024,
                                   1, std::vector<std::int32_t>{0}, 5150);
    }

    // Every registered bank rank.
    for (const std::int32_t rank : {8, 16, 32, 64}) {
        const SiteShape shape{"rank sweep", 512, 1024};
        const std::string label =
            std::string("lora_delta_add rank ") + std::to_string(rank);
        failures += run_dense_case(label.c_str(), shape, rank, 17, 1, std::vector<std::int32_t>{0},
                                   31 + rank);
    }

    // Canary: orientation, indexing, and isolation.
    failures += run_canary_case("lora_delta_add canary attention/query",
                                SiteShape{"attention/query", 6144, 5120}, 16, 4,
                                /*slot*/ 0, /*row*/ 4097, /*column*/ 3001, /*constant*/ 2.0f);
    failures += run_canary_case("lora_delta_add canary shared-A slot",
                                SiteShape{"attention/gate", 6144, 5120}, 16, 4,
                                /*slot*/ 1, /*row*/ 11, /*column*/ 5119, /*constant*/ -3.0f);
    failures += run_canary_case("lora_delta_add canary mlp/down",
                                SiteShape{"mlp/down", 5120, 17408}, 8, 3,
                                /*slot*/ 7, /*row*/ 5119, /*column*/ 17407, /*constant*/ 1.5f);

    // Routing: banked adapters, mixed within one batch, and the base column.
    failures += run_group_routing_case(16, 8, 1, std::vector<std::int32_t>{0});
    failures += run_group_routing_case(16, 8, 3, std::vector<std::int32_t>{0, 1, 2, 1, 0, 2, 2, 0});
    failures += run_group_routing_case(32, 6, 8,
                                       std::vector<std::int32_t>{7, 6, 5, 4, 3, 2});
    failures += run_group_routing_case(16, 5, 2, std::vector<std::int32_t>{1, -1, 0, -1, 1});
    failures += run_base_column_is_untouched_case();
    failures += run_group_routing_case(16, 12, 2, {1, -1, 0}, true);
    failures += run_group_routing_case(16, 21, 2, {1, -1, 0}, true);
    // Wide enough for every tile of the blocked shrink at several ranks, with columns that mix
    // adapters and skips inside a tile. The singleton replays take the narrow shrink, so a column's
    // bits must not depend on the call width or on the kernel that evaluates it.
    for (const auto& [rank, tokens] :
         std::initializer_list<std::pair<std::int32_t, std::int32_t>>{{16, 40},
                                                                      {16, 128},
                                                                      {16, 256},
                                                                      {32, 520},
                                                                      {32, 64},
                                                                      {8, 128},
                                                                      {8, 520},
                                                                      {64, 64},
                                                                      {64, 128}}) {
        std::vector<std::int32_t> adapters(static_cast<std::size_t>(tokens));
        for (std::int32_t t = 0; t < tokens; ++t) { adapters[t] = t % 5 == 3 ? -1 : (t / 3) % 2; }
        failures += run_group_routing_case(rank, tokens, 2, adapters, true);
    }
    failures += run_dense_case("Inkling output", {"output", 2304, 3072}, 16, 3, 1, {0}, 303);
    failures += run_dense_case("BF16-aligned tails", {"tail", 39, 257}, 16, 21, 2, {1, -1, 0}, 305);

    // A [width, batch] verify tile routes per sequence: one index entry covers `width` columns.
    // T=12 with 3 entries is width 4; T=12 with 6 entries is width 2.
    failures += run_group_routing_case(16, 12, 3, std::vector<std::int32_t>{2, 0, 1});
    failures += run_group_routing_case(16, 12, 2, std::vector<std::int32_t>{1, -1, 0, 1, -1, 0});
    failures += run_dense_case("lora_delta_add per-sequence routing",
                               SiteShape{"attention/key", 1024, 5120}, 16, 8, 4,
                               std::vector<std::int32_t>{3, -1, 1, 0}, 6161);

    // Leading-rank evaluation of a wider bank, through the narrow and blocked shrinks.
    failures += run_leading_rank_case(4);
    failures += run_leading_rank_case(32);
    failures += run_leading_rank_case(256);

    // The FP32 shrink at each blocked shape: four active sites hold sum K = 12304, so the narrow
    // kernel stops at T * rank = 426 and outputs = 4 T rank pick <1,8>, <2,8>, <4,8> and <8,16>.
    for (const auto& [rank, stored, tokens] :
         std::initializer_list<std::array<std::int32_t, 3>>{{16, 16, 66},
                                                            {8, 32, 101},
                                                            {16, 32, 130},
                                                            {64, 64, 50},
                                                            {32, 64, 203},
                                                            {64, 64, 67},
                                                            {8, 8, 1100},
                                                            {16, 64, 601},
                                                            {64, 64, 130}}) {
        failures += run_shrink_route_case(rank, stored, tokens);
    }

    failures += run_rejection_cases();

    if (failures != 0) {
        std::cerr << "lora_delta_add: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "lora_delta_add: all cases passed\n";
    return 0;
}
