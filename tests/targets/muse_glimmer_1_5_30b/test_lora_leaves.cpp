// The Muse Glimmer 1.5 30B Variant's LoRA leaves at the real model shapes, on synthetic weights.
//
// Each leaf runs once uncorrected and once with a two-adapter bank (stored rank 16) whose selectors
// mix -1, 0 and 1, per column or per equal run of columns as a DFlash-2 verify tile routes them.
// The materialized sites (query, key, value, gate, output, down) are checked against the
// represented uncorrected output plus the FP64 B (A x) of the BF16 input the codec encodes. The
// fused SwiGLU product is checked against its complete FP64 formula: the exactly decoded gate and
// up weights against the represented INT8 codec, plus the FP64 corrections of the BF16 input.
// Columns whose selector is negative must reproduce the uncorrected leaf bit for bit, every
// column's bits must not depend on the call width, and every workspace high-water must fit the
// capacity query.

#include "core/arena.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "targets/muse_glimmer_1_5_30b/impl/config.h"
#include "targets/muse_glimmer_1_5_30b/impl/variant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using Variant    = ninfer::targets::muse_glimmer_1_5_30b::detail::Variant;
using TextConfig = ninfer::targets::muse_glimmer_1_5_30b::detail::TextConfig;
using ninfer::targets::muse_glimmer_1_5_30b::detail::AttentionProjectionPayload;
using ninfer::targets::muse_glimmer_1_5_30b::detail::FeedForwardPayload;

namespace {

constexpr std::int32_t kStoredRank   = 16;
constexpr std::int32_t kAdapters     = 2;
constexpr std::int32_t kHidden       = TextConfig::hidden;
constexpr std::int32_t kQuery        = TextConfig::query_size;
constexpr std::int32_t kKv           = TextConfig::kv_size;
constexpr std::int32_t kIntermediate = TextConfig::intermediate;
// Distinct input columns; column t uses pattern t % kPatterns and selector
// kSelectors[(t / span) % 7], so every (pattern, adapter) pair occurs at the wider calls.
constexpr std::int32_t kPatterns                 = 5;
constexpr std::array<std::int32_t, 7> kSelectors = {{1, -1, 0, 0, -1, 1, 1}};

// lora_delta_add's criterion: a low-rank contraction added to a represented BF16 output and
// stored as BF16 (tests/ops/test_lora_delta_add.cpp).
constexpr PointwiseCriterion kDeltaCriterion{/*absolute*/ 3.0e-5, /*relative*/ 6.0e-3};
// fractional_linear_swiglu's TokenInt8 criterion (tests/ops/affine_linear/test_linear.cpp):
// Frobenius and peak error relative to the reference peak.
constexpr double kSwiGluRelative = 0.007;
constexpr double kSwiGluPeak     = 0.014;

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::vector<float> uniform(std::size_t count, std::uint32_t seed, float scale) {
    std::vector<float> values(count);
    fill_uniform(values, seed, -scale, scale);
    round_to_bf16(values);
    return values;
}

// A synthetic Q4G256_F16SO affine-n8-k128 projection [n,k] with its exact decode.
struct FractionalWeight {
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<std::uint8_t> codes;
    std::vector<half> params;
    DeviceBuffer device;
    Weight weight{};

    FractionalWeight(std::int32_t rows, std::int32_t columns, std::uint32_t seed)
        : n(rows), k(columns), codes(static_cast<std::size_t>(rows) * columns / 2),
          params(static_cast<std::size_t>(rows) * columns / 256 * 2) {
        std::mt19937 rng(seed);
        for (auto& byte : codes) { byte = static_cast<std::uint8_t>(rng() % 256); }
        for (std::size_t g = 0; g < params.size() / 2; ++g) {
            params[2 * g]     = __float2half((1 + rng() % 127) * 0.000034f);
            params[2 * g + 1] = __float2half(-8.5f + static_cast<float>(rng() % 512) / 256.f);
        }
        device = DeviceBuffer(codes.size() + params.size() * sizeof(half));
        cuda_check(cudaMemcpy(device.p, codes.data(), codes.size(), cudaMemcpyHostToDevice),
                   "weight codes");
        auto* scales = static_cast<std::uint8_t*>(device.p) + codes.size();
        cuda_check(
            cudaMemcpy(scales, params.data(), params.size() * sizeof(half), cudaMemcpyHostToDevice),
            "weight params");
        weight.qdata       = device.p;
        weight.scales      = scales;
        weight.n           = rows;
        weight.k           = columns;
        weight.group       = 256;
        weight.scale_dtype = DType::FP16;
        weight.layout      = QuantLayout::AffineN8K128;
        weight.qtype       = QType::Q4G256_F16SO;
    }

    // BF16((q + offset) * scale) of element (r, j).
    [[nodiscard]] float decode(std::int32_t r, std::int32_t j) const {
        const std::size_t tile = static_cast<std::size_t>(r / 8) * (k / 128) + j / 128;
        const std::size_t idx =
            tile * 512 + (r % 8) * 64 + (j / 4 % 4) * 16 + (j / 32 % 4) * 4 + j % 4;
        const int q         = (codes[idx] >> (4 * (j / 16 % 2))) & 15;
        const std::size_t g = (static_cast<std::size_t>(r / 8) * (k / 256) + j / 256) * 8 + r % 8;
        const float scale   = __half2float(params[g * 2]);
        const float offset  = __half2float(params[g * 2 + 1]);
        return bf16_to_f32(f32_to_bf16((static_cast<float>(q) + offset) * scale));
    }
};

// One banked site: a [adapter][stored_rank][k], b [adapter][n][stored_rank], BF16-represented.
struct Site {
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<float> a;
    std::vector<float> b;
    DeviceBuffer a_device;
    DeviceBuffer b_device;

    Site(std::int32_t rows, std::int32_t columns, std::uint32_t seed, float a_scale, float b_scale)
        : n(rows), k(columns),
          a(uniform(static_cast<std::size_t>(kAdapters) * kStoredRank * columns, seed, a_scale)),
          b(uniform(static_cast<std::size_t>(kAdapters) * rows * kStoredRank, seed + 1U, b_scale)),
          a_device(to_device(bf16_bits(a))), b_device(to_device(bf16_bits(b))) {}

    [[nodiscard]] ops::LoraSite device() const {
        return {a_device.p,
                b_device.p,
                n,
                k,
                static_cast<std::size_t>(kStoredRank) * k * 2,
                static_cast<std::size_t>(n) * kStoredRank * 2};
    }

    // B[a][:, :rank] (A[a][:rank, :] input) in FP64.
    [[nodiscard]] std::vector<double> delta(int adapter, int rank,
                                            std::span<const double> input) const {
        std::vector<double> shrink(rank);
        const float* plane = a.data() + static_cast<std::size_t>(adapter) * kStoredRank * k;
        for (int r = 0; r < rank; ++r) {
            for (std::int32_t c = 0; c < k; ++c) {
                shrink[r] +=
                    static_cast<double>(plane[static_cast<std::size_t>(r) * k + c]) * input[c];
            }
        }
        std::vector<double> out(n);
        const float* rows = b.data() + static_cast<std::size_t>(adapter) * n * kStoredRank;
        for (std::int32_t row = 0; row < n; ++row) {
            for (int r = 0; r < rank; ++r) {
                out[row] +=
                    static_cast<double>(rows[static_cast<std::size_t>(row) * kStoredRank + r]) *
                    shrink[r];
            }
        }
        return out;
    }
};

ops::LoraGroup group_of(int rank, std::initializer_list<const Site*> sites) {
    ops::LoraGroup group;
    group.rank          = rank;
    group.stored_rank   = kStoredRank;
    group.adapter_count = kAdapters;
    group.site_count    = static_cast<std::int32_t>(sites.size());
    int index           = 0;
    for (const Site* site : sites) { group.sites[index++] = site->device(); }
    return group;
}

// One call's routing: `tokens` columns, one selector per `span` consecutive columns.
struct Routing {
    std::int32_t tokens = 0;
    std::int32_t span   = 1;
    DeviceBuffer selectors;

    Routing(std::int32_t tokens_in, std::int32_t span_in) : tokens(tokens_in), span(span_in) {
        std::vector<std::int32_t> entries(tokens / span);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            entries[i] = kSelectors[i % kSelectors.size()];
        }
        selectors = to_device(entries);
    }

    [[nodiscard]] int adapter(std::int32_t t) const {
        return kSelectors[static_cast<std::size_t>(t / span) % kSelectors.size()];
    }

    [[nodiscard]] Tensor index() const { return Tensor(selectors.p, DType::I32, {tokens / span}); }
};

// A BF16 input [rows,T] cycling kPatterns columns, and its token INT8 codec.
struct Input {
    std::int32_t rows   = 0;
    std::int32_t tokens = 0;
    std::vector<std::vector<double>> patterns;
    DeviceBuffer bf16;
    DeviceBuffer codes;
    DeviceBuffer scales;
    DeviceBuffer sums;

    Input(std::int32_t rows_in, std::int32_t tokens_in, std::uint32_t seed, float scale)
        : rows(rows_in), tokens(tokens_in) {
        std::vector<float> x(static_cast<std::size_t>(rows) * tokens);
        for (int p = 0; p < kPatterns; ++p) {
            const std::vector<float> column =
                uniform(rows, seed + static_cast<std::uint32_t>(p), scale);
            patterns.emplace_back(column.begin(), column.end());
        }
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::vector<double>& column = patterns[t % kPatterns];
            for (std::int32_t r = 0; r < rows; ++r) {
                x[static_cast<std::size_t>(t) * rows + r] = static_cast<float>(column[r]);
            }
        }
        bf16 = to_device(bf16_bits(x));
        allocate_codec();
        ops::quantize_token_int8(matrix(), codec(), nullptr);
    }

    // Codec storage only, for a codec a leaf writes.
    Input(std::int32_t rows_in, std::int32_t tokens_in) : rows(rows_in), tokens(tokens_in) {
        allocate_codec();
    }

    void allocate_codec() {
        codes  = DeviceBuffer(static_cast<std::size_t>(rows) * tokens);
        scales = DeviceBuffer(static_cast<std::size_t>(tokens) * sizeof(half));
        sums   = DeviceBuffer(static_cast<std::size_t>(tokens) * (rows / 256) * 4);
    }

    [[nodiscard]] Tensor matrix() const { return Tensor(bf16.p, DType::BF16, {rows, tokens}); }

    [[nodiscard]] ops::TokenInt8 codec() const {
        return {Tensor(codes.p, DType::I8, {rows, tokens}), Tensor(scales.p, DType::FP16, {tokens}),
                Tensor(sums.p, DType::I32, {tokens, rows / 256})};
    }

    // The represented INT8 input code * scale of each pattern's first column.
    [[nodiscard]] std::vector<std::vector<double>> decoded_codec() const {
        const auto code_bytes =
            from_device<std::int8_t>(codes, static_cast<std::size_t>(rows) * tokens);
        const auto scale_bits = from_device<std::uint16_t>(scales, tokens);
        std::vector<std::vector<double>> out;
        for (int p = 0; p < std::min(kPatterns, tokens); ++p) {
            half h;
            std::memcpy(&h, &scale_bits[p], sizeof(h));
            const double s = __half2float(h);
            std::vector<double> column(rows);
            for (std::int32_t r = 0; r < rows; ++r) {
                column[r] = code_bytes[static_cast<std::size_t>(p) * rows + r] * s;
            }
            out.push_back(std::move(column));
        }
        return out;
    }
};

struct Output {
    std::int32_t rows;
    DeviceBuffer storage;
    Tensor tensor;

    Output(std::int32_t rows_in, std::int32_t tokens)
        : rows(rows_in), storage(static_cast<std::size_t>(rows_in) * tokens * 2),
          tensor(storage.p, DType::BF16, {rows_in, tokens}) {
        storage.fill(0);
    }

    [[nodiscard]] std::vector<std::uint16_t> bits(std::int32_t tokens) const {
        return from_device<std::uint16_t>(storage, static_cast<std::size_t>(rows) * tokens);
    }
};

std::vector<double> column_of(const std::vector<std::uint16_t>& bits, std::int32_t rows,
                              std::int32_t t) {
    std::vector<double> out(rows);
    for (std::int32_t r = 0; r < rows; ++r) {
        out[r] = bf16_to_f32(bits[static_cast<std::size_t>(t) * rows + r]);
    }
    return out;
}

// Negative-selector columns of `corrected` against `base`, bit for bit.
int verify_unselected(const std::string& label, const Routing& routing,
                      const std::vector<std::uint16_t>& corrected,
                      const std::vector<std::uint16_t>& base, std::int32_t rows) {
    std::vector<std::uint16_t> got;
    std::vector<std::uint16_t> expected;
    for (std::int32_t t = 0; t < routing.tokens; ++t) {
        if (routing.adapter(t) >= 0) { continue; }
        const std::size_t begin = static_cast<std::size_t>(t) * rows;
        got.insert(got.end(), corrected.begin() + begin, corrected.begin() + begin + rows);
        expected.insert(expected.end(), base.begin() + begin, base.begin() + begin + rows);
    }
    return verify_exact((label + " unselected columns").c_str(), got, expected);
}

int verify_workspace(const std::string& label, const WorkspaceArena& workspace,
                     std::size_t capacity) {
    if (workspace.used() != 0 || workspace.peak_used() > capacity) {
        std::cerr << label << ": workspace peak " << workspace.peak_used()
                  << " exceeds its capacity query " << capacity << '\n';
        return 1;
    }
    return 0;
}

class Fixture {
public:
    Fixture()
        : query_w_(kQuery, kHidden, 0x101U), key_w_(kKv, kHidden, 0x102U),
          value_w_(kKv, kHidden, 0x103U), gate_w_(kQuery, kHidden, 0x104U),
          output_w_(kHidden, kQuery, 0x105U), mlp_gate_w_(kIntermediate, kHidden, 0x106U),
          mlp_up_w_(kIntermediate, kHidden, 0x107U), mlp_down_w_(kHidden, kIntermediate, 0x108U),
          query_(kQuery, kHidden, 0x201U, 0.03f, 0.3f), key_(kKv, kHidden, 0x203U, 0.03f, 0.3f),
          value_(kKv, kHidden, 0x205U, 0.03f, 0.3f), gate_(kQuery, kHidden, 0x207U, 0.03f, 0.3f),
          output_(kHidden, kQuery, 0x209U, 0.03f, 0.3f),
          mlp_gate_(kIntermediate, kHidden, 0x20bU, 0.03f, 0.3f),
          mlp_up_(kIntermediate, kHidden, 0x20dU, 0.03f, 0.3f),
          mlp_down_(kHidden, kIntermediate, 0x20fU, 0.02f, 0.3f) {
        attention_ = AttentionProjectionPayload{query_w_.weight, key_w_.weight, value_w_.weight,
                                                gate_w_.weight, output_w_.weight};
        feed_forward_ =
            FeedForwardPayload{mlp_gate_w_.weight, mlp_up_w_.weight, mlp_down_w_.weight};
    }

    int run(std::int32_t tokens, std::int32_t span, int rank) {
        const std::string label = "T=" + std::to_string(tokens) + " span=" + std::to_string(span) +
                                  " rank=" + std::to_string(rank);
        const Routing routing(tokens, span);
        int failures = run_attention(routing, rank, label);
        failures += run_output(routing, rank, label);
        failures += run_feed_forward(routing, rank, label);
        return failures;
    }

private:
    // Each (output, pattern, adapter, rank)'s first bits, to hold every later width to them.
    int verify_invariant(const std::string& label, const std::string& name, const Routing& routing,
                         int rank, const std::vector<std::uint16_t>& bits, std::int32_t rows) {
        int failures = 0;
        for (std::int32_t t = 0; t < routing.tokens; ++t) {
            const auto key   = std::make_tuple(name, t % kPatterns, routing.adapter(t), rank);
            const auto begin = bits.begin() + static_cast<std::ptrdiff_t>(t) * rows;
            const std::vector<std::uint16_t> column(begin, begin + rows);
            const auto [found, inserted] = invariant_.emplace(key, column);
            if (!inserted && found->second != column) {
                std::cerr << label << ' ' << name << ": column " << t
                          << " differs from the same input at another width\n";
                failures = 1;
            }
        }
        return failures;
    }

    // A materialized site: the represented uncorrected output plus the FP64 correction of
    // `input`'s column.
    int verify_delta(const std::string& label, const Site& site, const Routing& routing, int rank,
                     const std::vector<std::uint16_t>& base,
                     const std::vector<std::uint16_t>& corrected,
                     const std::vector<std::vector<double>>& inputs) {
        std::map<std::pair<int, int>, std::vector<double>> deltas;
        std::vector<double> got(base.size());
        std::vector<double> reference(base.size());
        for (std::int32_t t = 0; t < routing.tokens; ++t) {
            const int adapter                = routing.adapter(t);
            const std::vector<double>* delta = nullptr;
            if (adapter >= 0) {
                const auto key = std::make_pair(t % kPatterns, adapter);
                auto found     = deltas.find(key);
                if (found == deltas.end()) {
                    found = deltas.emplace(key, site.delta(adapter, rank, inputs[t])).first;
                }
                delta = &found->second;
            }
            for (std::int32_t row = 0; row < site.n; ++row) {
                const std::size_t i = static_cast<std::size_t>(t) * site.n + row;
                got[i]              = bf16_to_f32(corrected[i]);
                reference[i] = bf16_to_f32(base[i]) + (delta != nullptr ? (*delta)[row] : 0.0);
            }
        }
        return verify_pointwise(label, got, reference, kDeltaCriterion) +
               verify_unselected(label, routing, corrected, base, site.n);
    }

    static std::vector<std::vector<double>> per_column(const Input& input) {
        std::vector<std::vector<double>> out;
        for (std::int32_t t = 0; t < input.tokens; ++t) {
            out.push_back(input.patterns[t % kPatterns]);
        }
        return out;
    }

    int run_attention(const Routing& routing, int rank, const std::string& label) {
        const std::int32_t tokens = routing.tokens;
        const Input x(kHidden, tokens, 0x301U, 1.0f);
        Output q0(kQuery, tokens), k0(kKv, tokens), v0(kKv, tokens), g0(kQuery, tokens);
        Output q1(kQuery, tokens), k1(kKv, tokens), v1(kKv, tokens), g1(kQuery, tokens);
        const std::size_t capacity = Variant::lora_workspace_capacity_bytes(rank, tokens);
        WorkspaceArena workspace(capacity);
        Variant::project_attention(attention_, x.codec(), q0.tensor, k0.tensor, v0.tensor,
                                   g0.tensor, nullptr);
        Variant::project_attention_lora(
            attention_, x.codec(), x.matrix(), group_of(rank, {&query_, &key_, &value_, &gate_}),
            routing.index(), q1.tensor, k1.tensor, v1.tensor, g1.tensor, workspace, nullptr);
        cuda_synchronize();
        const auto inputs = per_column(x);
        int failures      = 0;
        const std::array<std::tuple<const char*, const Site*, Output*, Output*>, 4> sites{{
            {"query", &query_, &q0, &q1},
            {"key", &key_, &k0, &k1},
            {"value", &value_, &v0, &v1},
            {"gate", &gate_, &g0, &g1},
        }};
        for (const auto& [name, site, base, corrected] : sites) {
            const auto base_bits      = base->bits(tokens);
            const auto corrected_bits = corrected->bits(tokens);
            failures += verify_delta(label + " attention " + name, *site, routing, rank, base_bits,
                                     corrected_bits, inputs);
            failures += verify_invariant(label, name, routing, rank, corrected_bits, site->n);
        }
        return failures + verify_workspace(label + " attention", workspace, capacity);
    }

    int run_output(const Routing& routing, int rank, const std::string& label) {
        const std::int32_t tokens = routing.tokens;
        const Input gated(kQuery, tokens, 0x401U, 1.0f);
        Output y0(kHidden, tokens), y1(kHidden, tokens);
        const std::size_t capacity = Variant::lora_workspace_capacity_bytes(rank, tokens);
        WorkspaceArena workspace(capacity);
        Variant::project_output(attention_, gated.codec(), y0.tensor, nullptr);
        Variant::project_output_lora(attention_, gated.codec(), gated.matrix(),
                                     group_of(rank, {&output_}), routing.index(), y1.tensor,
                                     workspace, nullptr);
        cuda_synchronize();
        const auto corrected = y1.bits(tokens);
        return verify_delta(label + " output", output_, routing, rank, y0.bits(tokens), corrected,
                            per_column(gated)) +
               verify_invariant(label, "output", routing, rank, corrected, kHidden) +
               verify_workspace(label + " output", workspace, capacity);
    }

    // FP64 decoded gate and up dots of the sampled rows against each pattern's codec.
    void cache_swiglu_base(const Input& x) {
        if (!swiglu_rows_.empty()) { return; }
        const auto decoded = x.decoded_codec();
        for (std::int32_t r = 0; r < kIntermediate; r += kIntermediate / 256) {
            swiglu_rows_.push_back(r);
        }
        swiglu_base_.assign(kPatterns, std::vector<std::array<double, 2>>(swiglu_rows_.size()));
        std::vector<double> gate_row(kHidden), up_row(kHidden);
        for (std::size_t i = 0; i < swiglu_rows_.size(); ++i) {
            for (std::int32_t j = 0; j < kHidden; ++j) {
                gate_row[j] = mlp_gate_w_.decode(swiglu_rows_[i], j);
                up_row[j]   = mlp_up_w_.decode(swiglu_rows_[i], j);
            }
            for (int p = 0; p < kPatterns; ++p) {
                double g = 0.0, u = 0.0;
                for (std::int32_t j = 0; j < kHidden; ++j) {
                    g += gate_row[j] * decoded[p][j];
                    u += up_row[j] * decoded[p][j];
                }
                swiglu_base_[p][i] = {g, u};
            }
        }
    }

    int run_feed_forward(const Routing& routing, int rank, const std::string& label) {
        const std::int32_t tokens = routing.tokens;
        const Input x(kHidden, tokens, 0x501U, 1.0f);
        if (tokens >= kPatterns) { cache_swiglu_base(x); }
        Input product0(kIntermediate, tokens), product1(kIntermediate, tokens);
        Output mlp0(kIntermediate, tokens), mlp1(kIntermediate, tokens);
        Output y0(kHidden, tokens), y1(kHidden, tokens), down(kHidden, tokens);
        const std::size_t capacity = Variant::lora_workspace_capacity_bytes(rank, tokens);
        WorkspaceArena workspace(capacity);
        Variant::feed_forward(feed_forward_, x.codec(), mlp0.tensor, product0.codec(), y0.tensor,
                              nullptr);
        Variant::feed_forward_lora(feed_forward_, x.codec(), x.matrix(),
                                   group_of(rank, {&mlp_gate_, &mlp_up_}),
                                   group_of(rank, {&mlp_down_}), routing.index(), mlp1.tensor,
                                   product1.codec(), y1.tensor, workspace, nullptr);
        // The uncorrected down projection of the corrected product, which the down site corrects.
        const std::array<ops::AffineProjection, 1> jobs{
            ops::AffineProjection{.weight = mlp_down_w_.weight, .out = down.tensor}};
        ops::fractional_linear(product1.codec(), jobs, nullptr);
        cuda_synchronize();

        int failures           = verify_workspace(label + " feed-forward", workspace, capacity);
        const auto mlp_base    = mlp0.bits(tokens);
        const auto mlp_bits    = mlp1.bits(tokens);
        const auto y_corrected = y1.bits(tokens);
        failures +=
            verify_unselected(label + " swiglu", routing, mlp_bits, mlp_base, kIntermediate);
        failures +=
            verify_unselected(label + " down", routing, y_corrected, y0.bits(tokens), kHidden);
        failures += verify_invariant(label, "swiglu", routing, rank, mlp_bits, kIntermediate);
        failures += verify_invariant(label, "down", routing, rank, y_corrected, kHidden);

        // The fused product against its complete formula, on the sampled rows.
        if (!swiglu_rows_.empty()) {
            std::map<std::pair<int, int>, std::pair<std::vector<double>, std::vector<double>>>
                deltas;
            double squared = 0.0, norm = 0.0, peak_reference = 0.0, peak_error = 0.0;
            for (std::int32_t t = 0; t < tokens; ++t) {
                const int pattern = t % kPatterns;
                const int adapter = routing.adapter(t);
                const std::pair<std::vector<double>, std::vector<double>>* delta = nullptr;
                if (adapter >= 0) {
                    const auto key = std::make_pair(pattern, adapter);
                    auto found     = deltas.find(key);
                    if (found == deltas.end()) {
                        const std::vector<double>& in = x.patterns[pattern];
                        found                         = deltas
                                    .emplace(key, std::make_pair(mlp_gate_.delta(adapter, rank, in),
                                                                 mlp_up_.delta(adapter, rank, in)))
                                    .first;
                    }
                    delta = &found->second;
                }
                for (std::size_t i = 0; i < swiglu_rows_.size(); ++i) {
                    const std::int32_t row = swiglu_rows_[i];
                    double g               = swiglu_base_[pattern][i][0];
                    double u               = swiglu_base_[pattern][i][1];
                    if (delta != nullptr) {
                        g += delta->first[row];
                        u += delta->second[row];
                    }
                    g                      = bf16_to_f32(f32_to_bf16(static_cast<float>(g)));
                    u                      = bf16_to_f32(f32_to_bf16(static_cast<float>(u)));
                    const double reference = g / (1.0 + std::exp(-g)) * u;
                    const double error =
                        bf16_to_f32(mlp_bits[static_cast<std::size_t>(t) * kIntermediate + row]) -
                        reference;
                    squared += error * error;
                    norm += reference * reference;
                    peak_reference = std::max(peak_reference, std::abs(reference));
                    peak_error     = std::max(peak_error, std::abs(error));
                }
            }
            const double relative = std::sqrt(squared / norm);
            const double peak     = peak_error / peak_reference;
            std::cout << label << " swiglu: rel " << relative << " peak " << peak << '\n';
            if (!(relative < kSwiGluRelative && peak < kSwiGluPeak)) {
                std::cerr << label << " swiglu: rel " << relative << " peak " << peak
                          << " exceed the oracle bounds\n";
                ++failures;
            }
        }

        // The down site against the uncorrected projection of the same product.
        std::map<std::pair<int, int>, std::vector<double>> products;
        std::vector<std::vector<double>> inputs(tokens);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const auto key = std::make_pair(t % kPatterns, routing.adapter(t));
            auto found     = products.find(key);
            if (found == products.end()) {
                found = products.emplace(key, column_of(mlp_bits, kIntermediate, t)).first;
            }
            inputs[t] = found->second;
        }
        failures += verify_delta(label + " down", mlp_down_, routing, rank, down.bits(tokens),
                                 y_corrected, inputs);
        return failures;
    }

    FractionalWeight query_w_, key_w_, value_w_, gate_w_, output_w_;
    FractionalWeight mlp_gate_w_, mlp_up_w_, mlp_down_w_;
    Site query_, key_, value_, gate_, output_, mlp_gate_, mlp_up_, mlp_down_;
    AttentionProjectionPayload attention_{};
    FeedForwardPayload feed_forward_{};
    std::map<std::tuple<std::string, int, int, int>, std::vector<std::uint16_t>> invariant_;
    std::vector<std::int32_t> swiglu_rows_;
    std::vector<std::vector<std::array<double, 2>>> swiglu_base_;
};

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    Fixture fixture;
    int failures = 0;
    // Decode widths, DFlash-2 verify tiles (K=7: eight columns per lane), every fused SwiGLU tile
    // band and a prefill chunk; ranks 16 and 8 over the same rank-16 bank.
    const std::array<std::tuple<std::int32_t, std::int32_t, int>, 12> calls{{
        {35, 1, 16},
        {1, 1, 16},
        {8, 1, 16},
        {16, 1, 16},
        {17, 1, 16},
        {64, 8, 16},
        {65, 1, 16},
        {129, 1, 16},
        {769, 1, 16},
        {2048, 1, 16},
        {35, 1, 8},
        {64, 8, 8},
    }};
    for (const auto& [tokens, span, rank] : calls) {
        const int call_failures = fixture.run(tokens, span, rank);
        std::cout << "T=" << tokens << " span=" << span << " rank=" << rank << ": "
                  << (call_failures == 0 ? "ok" : "FAIL") << '\n';
        failures += call_failures;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " muse_glimmer_1_5_30b LoRA leaves\n";
    return failures == 0 ? 0 : 1;
}
