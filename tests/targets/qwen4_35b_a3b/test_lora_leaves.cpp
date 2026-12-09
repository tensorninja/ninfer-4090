// The Qwen4-35B-A3B Variant's LoRA leaves at the real model shapes, on synthetic weights.
//
// Each leaf runs once uncorrected and once with a rank-16, two-adapter bank whose selectors mix
// -1, 0 and 1 per column. Sites added with lora_delta_add (query, gate, key, value, attention
// output, GDN qkv and z, GDN output) are checked against their oracle: the represented uncorrected
// output plus the FP64 B (A x). The GDN control sites (a, b) and the shared expert's sites are
// checked against the complete FP64 formula; the post-mixer fixture zeroes the routed experts so
// that formula is the shared expert alone. Columns whose selector is negative must reproduce the
// uncorrected leaf bit for bit, and every leaf's workspace high-water must fit its capacity query.

#include "core/arena.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using Variant    = ninfer::targets::qwen4_35b_a3b::detail::Variant;
using TextConfig = ninfer::targets::qwen4_35b_a3b::detail::TextConfig;

namespace {

constexpr std::int32_t kRank     = 16;
constexpr std::int32_t kAdapters = 2;
constexpr std::int32_t kHidden   = TextConfig::hidden;
// Distinct input columns; a call's column t uses pattern t % kPatterns and selector
// kSelectors[t % 7], so every (pattern, adapter) pair occurs.
constexpr std::int32_t kPatterns                  = 5;
constexpr std::array<std::int32_t, 7> kSelectors = {{-1, 0, 1, 0, -1, 1, 1}};
constexpr auto kPhase                            = ninfer::targets::qwen4::TextPhase::Prefill;

// lora_delta_add's criterion: a rank-16 contraction added to a represented BF16 output and stored
// as BF16 (tests/ops/test_lora_delta_add.cpp).
constexpr PointwiseCriterion kDeltaCriterion{/*absolute*/ 3.0e-5, /*relative*/ 6.0e-3};
// gdn_gating_proj's FP32 g/beta criterion with the correction (test_gdn_gating_proj_parent_lora).
constexpr ReductionCriterion kGatingCriterion{/*relative_l2=*/5.0e-6, /*gross_absolute=*/1.0e-6,
                                              /*gross_relative_to_max_reference=*/1.0e-5};
// sparse_moe's LoRA-form A16 criterion (tests/ops/test_sparse_moe.cpp).
constexpr ReductionCriterion kMoeCriterion{/*relative_l2*/ 1.2e-2, /*gross_absolute*/ 5.0e-3,
                                           /*gross_relative_to_max_reference*/ 0.0};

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

struct DeviceW8 {
    quantized_weight::PackedWeight packed;
    DeviceBuffer payload;
    Weight weight;

    DeviceW8(std::int32_t rows, std::int32_t columns, std::uint32_t seed, float scale)
        : packed(quantized_weight::pack_w8g32_row_split(
              uniform(static_cast<std::size_t>(rows) * columns, seed, scale), rows, columns)),
          payload(to_device(packed.payload)), weight(packed.device_weight(payload.p)) {}
};

Weight dense_bf16(void* data, std::int32_t rows, std::int32_t columns) {
    Weight result{};
    result.payload         = data;
    result.payload_bytes   = static_cast<std::uint64_t>(rows) * columns * 2;
    result.qtype           = QType::BF16_CTRL;
    result.qdata           = data;
    result.n               = rows;
    result.k               = columns;
    result.layout          = QuantLayout::Contiguous;
    result.ndim            = 2;
    result.shape[0]        = rows;
    result.shape[1]        = columns;
    result.padded_shape[0] = rows;
    result.padded_shape[1] = columns;
    return result;
}

// Zero-filled routed banks: every routed expert contributes an exact zero.
Weight zero_routed(DeviceBuffer& storage, QType qtype, std::int32_t rows, std::int32_t columns) {
    Weight result{};
    std::size_t code_bytes  = 0;
    std::size_t high_bytes  = 0;
    std::size_t scale_bytes = 0;
    if (qtype == QType::NL4B256_F16S) {
        code_bytes  = static_cast<std::size_t>(rows) * columns / 2;
        scale_bytes = static_cast<std::size_t>(rows) * (columns / 256) * 8;
        result.layout     = QuantLayout::SuperBlockK256;
        result.group      = 256;
        result.group_size = 256;
    } else {
        const std::size_t groups = static_cast<std::size_t>(rows) * columns / 64;
        code_bytes               = groups * 32;
        high_bytes               = groups * 8;
        scale_bytes              = groups * 2;
        result.layout            = QuantLayout::RowSplit;
        result.group             = 64;
        result.group_size        = 64;
    }
    storage = DeviceBuffer(code_bytes + high_bytes + scale_bytes);
    storage.fill(0);
    auto* base              = static_cast<std::uint8_t*>(storage.p);
    result.payload          = base;
    result.payload_bytes    = storage.bytes;
    result.high_plane_bytes = high_bytes;
    result.qtype            = qtype;
    result.qdata            = base;
    result.qhigh            = high_bytes == 0 ? nullptr : base + code_bytes;
    result.scales           = base + code_bytes + high_bytes;
    result.scale_dtype      = DType::FP16;
    result.n                = rows;
    result.k                = columns;
    result.ndim             = 2;
    result.shape[0]         = rows;
    result.shape[1]         = columns;
    result.padded_shape[0]  = rows;
    result.padded_shape[1]  = columns;
    return result;
}

// One banked site: a [adapter][rank][k], b [adapter][n][rank], BF16-represented.
struct Site {
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<float> a;
    std::vector<float> b;
    DeviceBuffer a_device;
    DeviceBuffer b_device;
    const Site* shared_a = nullptr;

    Site(std::int32_t rows, std::int32_t columns, std::uint32_t seed, float a_scale, float b_scale)
        : n(rows), k(columns),
          a(uniform(static_cast<std::size_t>(kAdapters) * kRank * columns, seed, a_scale)),
          b(uniform(static_cast<std::size_t>(kAdapters) * rows * kRank, seed + 1U, b_scale)),
          a_device(to_device(bf16_bits(a))), b_device(to_device(bf16_bits(b))) {}

    // Shares `other`'s A plane, as the query and gate sites do.
    Site(std::int32_t rows, const Site& other, std::uint32_t seed, float b_scale)
        : n(rows), k(other.k), a(other.a),
          b(uniform(static_cast<std::size_t>(kAdapters) * rows * kRank, seed, b_scale)),
          b_device(to_device(bf16_bits(b))), shared_a(&other) {}

    ops::LoraSite device() const {
        return {shared_a != nullptr ? shared_a->a_device.p : a_device.p,
                b_device.p,
                n,
                k,
                static_cast<std::size_t>(kRank) * k * 2,
                static_cast<std::size_t>(n) * kRank * 2};
    }

    std::vector<double> delta(int adapter, std::span<const double> input) const {
        std::array<double, kRank> shrink{};
        const float* plane = a.data() + static_cast<std::size_t>(adapter) * kRank * k;
        for (int r = 0; r < kRank; ++r) {
            for (std::int32_t c = 0; c < k; ++c) {
                shrink[r] += static_cast<double>(plane[static_cast<std::size_t>(r) * k + c]) *
                             input[c];
            }
        }
        std::vector<double> out(n);
        const float* rows = b.data() + static_cast<std::size_t>(adapter) * n * kRank;
        for (std::int32_t row = 0; row < n; ++row) {
            for (int r = 0; r < kRank; ++r) {
                out[row] += static_cast<double>(rows[static_cast<std::size_t>(row) * kRank + r]) *
                            shrink[r];
            }
        }
        return out;
    }
};

ops::LoraGroup group_of(std::initializer_list<const Site*> sites) {
    ops::LoraGroup group;
    group.rank          = kRank;
    group.stored_rank   = kRank;
    group.adapter_count = kAdapters;
    group.site_count    = static_cast<std::int32_t>(sites.size());
    int index           = 0;
    for (const Site* site : sites) { group.sites[index++] = site->device(); }
    return group;
}

std::int32_t selector(std::int32_t token) { return kSelectors[token % kSelectors.size()]; }

// Per-call inputs: x [rows,T] cycling kPatterns represented BF16 columns, and the selectors.
struct Call {
    std::int32_t tokens;
    std::vector<std::vector<float>> patterns;
    std::vector<std::uint16_t> x_bits;
    DeviceBuffer x_device;
    DeviceBuffer selectors;

    Call(std::int32_t rows, std::int32_t tokens_in, std::uint32_t seed, float scale)
        : tokens(tokens_in) {
        for (int p = 0; p < kPatterns; ++p) {
            patterns.push_back(uniform(rows, seed + static_cast<std::uint32_t>(p), scale));
        }
        std::vector<float> x(static_cast<std::size_t>(rows) * tokens);
        std::vector<std::int32_t> adapters(tokens);
        for (std::int32_t t = 0; t < tokens; ++t) {
            std::copy(patterns[t % kPatterns].begin(), patterns[t % kPatterns].end(),
                      x.begin() + static_cast<std::size_t>(t) * rows);
            adapters[t] = selector(t);
        }
        x_bits    = bf16_bits(x);
        x_device  = to_device(x_bits);
        selectors = to_device(adapters);
    }

    Tensor x(std::int32_t rows) const { return Tensor(x_device.p, DType::BF16, {rows, tokens}); }
    Tensor adapter_index() const { return Tensor(selectors.p, DType::I32, {tokens}); }
    std::vector<double> column(int pattern) const {
        return {patterns[pattern].begin(), patterns[pattern].end()};
    }
};

struct Output {
    std::int32_t rows;
    DeviceBuffer storage;
    Tensor tensor;
    Output(std::int32_t rows_in, std::int32_t tokens, DType dtype)
        : rows(rows_in), storage(static_cast<std::size_t>(rows_in) * tokens * dtype_size(dtype)),
          tensor(storage.p, dtype, {rows_in, tokens}) {
        storage.fill(0);
    }
    std::vector<std::uint16_t> bits(std::int32_t tokens) const {
        return from_device<std::uint16_t>(storage, static_cast<std::size_t>(rows) * tokens);
    }
    std::vector<float> fp32(std::int32_t tokens) const {
        return from_device<float>(storage, static_cast<std::size_t>(rows) * tokens);
    }
};

// Negative-selector columns of `corrected` against `base`, bit for bit.
template <class T>
int verify_unselected(const std::string& label, const std::vector<T>& corrected,
                      const std::vector<T>& base, std::int32_t rows, std::int32_t tokens) {
    std::vector<T> got;
    std::vector<T> expected;
    for (std::int32_t t = 0; t < tokens; ++t) {
        if (selector(t) >= 0) { continue; }
        const std::size_t begin = static_cast<std::size_t>(t) * rows;
        got.insert(got.end(), corrected.begin() + begin, corrected.begin() + begin + rows);
        expected.insert(expected.end(), base.begin() + begin, base.begin() + begin + rows);
    }
    return verify_exact((label + " unselected columns").c_str(), got, expected);
}

// A lora_delta_add site: the represented uncorrected output plus the FP64 correction.
int verify_delta_site(const std::string& label, const Site& site, const Call& call,
                      const Output& base, const Output& corrected) {
    const std::int32_t tokens = call.tokens;
    const std::vector<std::uint16_t> base_bits      = base.bits(tokens);
    const std::vector<std::uint16_t> corrected_bits = corrected.bits(tokens);
    std::map<std::pair<int, int>, std::vector<double>> deltas;
    std::vector<double> got(base_bits.size());
    std::vector<double> reference(base_bits.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        const int adapter = selector(t);
        const int pattern = t % kPatterns;
        const std::vector<double>* delta = nullptr;
        if (adapter >= 0) {
            auto key   = std::make_pair(pattern, adapter);
            auto found = deltas.find(key);
            if (found == deltas.end()) {
                const std::vector<double> input = call.column(pattern);
                found = deltas.emplace(key, site.delta(adapter, input)).first;
            }
            delta = &found->second;
        }
        for (std::int32_t row = 0; row < site.n; ++row) {
            const std::size_t i = static_cast<std::size_t>(t) * site.n + row;
            got[i]              = bf16_to_f32(corrected_bits[i]);
            reference[i] = bf16_to_f32(base_bits[i]) + (delta != nullptr ? (*delta)[row] : 0.0);
        }
    }
    int failures = verify_pointwise(label, got, reference, kDeltaCriterion);
    failures += verify_unselected(label, corrected_bits, base_bits, site.n, tokens);
    return failures;
}

int verify_workspace(const std::string& label, const WorkspaceArena& workspace,
                     std::size_t capacity) {
    std::cout << label << ": workspace peak " << workspace.peak_used() << " of capacity "
              << capacity << " bytes\n";
    if (workspace.used() != 0 || workspace.peak_used() > capacity) {
        std::cerr << label << ": workspace high-water exceeds its capacity query\n";
        return 1;
    }
    return 0;
}

class Fixture {
public:
    Fixture()
        : qkgv_(TextConfig::qkgv_rows, kHidden, 0x101U, 0.02f),
          index_(TextConfig::index_rows, kHidden, 0x102U, 0.02f),
          attention_output_(kHidden, TextConfig::query_size, 0x103U, 0.02f),
          qkvz_(TextConfig::qkvz_rows, kHidden, 0x104U, 0.02f),
          gdn_output_(kHidden, TextConfig::value_dim, 0x105U, 0.02f),
          shared_gate_up_(2 * TextConfig::expert_width, kHidden, 0x106U, 0.03f),
          shared_down_(kHidden, TextConfig::expert_width, 0x107U, 0.04f),
          query_(TextConfig::query_size, kHidden, 0x201U, 0.03f, 0.3f),
          gate_(TextConfig::query_size, query_, 0x203U, 0.3f),
          key_(TextConfig::kv_size, kHidden, 0x205U, 0.03f, 0.3f),
          value_(TextConfig::kv_size, kHidden, 0x207U, 0.03f, 0.3f),
          output_(kHidden, TextConfig::query_size, 0x209U, 0.03f, 0.3f),
          gdn_qkv_(TextConfig::conv_dim, kHidden, 0x20bU, 0.03f, 0.3f),
          gdn_z_(TextConfig::value_dim, kHidden, 0x20dU, 0.03f, 0.3f),
          gdn_a_(TextConfig::gdn_v_heads, kHidden, 0x20fU, 0.03f, 0.5f),
          gdn_b_(TextConfig::gdn_v_heads, kHidden, 0x211U, 0.03f, 0.5f),
          gdn_out_(kHidden, TextConfig::value_dim, 0x213U, 0.03f, 0.3f),
          moe_gate_(TextConfig::expert_width, kHidden, 0x215U, 0.03f, 1.25f),
          moe_up_(TextConfig::expert_width, kHidden, 0x217U, 0.03f, 1.25f),
          moe_down_(kHidden, TextConfig::expert_width, 0x219U, 0.08f, 0.05f) {
        ab_ = uniform(static_cast<std::size_t>(2 * TextConfig::gdn_v_heads) * kHidden, 0x301U,
                      0.05f);
        ab_device_ = to_device(bf16_bits(ab_));
        a_log_     = std::vector<float>(TextConfig::gdn_v_heads);
        dt_bias_   = std::vector<float>(TextConfig::gdn_v_heads);
        for (int h = 0; h < TextConfig::gdn_v_heads; ++h) {
            a_log_[h]   = -1.0f + 0.05f * static_cast<float>(h);
            dt_bias_[h] = 0.25f - 0.02f * static_cast<float>(h);
        }
        a_log_device_   = to_device(a_log_);
        dt_bias_device_ = to_device(dt_bias_);

        router_        = uniform(static_cast<std::size_t>(TextConfig::experts + 1) * kHidden,
                                 0x401U, 0.02f);
        router_device_ = to_device(bf16_bits(router_));
        moe_.op        = ops::SparseMoeWeights{
            dense_bf16(router_device_.p, TextConfig::experts + 1, kHidden),
            zero_routed(routed_gate_up_, QType::NL4B256_F16S,
                               TextConfig::experts * 2 * TextConfig::expert_width, kHidden),
            zero_routed(routed_down_, QType::Q5G64_F16S, TextConfig::experts * kHidden,
                               TextConfig::expert_width),
            shared_gate_up_.weight,
            shared_down_.weight,
        };
    }

    int run(std::int32_t tokens) {
        const std::string suffix = " T=" + std::to_string(tokens);
        int failures             = 0;
        failures += run_qsa(tokens, "qsa_projection_lora" + suffix);
        failures += run_attention_output(tokens, "attention_output_projection_lora" + suffix);
        failures += run_gdn_input(tokens, "gdn_input_projection_lora" + suffix);
        failures += run_gdn_output(tokens, "gdn_output_projection_lora" + suffix);
        failures += run_post_mixer(tokens, "post_mixer_lora" + suffix);
        return failures;
    }

private:
    int run_qsa(std::int32_t tokens, const std::string& label) {
        const Call call(kHidden, tokens, 0x501U, 0.5f);
        const ninfer::targets::qwen4_35b_a3b::detail::AttentionProjectionPayload weights{
            qkgv_.weight, index_.weight};
        Output q0(TextConfig::query_size, tokens, DType::BF16);
        Output g0(TextConfig::query_size, tokens, DType::BF16);
        Output k0(TextConfig::kv_size, tokens, DType::BF16);
        Output v0(TextConfig::kv_size, tokens, DType::BF16);
        Output i0(TextConfig::index_rows, tokens, DType::BF16);
        Output q1(TextConfig::query_size, tokens, DType::BF16);
        Output g1(TextConfig::query_size, tokens, DType::BF16);
        Output k1(TextConfig::kv_size, tokens, DType::BF16);
        Output v1(TextConfig::kv_size, tokens, DType::BF16);
        Output i1(TextConfig::index_rows, tokens, DType::BF16);
        const std::size_t capacity =
            Variant::qsa_projection_lora_workspace_capacity_bytes(kPhase, kRank, tokens, tokens);
        WorkspaceArena workspace(capacity);
        Variant::qsa_projection(call.x(kHidden), weights, q0.tensor, g0.tensor, k0.tensor,
                                v0.tensor, i0.tensor, kPhase, workspace, nullptr);
        Variant::qsa_projection_lora(call.x(kHidden), weights,
                                     group_of({&query_, &gate_, &key_, &value_}),
                                     call.adapter_index(), q1.tensor, g1.tensor, k1.tensor,
                                     v1.tensor, i1.tensor, kPhase, workspace, nullptr);
        cuda_synchronize();
        int failures = verify_delta_site(label + " query", query_, call, q0, q1);
        failures += verify_delta_site(label + " gate", gate_, call, g0, g1);
        failures += verify_delta_site(label + " key", key_, call, k0, k1);
        failures += verify_delta_site(label + " value", value_, call, v0, v1);
        failures += verify_exact((label + " index").c_str(), i1.bits(tokens), i0.bits(tokens));
        failures += verify_workspace(label, workspace, capacity);
        return failures;
    }

    int run_attention_output(std::int32_t tokens, const std::string& label) {
        const Call call(TextConfig::query_size, tokens, 0x601U, 0.5f);
        Output y0(kHidden, tokens, DType::BF16);
        Output y1(kHidden, tokens, DType::BF16);
        const std::size_t capacity = Variant::attention_output_projection_lora_workspace_capacity_bytes(
            kPhase, kRank, tokens, tokens);
        WorkspaceArena workspace(capacity);
        Variant::attention_output_projection(call.x(TextConfig::query_size),
                                             attention_output_.weight, y0.tensor, kPhase,
                                             workspace, nullptr);
        Variant::attention_output_projection_lora(call.x(TextConfig::query_size),
                                                  attention_output_.weight, group_of({&output_}),
                                                  call.adapter_index(), y1.tensor, kPhase,
                                                  workspace, nullptr);
        cuda_synchronize();
        return verify_delta_site(label, output_, call, y0, y1) +
               verify_workspace(label, workspace, capacity);
    }

    int run_gdn_output(std::int32_t tokens, const std::string& label) {
        const Call call(TextConfig::value_dim, tokens, 0x701U, 0.5f);
        Output y0(kHidden, tokens, DType::BF16);
        Output y1(kHidden, tokens, DType::BF16);
        const std::size_t capacity =
            Variant::gdn_output_projection_lora_workspace_capacity_bytes(kPhase, kRank, tokens,
                                                                        tokens);
        WorkspaceArena workspace(capacity);
        Variant::gdn_output_projection(call.x(TextConfig::value_dim), gdn_output_.weight,
                                       y0.tensor, kPhase, workspace, nullptr);
        Variant::gdn_output_projection_lora(call.x(TextConfig::value_dim), gdn_output_.weight,
                                            group_of({&gdn_out_}), call.adapter_index(), y1.tensor,
                                            kPhase, workspace, nullptr);
        cuda_synchronize();
        return verify_delta_site(label, gdn_out_, call, y0, y1) +
               verify_workspace(label, workspace, capacity);
    }

    int run_gdn_input(std::int32_t tokens, const std::string& label) {
        const Call call(kHidden, tokens, 0x801U, 0.5f);
        const ninfer::targets::qwen4_35b_a3b::detail::GdnProjectionPayload weights{
            Tensor(a_log_device_.p, DType::FP32, {TextConfig::gdn_v_heads}),
            Tensor(dt_bias_device_.p, DType::FP32, {TextConfig::gdn_v_heads}),
            dense_bf16(ab_device_.p, 2 * TextConfig::gdn_v_heads, kHidden), qkvz_.weight};
        Output qkv0(TextConfig::conv_dim, tokens, DType::BF16);
        Output z0(TextConfig::value_dim, tokens, DType::BF16);
        Output g0(TextConfig::gdn_v_heads, tokens, DType::FP32);
        Output beta0(TextConfig::gdn_v_heads, tokens, DType::FP32);
        Output qkv1(TextConfig::conv_dim, tokens, DType::BF16);
        Output z1(TextConfig::value_dim, tokens, DType::BF16);
        Output g1(TextConfig::gdn_v_heads, tokens, DType::FP32);
        Output beta1(TextConfig::gdn_v_heads, tokens, DType::FP32);
        const std::size_t capacity =
            Variant::gdn_input_projection_lora_workspace_capacity_bytes(kPhase, kRank, tokens,
                                                                       tokens);
        WorkspaceArena workspace(capacity);
        Variant::gdn_input_projection(call.x(kHidden), weights, qkv0.tensor, z0.tensor, g0.tensor,
                                      beta0.tensor, kPhase, workspace, nullptr);
        Variant::gdn_input_projection_lora(call.x(kHidden), weights, group_of({&gdn_qkv_, &gdn_z_}),
                                           group_of({&gdn_a_, &gdn_b_}), call.adapter_index(),
                                           qkv1.tensor, z1.tensor, g1.tensor, beta1.tensor,
                                           kPhase, workspace, nullptr);
        cuda_synchronize();
        int failures = verify_delta_site(label + " qkv", gdn_qkv_, call, qkv0, qkv1);
        failures += verify_delta_site(label + " z", gdn_z_, call, z0, z1);

        // g and beta against the complete formula.
        const std::int32_t heads = TextConfig::gdn_v_heads;
        std::vector<double> g_ref(static_cast<std::size_t>(heads) * tokens);
        std::vector<double> beta_ref(g_ref.size());
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::vector<double> x = call.column(t % kPatterns);
            const int adapter           = selector(t);
            const std::vector<double> da =
                adapter >= 0 ? gdn_a_.delta(adapter, x) : std::vector<double>(heads, 0.0);
            const std::vector<double> db =
                adapter >= 0 ? gdn_b_.delta(adapter, x) : std::vector<double>(heads, 0.0);
            for (std::int32_t h = 0; h < heads; ++h) {
                double a = da[h];
                double b = db[h];
                for (std::int32_t c = 0; c < kHidden; ++c) {
                    a += static_cast<double>(ab_[static_cast<std::size_t>(h) * kHidden + c]) * x[c];
                    b += static_cast<double>(
                             ab_[static_cast<std::size_t>(heads + h) * kHidden + c]) *
                         x[c];
                }
                const double z        = a + dt_bias_[h];
                const double softplus = z > 20.0 ? z : std::log1p(std::exp(z));
                const std::size_t i   = static_cast<std::size_t>(t) * heads + h;
                g_ref[i]              = -std::exp(static_cast<double>(a_log_[h])) * softplus;
                beta_ref[i]           = 1.0 / (1.0 + std::exp(-b));
            }
        }
        const std::vector<float> g_got    = g1.fp32(tokens);
        const std::vector<float> beta_got = beta1.fp32(tokens);
        failures += verify_reduction(label + " g", std::vector<double>(g_got.begin(), g_got.end()),
                                     g_ref, kGatingCriterion);
        failures += verify_reduction(label + " beta",
                                     std::vector<double>(beta_got.begin(), beta_got.end()),
                                     beta_ref, kGatingCriterion);
        failures += verify_unselected(label + " g", g_got, g0.fp32(tokens), heads, tokens);
        failures += verify_unselected(label + " beta", beta_got, beta0.fp32(tokens), heads, tokens);
        failures += verify_workspace(label, workspace, capacity);
        return failures;
    }

    // The shared expert alone (routed experts are zero): BF16(sigmoid(s) * (W_down h + delta)).
    std::vector<double> post_mixer_oracle(const std::vector<double>& x, int adapter) const {
        const std::int32_t width = TextConfig::expert_width;
        double score             = 0.0;
        for (std::int32_t c = 0; c < kHidden; ++c) {
            score += static_cast<double>(
                         router_[static_cast<std::size_t>(TextConfig::experts) * kHidden + c]) *
                     x[c];
        }
        const double shared_scale = 1.0 / (1.0 + std::exp(-score));
        const std::vector<double> dg =
            adapter >= 0 ? moe_gate_.delta(adapter, x) : std::vector<double>(width, 0.0);
        const std::vector<double> du =
            adapter >= 0 ? moe_up_.delta(adapter, x) : std::vector<double>(width, 0.0);
        std::vector<double> h(width);
        const std::vector<float>& gu = shared_gate_up_.packed.dequant;
        for (std::int32_t j = 0; j < width; ++j) {
            double gate = dg[j];
            double up   = du[j];
            for (std::int32_t c = 0; c < kHidden; ++c) {
                gate += static_cast<double>(gu[static_cast<std::size_t>(j) * kHidden + c]) * x[c];
                up += static_cast<double>(gu[static_cast<std::size_t>(width + j) * kHidden + c]) *
                      x[c];
            }
            h[j] = gate / (1.0 + std::exp(-gate)) * up;
        }
        const std::vector<double> dd =
            adapter >= 0 ? moe_down_.delta(adapter, h) : std::vector<double>(kHidden, 0.0);
        const std::vector<float>& down = shared_down_.packed.dequant;
        std::vector<double> y(kHidden);
        for (std::int32_t row = 0; row < kHidden; ++row) {
            double value = dd[row];
            for (std::int32_t j = 0; j < width; ++j) {
                value += static_cast<double>(down[static_cast<std::size_t>(row) * width + j]) * h[j];
            }
            y[row] = shared_scale * value;
        }
        return y;
    }

    int run_post_mixer(std::int32_t tokens, const std::string& label) {
        const Call call(kHidden, tokens, 0x901U, 0.5f);
        Output y0(kHidden, tokens, DType::BF16);
        Output y1(kHidden, tokens, DType::BF16);
        const std::size_t capacity =
            Variant::post_mixer_lora_workspace_capacity_bytes(kPhase, kRank, tokens, tokens);
        WorkspaceArena workspace(capacity);
        Variant::post_mixer(call.x(kHidden), moe_, y0.tensor, kPhase, workspace, nullptr, nullptr);
        Variant::post_mixer_lora(call.x(kHidden), moe_, group_of({&moe_gate_, &moe_up_, &moe_down_}),
                                 call.adapter_index(), y1.tensor, kPhase, workspace, nullptr,
                                 nullptr);
        cuda_synchronize();

        std::map<std::pair<int, int>, std::vector<double>> cache;
        std::vector<double> reference(static_cast<std::size_t>(kHidden) * tokens);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const auto key = std::make_pair(t % kPatterns, selector(t));
            auto found     = cache.find(key);
            if (found == cache.end()) {
                found = cache.emplace(key, post_mixer_oracle(call.column(key.first), key.second))
                            .first;
            }
            std::copy(found->second.begin(), found->second.end(),
                      reference.begin() + static_cast<std::size_t>(t) * kHidden);
        }
        const std::vector<std::uint16_t> bits = y1.bits(tokens);
        std::vector<double> got(bits.size());
        for (std::size_t i = 0; i < bits.size(); ++i) { got[i] = bf16_to_f32(bits[i]); }
        int failures = verify_reduction(label, got, reference, kMoeCriterion);
        failures += verify_unselected(label, bits, y0.bits(tokens), kHidden, tokens);
        failures += verify_workspace(label, workspace, capacity);
        return failures;
    }

    DeviceW8 qkgv_;
    DeviceW8 index_;
    DeviceW8 attention_output_;
    DeviceW8 qkvz_;
    DeviceW8 gdn_output_;
    DeviceW8 shared_gate_up_;
    DeviceW8 shared_down_;
    Site query_;
    Site gate_;
    Site key_;
    Site value_;
    Site output_;
    Site gdn_qkv_;
    Site gdn_z_;
    Site gdn_a_;
    Site gdn_b_;
    Site gdn_out_;
    Site moe_gate_;
    Site moe_up_;
    Site moe_down_;
    std::vector<float> ab_;
    DeviceBuffer ab_device_;
    std::vector<float> a_log_;
    std::vector<float> dt_bias_;
    DeviceBuffer a_log_device_;
    DeviceBuffer dt_bias_device_;
    std::vector<float> router_;
    DeviceBuffer router_device_;
    DeviceBuffer routed_gate_up_;
    DeviceBuffer routed_down_;
    ninfer::targets::qwen4_35b_a3b::detail::SparseMoePayload moe_;
};

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    Fixture fixture;
    int failures = 0;
    // Decode and MTP-verify widths, the small-T and adaptive bands, and a prefill chunk.
    for (const std::int32_t tokens : {1, 3, 8, 47, 300, 4096}) { failures += fixture.run(tokens); }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " qwen4_35b_a3b LoRA leaves\n";
    return failures == 0 ? 0 : 1;
}
