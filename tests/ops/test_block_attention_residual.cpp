#include "ninfer/ops/block_attention_residual.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kEps     = 1.0e-6F;
constexpr float kNormEps = 1.0e-6F;

// BF16 output of an FP32 mix followed by an RMSNorm: one BF16 rounding of a normalized value.
constexpr ReductionCriterion normed_bf16_criterion() {
    return {/*relative_l2*/ 3.0e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 6.0e-3};
}

// FP32 output: FP32 reductions over D and a softmax over at most eight sources.
constexpr ReductionCriterion mix_fp32_criterion() {
    return {/*relative_l2*/ 2.0e-6, /*gross_absolute*/ 1.0e-6,
            /*gross_relative_to_max_reference*/ 1.0e-5};
}

struct Case {
    std::int32_t D;
    std::int32_t T;
    std::int32_t N;
    std::int32_t Q;
    bool addend;
    bool normed;
    std::int32_t capacity; // token capacity of the block stack (>= T)
};

// Sources with distinct scales and a shared component, so the softmax is neither uniform nor
// one-hot.
std::vector<float> make_sources(const Case& c, std::uint32_t seed) {
    const std::size_t plane = static_cast<std::size_t>(c.D) * c.T;
    const int planes        = c.N + 2; // blocks, last, addend
    std::vector<float> shared(plane), v(plane * planes);
    fill_uniform(shared, seed, -1.0F, 1.0F);
    for (int n = 0; n < planes; ++n) {
        std::vector<float> own(plane);
        fill_uniform(own, seed + 17U * (n + 1), -1.0F, 1.0F);
        const float scale = 0.05F + 3.0F * static_cast<float>((n * 7) % 5);
        const float mix   = 0.25F * static_cast<float>(n % 3);
        for (std::size_t i = 0; i < plane; ++i) {
            v[n * plane + i] = scale * (own[i] + mix * shared[i]);
        }
    }
    round_to_bf16(v);
    return v;
}

std::vector<double> oracle(const Case& c, const std::vector<float>& src,
                           const std::vector<float>& queries, const std::vector<float>& weight) {
    const std::size_t plane = static_cast<std::size_t>(c.D) * c.T;
    const int S             = c.N + 1;
    std::vector<double> out(plane * c.Q);
    std::vector<double> x(static_cast<std::size_t>(S) * c.D), r(S), logit(S);
    for (std::int32_t t = 0; t < c.T; ++t) {
        for (int n = 0; n < S; ++n) {
            double ss = 0.0;
            for (std::int32_t d = 0; d < c.D; ++d) {
                const std::size_t i = static_cast<std::size_t>(t) * c.D + d;
                double value        = src[n * plane + i];
                if (n == c.N && c.addend) { value += src[(c.N + 1) * plane + i]; }
                x[n * c.D + d] = value;
                ss += value * value;
            }
            r[n] = 1.0 / std::sqrt(ss / c.D + static_cast<double>(kEps));
        }
        for (std::int32_t q = 0; q < c.Q; ++q) {
            double m = -INFINITY;
            for (int n = 0; n < S; ++n) {
                double dot = 0.0;
                for (std::int32_t d = 0; d < c.D; ++d) {
                    dot += static_cast<double>(queries[q * c.D + d]) * x[n * c.D + d] * r[n];
                }
                logit[n] = dot / std::sqrt(static_cast<double>(c.D));
                m        = std::max(m, logit[n]);
            }
            double sum = 0.0;
            for (int n = 0; n < S; ++n) { sum += std::exp(logit[n] - m); }
            std::vector<double> mix(c.D, 0.0);
            double ss = 0.0;
            for (std::int32_t d = 0; d < c.D; ++d) {
                for (int n = 0; n < S; ++n) {
                    mix[d] += std::exp(logit[n] - m) / sum * x[n * c.D + d] * r[n];
                }
                ss += mix[d] * mix[d];
            }
            const double rn = 1.0 / std::sqrt(ss / c.D + static_cast<double>(kNormEps));
            for (std::int32_t d = 0; d < c.D; ++d) {
                const std::size_t o = (static_cast<std::size_t>(q) * c.T + t) * c.D + d;
                out[o]              = c.normed ? mix[d] * rn * weight[q * c.D + d] : mix[d];
            }
        }
    }
    return out;
}

struct Run {
    std::vector<double> got;
    std::vector<std::uint32_t> bits; // raw output storage bits (BF16 widened or FP32)
    int failures = 0;
};

Run run_device(const Case& c, const std::vector<float>& src, const std::vector<float>& queries,
               const std::vector<float>& weight, const std::string& label) {
    const std::size_t plane    = static_cast<std::size_t>(c.D) * c.T;
    const std::size_t cap_slab = static_cast<std::size_t>(c.D) * c.capacity;
    // Block stack of capacity `capacity` tokens per slab; slabs beyond T stay poisoned.
    std::vector<std::uint16_t> stack(cap_slab * std::max(c.N, 1), 0x7fc0U);
    for (int n = 0; n < c.N; ++n) {
        for (std::size_t i = 0; i < plane; ++i) { stack[n * cap_slab + i] = f32_to_bf16(src[n * plane + i]); }
    }
    std::vector<float> last(src.begin() + c.N * plane, src.begin() + (c.N + 1) * plane);
    std::vector<float> add(src.begin() + (c.N + 1) * plane, src.begin() + (c.N + 2) * plane);
    DeviceBuffer d_stack = to_device(stack);
    DeviceBuffer d_last  = to_device_bf16(last);
    DeviceBuffer d_add   = to_device_bf16(add);
    DeviceBuffer d_q     = to_device_f32(queries);
    // One separate norm-weight tensor per query, as the checkpoint stores them.
    std::vector<DeviceBuffer> d_w;
    std::vector<Tensor> t_w;
    if (c.normed) {
        for (std::int32_t q = 0; q < c.Q; ++q) {
            d_w.push_back(to_device_bf16(
                std::vector<float>(weight.begin() + q * c.D, weight.begin() + (q + 1) * c.D)));
            t_w.emplace_back(d_w.back().p, DType::BF16, std::initializer_list<std::int32_t>{c.D});
        }
    }
    // out slabs at the same token capacity as the block stack; the gaps must stay untouched.
    const std::size_t elt       = c.normed ? 2 : 4;
    const std::size_t out_bytes = cap_slab * c.Q * elt;
    GuardedDeviceBuffer d_out(out_bytes);
    d_out.fill(0xff);

    Tensor blocks;
    if (c.N > 0) {
        blocks       = Tensor(d_stack.p, DType::BF16, {c.D, c.capacity, c.N});
        blocks       = blocks.slice(1, 0, c.T);
    }
    Tensor t_last(d_last.p, DType::BF16, {c.D, c.T});
    Tensor t_add = c.addend ? Tensor(d_add.p, DType::BF16, {c.D, c.T}) : Tensor();
    Tensor t_q(d_q.p, DType::FP32, {c.D, c.Q});
    if (!c.addend) { t_add.data = nullptr; }
    Tensor t_out =
        Tensor(d_out.data(), c.normed ? DType::BF16 : DType::FP32, {c.D, c.capacity, c.Q})
            .slice(1, 0, c.T);
    ops::block_attention_residual(blocks, t_last, t_add, t_q, t_w, kEps, kNormEps, t_out, nullptr);
    cuda_synchronize();

    Run run;
    const std::vector<std::uint8_t> raw = from_device<std::uint8_t>(d_out.data(), out_bytes);
    for (std::int32_t q = 0; q < c.Q; ++q) {
        const std::uint8_t* slab = raw.data() + q * cap_slab * elt;
        for (std::size_t i = 0; i < plane; ++i) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, slab + i * elt, elt);
            run.bits.push_back(bits);
            if (c.normed) {
                run.got.push_back(bf16_to_f32(static_cast<std::uint16_t>(bits)));
            } else {
                float f = 0.0F;
                std::memcpy(&f, &bits, 4);
                run.got.push_back(f);
            }
        }
        for (std::size_t i = plane * elt; i < cap_slab * elt; ++i) {
            if (slab[i] != 0xff) {
                std::cerr << label << ": out slab " << q << " gap was written\n";
                ++run.failures;
                break;
            }
        }
    }
    run.failures += d_out.verify_guards(label + " out");
    return run;
}

int run_case(const Case& c, std::uint32_t seed) {
    const std::string label = "attn_res D=" + std::to_string(c.D) + " T=" + std::to_string(c.T) +
                              " N=" + std::to_string(c.N) + " Q=" + std::to_string(c.Q) +
                              (c.addend ? " addend" : "") + (c.normed ? " normed" : " fp32");
    const std::vector<float> src = make_sources(c, seed);
    std::vector<float> queries(static_cast<std::size_t>(c.D) * c.Q);
    std::vector<float> weight(static_cast<std::size_t>(c.D) * c.Q);
    fill_uniform(queries, seed + 101U, -2.0F, 2.0F);
    fill_uniform(weight, seed + 102U, 0.25F, 1.75F);
    round_to_bf16(weight);

    const std::vector<double> ref = oracle(c, src, queries, weight);
    Run run                       = run_device(c, src, queries, weight, label);
    run.failures += verify_reduction(label, run.got, ref,
                                     c.normed ? normed_bf16_criterion() : mix_fp32_criterion());

    return run.failures;
}

// A token's output bits do not depend on the call width or on the column it occupies.
int run_call_invariance(const Case& base, std::uint32_t seed) {
    const std::string label = "attn_res invariance N=" + std::to_string(base.N) +
                              " Q=" + std::to_string(base.Q) + (base.addend ? " addend" : "") +
                              (base.normed ? " normed" : " fp32");
    Case c                       = base;
    c.T                          = 4700;
    c.capacity                   = 4703;
    const std::vector<float> src = make_sources(c, seed);
    std::vector<float> queries(static_cast<std::size_t>(c.D) * c.Q);
    std::vector<float> weight(static_cast<std::size_t>(c.D) * c.Q);
    fill_uniform(queries, seed + 101U, -2.0F, 2.0F);
    fill_uniform(weight, seed + 102U, 0.25F, 1.75F);
    round_to_bf16(weight);
    const Run full          = run_device(c, src, queries, weight, label);
    int failures            = full.failures;
    const std::size_t plane = static_cast<std::size_t>(c.D) * c.T;
    for (const std::int32_t width : {1, 2, 63, 64, 65, 513, 4096}) {
        for (const std::int32_t offset : {0, 5, 601}) {
            Case part                = c;
            part.T                   = width;
            part.capacity            = width + 2;
            const std::size_t pplane = static_cast<std::size_t>(c.D) * width;
            std::vector<float> sub(pplane * (c.N + 2));
            for (int n = 0; n < c.N + 2; ++n) {
                const auto first = src.begin() + static_cast<std::ptrdiff_t>(
                                                     n * plane + static_cast<std::size_t>(offset) * c.D);
                std::copy(first, first + static_cast<std::ptrdiff_t>(pplane),
                          sub.begin() + static_cast<std::ptrdiff_t>(n * pplane));
            }
            const Run got = run_device(part, sub, queries, weight, label + " part");
            failures += got.failures;
            for (std::int32_t q = 0; q < c.Q; ++q) {
                for (std::size_t i = 0; i < pplane; ++i) {
                    const std::uint32_t want =
                        full.bits[(static_cast<std::size_t>(q) * c.T + offset) * c.D + i];
                    const std::uint32_t have = got.bits[q * pplane + i];
                    if (want != have) {
                        std::cerr << label << ": width " << width << " offset " << offset
                                  << " q " << q << " element " << i << " bits " << have
                                  << " != full-call bits " << want << '\n';
                        return failures + 1;
                    }
                }
            }
        }
    }
    std::cout << "    " << label
              << ": bit-identical across widths {1,2,63,64,65,513,4096} and offsets\n";
    return failures;
}

int run_rejects() {
    DeviceBuffer buf(1 << 20);
    auto* base = static_cast<unsigned char*>(buf.p);
    const Tensor last(base, DType::BF16, {2304, 1});
    const Tensor queries(base + 8192, DType::FP32, {2304, 3});
    const Tensor w(base + 65536, DType::BF16, {2304});
    Tensor out(base + 131072, DType::BF16, {2304, 1, 3});
    int failures             = 0;
    const auto expect_reject = [&](std::span<const Tensor> weights, float eps, const char* what) {
        try {
            ops::block_attention_residual(Tensor(), last, Tensor(), queries, weights, eps, 1e-6F,
                                          out, nullptr);
        } catch (const std::invalid_argument&) { return; }
        std::cerr << "block_attention_residual: " << what << " was accepted\n";
        ++failures;
    };
    const Tensor two[2]   = {w, w};
    const Tensor three[3] = {w, w, w};
    expect_reject(two, 1e-6F, "two norm weights for three queries");
    expect_reject(three, 0.0F, "eps = 0");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 7000U;
    // Real geometry: D=2304; local attention reads (Q=1), global q/k/v reads (Q=3), message reads
    // (Q=4, one block plus the partial), MLP reads with the attention output as addend.
    for (const std::int32_t T : {1, 2, 3, 8, 64, 513}) {
        failures += run_case({2304, T, 1, 1, false, true, T + 5}, seed++);
        failures += run_case({2304, T, 4, 1, true, true, T}, seed++);
        failures += run_case({2304, T, 2, 3, false, true, T + 1}, seed++);
        failures += run_case({2304, T, 1, 4, false, false, T}, seed++);
        failures += run_case({2304, T, 3, 1, true, false, T + 3}, seed++);
    }
    failures += run_case({2304, 4096, 4, 1, false, true, 4096}, seed++);
    failures += run_case({2304, 4096, 1, 4, false, false, 4096}, seed++);
    failures += run_case({2304, 7, 0, 1, true, true, 7}, seed++);
    failures += run_case({2304, 7, 7, 2, true, false, 9}, seed++);
    failures += run_case({256, 5, 5, 3, true, true, 5}, seed++);
    failures += run_call_invariance({2304, 0, 4, 1, true, true, 0}, seed++);
    failures += run_call_invariance({2304, 0, 2, 3, false, true, 0}, seed++);
    failures += run_call_invariance({2304, 0, 1, 4, false, false, 0}, seed++);
    failures += run_rejects();
    std::cout << (failures ? "FAIL" : "OK") << " block_attention_residual\n";
    return failures ? 1 : 0;
}
