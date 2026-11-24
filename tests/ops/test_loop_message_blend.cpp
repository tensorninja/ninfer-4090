#include "ninfer/ops/loop_message_blend.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kRank = 64;

// BF16 output of an FP32 RMSNorm; the BF16 pair and h boundaries may round a few elements to
// the neighbouring BF16 value relative to the FP64 oracle, which perturbs the gains slightly.
constexpr ReductionCriterion blend_bf16_criterion() {
    return {/*relative_l2*/ 2.5e-3, /*gross_absolute*/ 1.0e-4,
            /*gross_relative_to_max_reference*/ 5.0e-3};
}

double bf16_round(double v) { return bf16_to_f32(f32_to_bf16(static_cast<float>(v))); }

struct Case {
    std::int32_t D;
    std::int32_t T;
    std::int32_t S;
    bool shared_dest;
    bool shared_norm;
    std::uint32_t seed;
};

// Host values stacked over streams ([D,T,Sd] dest, [D,T,S] message, stream-major weights) and
// one separate device tensor per stream for every weight, as the artifact stores them.
struct Fixture {
    Case c;
    std::int32_t Sd = 0;
    std::int32_t Sw = 0;
    std::vector<float> dest, message, down, gain, forget, norm;
    std::vector<DeviceBuffer> d_down, d_gain, d_forget, d_norm;
    // Zeroed once; every call must leave it zero for the next.
    DeviceBuffer d_sync = to_device_i32(std::vector<int>(ops::kLoopMessageBlendSyncInts, 0));

    explicit Fixture(const Case& cs) : c(cs) {
        const std::int32_t D  = c.D;
        Sd                    = c.shared_dest ? 1 : c.S;
        Sw                    = c.shared_norm ? 1 : c.S;
        const std::size_t row = static_cast<std::size_t>(D) * c.T;
        dest.resize(row * Sd);
        message.resize(row * c.S);
        fill_uniform(dest, c.seed, -1.7F, 1.7F);
        fill_uniform(message, c.seed + 1, -1.7F, 1.7F);
        // Non-uniform token scales exercise the per-token normalizations.
        for (std::size_t i = 0; i < dest.size(); ++i)
            dest[i] *= 0.25F + 0.5F * static_cast<float>((i / D) % 7);
        for (std::size_t i = 0; i < message.size(); ++i)
            message[i] *= 0.5F + 0.3F * static_cast<float>((i / D) % 5);
        down.resize(static_cast<std::size_t>(2) * D * kRank * c.S);
        gain.resize(static_cast<std::size_t>(D) * kRank * c.S);
        forget.resize(gain.size());
        norm.resize(static_cast<std::size_t>(D) * Sw);
        const float down_a = std::sqrt(3.0F / (2.0F * static_cast<float>(D)));
        const float gate_a = std::sqrt(3.0F / static_cast<float>(kRank)); // gate logits ~ N(0,1)
        fill_uniform(down, c.seed + 2, -down_a, down_a);
        fill_uniform(gain, c.seed + 3, -gate_a, gate_a);
        fill_uniform(forget, c.seed + 4, -gate_a, gate_a);
        fill_uniform(norm, c.seed + 5, 0.5F, 1.5F);
        round_to_bf16(down);
        round_to_bf16(gain);
        round_to_bf16(forget);
        round_to_bf16(norm);
        const auto slab = [](const std::vector<float>& v, std::size_t n, std::int32_t i) {
            return to_device_bf16(
                std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(n * i),
                                   v.begin() + static_cast<std::ptrdiff_t>(n * (i + 1))));
        };
        for (std::int32_t s = 0; s < c.S; ++s) {
            d_down.push_back(slab(down, static_cast<std::size_t>(2) * D * kRank, s));
            d_gain.push_back(slab(gain, static_cast<std::size_t>(D) * kRank, s));
            d_forget.push_back(slab(forget, static_cast<std::size_t>(D) * kRank, s));
        }
        for (std::int32_t s = 0; s < Sw; ++s) d_norm.push_back(slab(norm, D, s));
    }

    // Columns [offset, offset+width) of host stream `s` of a stacked [D,T,.] tensor.
    std::vector<float> columns(const std::vector<float>& v, std::int32_t s, std::int32_t offset,
                               std::int32_t width) const {
        const float* src = v.data() + (static_cast<std::size_t>(s) * c.T + offset) * c.D;
        return {src, src + static_cast<std::size_t>(c.D) * width};
    }

    // One call over columns [offset, offset+width) of the streams `order` (in that order);
    // returns the BF16 output bits per entry of `order`.
    std::vector<std::vector<std::uint16_t>> run(std::int32_t offset, std::int32_t width,
                                                const std::vector<std::int32_t>& order) const {
        const std::int32_t D = c.D;
        const std::size_t n  = static_cast<std::size_t>(D) * width;
        std::vector<DeviceBuffer> d_dest, d_message;
        std::vector<GuardedDeviceBuffer> d_out;
        d_out.reserve(order.size());
        for (std::int32_t s = 0; s < Sd; ++s)
            d_dest.push_back(to_device_f32(columns(dest, s, offset, width)));
        std::vector<ops::LoopMessageBlendStream> streams;
        for (const std::int32_t s : order) {
            d_message.push_back(to_device_f32(columns(message, s, offset, width)));
            d_out.emplace_back(n * 2);
            d_out.back().fill(0xff);
            ops::LoopMessageBlendStream st;
            st.dest        = Tensor(d_dest[c.shared_dest ? 0 : s].p, DType::FP32, {D, width});
            st.message     = Tensor(d_message.back().p, DType::FP32, {D, width});
            st.down        = Tensor(d_down[s].p, DType::BF16, {2 * D, kRank});
            st.gain        = Tensor(d_gain[s].p, DType::BF16, {kRank, D});
            st.forget      = Tensor(d_forget[s].p, DType::BF16, {kRank, D});
            st.norm_weight = Tensor(d_norm[c.shared_norm ? 0 : s].p, DType::BF16, {D});
            st.out         = Tensor(d_out.back().data(), DType::BF16, {D, width});
            streams.push_back(st);
        }
        Tensor sync(d_sync.p, DType::I32, {ops::kLoopMessageBlendSyncInts});
        ops::loop_message_blend(streams, 1.0e-6F, 1.0e-6F, sync, nullptr);
        cuda_synchronize();
        for (const int v : from_device<int>(d_sync, ops::kLoopMessageBlendSyncInts)) {
            if (v != 0) { throw std::runtime_error("loop_message_blend left sync nonzero"); }
        }
        std::vector<std::vector<std::uint16_t>> bits;
        for (auto& out : d_out) {
            if (out.verify_guards("loop_message_blend out") != 0) {
                throw std::runtime_error("loop_message_blend wrote outside out");
            }
            bits.push_back(from_device<std::uint16_t>(out.data(), n));
        }
        return bits;
    }

    std::vector<std::int32_t> all_streams() const {
        std::vector<std::int32_t> order(c.S);
        for (std::int32_t s = 0; s < c.S; ++s) order[s] = s;
        return order;
    }
};

std::vector<std::int32_t> checked_tokens(std::int32_t T) {
    std::vector<std::int32_t> tokens;
    if (T <= 64) {
        for (std::int32_t t = 0; t < T; ++t) tokens.push_back(t);
        return tokens;
    }
    for (std::int32_t t = 0; t < 9; ++t) tokens.push_back(t);
    for (std::int32_t t = 9; t < T - 9; t += 97) tokens.push_back(t);
    for (std::int32_t t = T - 9; t < T; ++t) tokens.push_back(t);
    return tokens;
}

int run_case(const Case& c) {
    const std::string label = "loop_message_blend D=" + std::to_string(c.D) +
                              " T=" + std::to_string(c.T) + " S=" + std::to_string(c.S) +
                              (c.shared_dest ? " shared-dest" : "") +
                              (c.shared_norm ? " shared-norm" : "");
    const Fixture fx(c);
    const std::int32_t D  = c.D;
    const std::int32_t T  = c.T;
    const std::size_t row = static_cast<std::size_t>(D) * T;
    const auto result     = fx.run(0, T, fx.all_streams());
    const float eps       = 1.0e-6F;

    std::vector<double> got;
    std::vector<double> ref;
    std::vector<double> pair(static_cast<std::size_t>(2) * D);
    std::vector<double> h(kRank);
    std::vector<double> x(D);
    for (std::int32_t s = 0; s < c.S; ++s) {
        const float* ds = fx.dest.data() + (c.shared_dest ? 0 : row * s);
        const float* ms = fx.message.data() + row * s;
        const float* dn = fx.down.data() + static_cast<std::size_t>(s) * 2 * D * kRank;
        const float* gs = fx.gain.data() + static_cast<std::size_t>(s) * D * kRank;
        const float* fs = fx.forget.data() + static_cast<std::size_t>(s) * D * kRank;
        const float* ws = fx.norm.data() + (c.shared_norm ? 0 : static_cast<std::size_t>(D) * s);
        for (const std::int32_t t : checked_tokens(T)) {
            const float* dt = ds + static_cast<std::size_t>(t) * D;
            const float* mt = ms + static_cast<std::size_t>(t) * D;
            double dd = 0.0;
            double mm = 0.0;
            for (std::int32_t d = 0; d < D; ++d) {
                dd += static_cast<double>(dt[d]) * dt[d];
                mm += static_cast<double>(mt[d]) * mt[d];
            }
            const double dr = 1.0 / std::sqrt(dd / D + eps);
            const double mr = 1.0 / std::sqrt(mm / D + eps);
            for (std::int32_t d = 0; d < D; ++d) {
                pair[d]     = bf16_round(dt[d] * dr);
                pair[D + d] = bf16_round(mt[d] * mr);
            }
            for (std::int32_t r = 0; r < kRank; ++r) {
                double acc = 0.0;
                for (std::int32_t k = 0; k < 2 * D; ++k) {
                    acc += static_cast<double>(dn[static_cast<std::size_t>(r) * 2 * D + k]) * pair[k];
                }
                h[r] = bf16_round(acc);
            }
            double xx = 0.0;
            for (std::int32_t d = 0; d < D; ++d) {
                double g = 0.0;
                double f = 0.0;
                for (std::int32_t r = 0; r < kRank; ++r) {
                    g += static_cast<double>(gs[static_cast<std::size_t>(d) * kRank + r]) * h[r];
                    f += static_cast<double>(fs[static_cast<std::size_t>(d) * kRank + r]) * h[r];
                }
                x[d] = (1.0 - std::tanh(f)) * dt[d] + std::tanh(g) * mt[d];
                xx += x[d] * x[d];
            }
            const double xr = 1.0 / std::sqrt(xx / D + eps);
            for (std::int32_t d = 0; d < D; ++d) {
                ref.push_back(static_cast<double>(ws[d]) * x[d] * xr);
                got.push_back(bf16_to_f32(result[s][static_cast<std::size_t>(t) * D + d]));
            }
        }
    }
    return verify_reduction(label, got, ref, blend_bf16_criterion());
}

// A token's output bits do not depend on the call width (and so on the route), on its column,
// on the stream count or on its stream's position in the call.
int run_call_invariance(std::int32_t D, std::int32_t S, bool shared_dest, bool shared_norm,
                        std::uint32_t seed) {
    const std::string label = "loop_message_blend invariance D=" + std::to_string(D) +
                              " S=" + std::to_string(S);
    constexpr std::int32_t T = 4700;
    const Fixture fx({D, T, S, shared_dest, shared_norm, seed});
    const auto full                    = fx.run(0, T, fx.all_streams());
    std::vector<std::int32_t> reversed = fx.all_streams();
    std::reverse(reversed.begin(), reversed.end());
    const auto compare = [&](const std::vector<std::vector<std::uint16_t>>& part,
                             const std::vector<std::int32_t>& order, std::int32_t offset,
                             std::int32_t width, const char* what) {
        for (std::size_t i = 0; i < order.size(); ++i) {
            const std::uint16_t* want =
                full[order[i]].data() + static_cast<std::size_t>(offset) * D;
            for (std::size_t e = 0; e < part[i].size(); ++e) {
                if (part[i][e] != want[e]) {
                    std::cerr << label << ": " << what << " width " << width << " offset " << offset
                              << " stream " << order[i] << " element " << e << " bits "
                              << part[i][e] << " != full-call bits " << want[e] << '\n';
                    return 1;
                }
            }
        }
        return 0;
    };
    int failures = 0;
    for (const std::int32_t width : {1, 2, 63, 64, 65, 513, 4096}) {
        for (const std::int32_t offset : {0, 5, 601}) {
            failures += compare(fx.run(offset, width, fx.all_streams()), fx.all_streams(), offset,
                                width, "window");
        }
        failures += compare(fx.run(5, width, reversed), reversed, 5, width, "reversed streams");
        failures += compare(fx.run(5, width, {S - 1}), {S - 1}, 5, width, "single stream");
        if (failures != 0) break;
    }
    if (failures == 0) {
        std::cout << "    " << label
                  << ": bit-identical across widths {1,2,63,64,65,513,4096}, offsets, stream "
                     "order and stream count\n";
    }
    return failures;
}

int run_rejects() {
    DeviceBuffer buf(1 << 20);
    auto* base = static_cast<unsigned char*>(buf.p);
    ops::LoopMessageBlendStream st;
    st.dest                  = Tensor(base, DType::FP32, {2304, 1});
    st.message               = Tensor(base + 16384, DType::FP32, {2304, 1});
    st.down                  = Tensor(base + 32768, DType::BF16, {4608, 32}); // rank 32
    st.gain                  = Tensor(base + 655360, DType::BF16, {64, 2304});
    st.forget                = st.gain;
    st.norm_weight           = Tensor(base + 950272, DType::BF16, {2304});
    st.out                   = Tensor(base + 1000000, DType::BF16, {2304, 1});
    int failures             = 0;
    const auto expect_reject = [&](const std::vector<ops::LoopMessageBlendStream>& streams,
                                   const char* what) {
        try {
            Tensor sync(base + 1048576 - 1024, DType::I32, {ops::kLoopMessageBlendSyncInts});
            ops::loop_message_blend(streams, 1e-6F, 1e-6F, sync, nullptr);
        } catch (const std::invalid_argument&) { return; }
        std::cerr << "loop_message_blend: " << what << " was accepted\n";
        ++failures;
    };
    expect_reject({st}, "rank 32 down");
    st.down                          = Tensor(base + 32768, DType::BF16, {4608, 64});
    ops::LoopMessageBlendStream twin = st;
    expect_reject({st, twin}, "two streams writing one message");
    expect_reject({st, st, st, st, st}, "five streams");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    std::uint32_t seed = 100;
    // Attention streams of a local layer (one dest and one norm for q,k,v), of a global layer
    // (separate q/k/v inputs and norms), and the MLP stream.
    for (const std::int32_t T : {1, 2, 3, 8, 64, 513}) {
        failures += run_case({2304, T, 3, true, true, seed++});
        failures += run_case({2304, T, 3, false, false, seed++});
        failures += run_case({2304, T, 1, false, false, seed++});
    }
    // T*S <= 512 takes the weight-parallel route, T*S > 512 the fused one.
    failures += run_case({2304, 65, 3, true, true, seed++});
    failures += run_case({2304, 170, 3, false, false, seed++});
    failures += run_case({2304, 171, 3, false, false, seed++});
    failures += run_case({2304, 512, 1, false, false, seed++});
    failures += run_case({2304, 4096, 1, false, false, seed++});
    failures += run_case({2304, 61, 4, false, false, seed++});
    failures += run_case({768, 5, 2, false, true, seed++});
    failures += run_case({384, 100, 2, true, false, seed++});
    failures += run_call_invariance(2304, 3, true, true, seed++);
    failures += run_call_invariance(2304, 3, false, false, seed++);
    failures += run_call_invariance(768, 2, false, true, seed++);
    failures += run_rejects();
    std::cout << (failures ? "FAIL" : "OK") << " loop_message_blend\n";
    return failures ? 1 : 0;
}
