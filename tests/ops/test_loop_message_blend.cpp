#include "ninfer/ops/loop_message_blend.h"
#include "ops/op_tester.h"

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
    const std::int32_t D  = c.D;
    const std::int32_t T  = c.T;
    const std::int32_t S  = c.S;
    const std::int32_t Sd = c.shared_dest ? 1 : S;
    const std::int32_t Sw = c.shared_norm ? 1 : S;
    const std::size_t row = static_cast<std::size_t>(D) * T;

    std::vector<float> dest(row * Sd);
    std::vector<float> message(row * S);
    fill_uniform(dest, c.seed, -1.7F, 1.7F);
    fill_uniform(message, c.seed + 1, -1.7F, 1.7F);
    // Non-uniform token scales exercise the per-token normalizations.
    for (std::size_t i = 0; i < dest.size(); ++i) dest[i] *= 0.25F + 0.5F * static_cast<float>((i / D) % 7);
    for (std::size_t i = 0; i < message.size(); ++i) message[i] *= 0.5F + 0.3F * static_cast<float>((i / D) % 5);
    std::vector<float> down(static_cast<std::size_t>(2) * D * kRank * S);
    std::vector<float> gain(static_cast<std::size_t>(D) * kRank * S);
    std::vector<float> forget(gain.size());
    std::vector<float> norm(static_cast<std::size_t>(D) * Sw);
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

    DeviceBuffer d_dest    = to_device_f32(dest);
    DeviceBuffer d_message = to_device_f32(message);
    DeviceBuffer d_down    = to_device_bf16(down);
    DeviceBuffer d_gain    = to_device_bf16(gain);
    DeviceBuffer d_forget  = to_device_bf16(forget);
    DeviceBuffer d_norm    = to_device_bf16(norm);
    GuardedDeviceBuffer d_out(row * S * 2);
    d_out.fill(0xff);

    Tensor t_dest(d_dest.p, DType::FP32, {D, T, Sd});
    Tensor t_message(d_message.p, DType::FP32, {D, T, S});
    Tensor t_down(d_down.p, DType::BF16, {2 * D, kRank, S});
    Tensor t_gain(d_gain.p, DType::BF16, {kRank, D, S});
    Tensor t_forget(d_forget.p, DType::BF16, {kRank, D, S});
    Tensor t_norm(d_norm.p, DType::BF16, {D, Sw});
    Tensor t_out(d_out.data(), DType::BF16, {D, T, S});
    const float eps = 1.0e-6F;
    ops::loop_message_blend(t_dest, t_message, t_down, t_gain, t_forget, t_norm, eps, eps, t_out,
                            nullptr);
    cuda_synchronize();
    const std::vector<double> result = from_device_bf16(d_out.data(), row * S);

    std::vector<double> got;
    std::vector<double> ref;
    std::vector<double> pair(static_cast<std::size_t>(2) * D);
    std::vector<double> h(kRank);
    std::vector<double> x(D);
    for (std::int32_t s = 0; s < S; ++s) {
        const float* ds = dest.data() + (c.shared_dest ? 0 : row * s);
        const float* ms = message.data() + row * s;
        const float* dn = down.data() + static_cast<std::size_t>(s) * 2 * D * kRank;
        const float* gs = gain.data() + static_cast<std::size_t>(s) * D * kRank;
        const float* fs = forget.data() + static_cast<std::size_t>(s) * D * kRank;
        const float* ws = norm.data() + (c.shared_norm ? 0 : static_cast<std::size_t>(D) * s);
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
                got.push_back(result[row * s + static_cast<std::size_t>(t) * D + d]);
            }
        }
    }
    int failures = verify_reduction(label, got, ref, blend_bf16_criterion());
    failures += d_out.verify_guards(label);
    return failures;
}

// Columns [offset, offset+width) of every stream of a host [D,T,streams] FP32 tensor.
std::vector<float> columns(const std::vector<float>& full, std::int32_t D, std::int32_t T,
                           std::int32_t streams, std::int32_t offset, std::int32_t width) {
    std::vector<float> sub(static_cast<std::size_t>(D) * width * streams);
    for (std::int32_t s = 0; s < streams; ++s) {
        const float* src = full.data() + (static_cast<std::size_t>(s) * T + offset) * D;
        std::copy(src, src + static_cast<std::size_t>(D) * width,
                  sub.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(s) * width * D));
    }
    return sub;
}

// A token's output bits do not depend on the call width (and so on the route) or on its column.
int run_call_invariance(std::int32_t D, std::int32_t S, bool shared_dest, bool shared_norm,
                        std::uint32_t seed) {
    const std::string label = "loop_message_blend invariance D=" + std::to_string(D) +
                              " S=" + std::to_string(S);
    constexpr std::int32_t T = 4700;
    const std::int32_t Sd = shared_dest ? 1 : S;
    const std::int32_t Sw = shared_norm ? 1 : S;
    std::vector<float> dest(static_cast<std::size_t>(D) * T * Sd);
    std::vector<float> message(static_cast<std::size_t>(D) * T * S);
    fill_uniform(dest, seed, -1.7F, 1.7F);
    fill_uniform(message, seed + 1, -1.7F, 1.7F);
    for (std::size_t i = 0; i < dest.size(); ++i) dest[i] *= 0.25F + 0.5F * static_cast<float>((i / D) % 7);
    for (std::size_t i = 0; i < message.size(); ++i) message[i] *= 0.5F + 0.3F * static_cast<float>((i / D) % 5);
    std::vector<float> down(static_cast<std::size_t>(2) * D * kRank * S);
    std::vector<float> gain(static_cast<std::size_t>(D) * kRank * S);
    std::vector<float> forget(gain.size());
    std::vector<float> norm(static_cast<std::size_t>(D) * Sw);
    const float down_a = std::sqrt(3.0F / (2.0F * static_cast<float>(D)));
    const float gate_a = std::sqrt(3.0F / static_cast<float>(kRank));
    fill_uniform(down, seed + 2, -down_a, down_a);
    fill_uniform(gain, seed + 3, -gate_a, gate_a);
    fill_uniform(forget, seed + 4, -gate_a, gate_a);
    fill_uniform(norm, seed + 5, 0.5F, 1.5F);
    DeviceBuffer d_down   = to_device_bf16(down);
    DeviceBuffer d_gain   = to_device_bf16(gain);
    DeviceBuffer d_forget = to_device_bf16(forget);
    DeviceBuffer d_norm   = to_device_bf16(norm);
    Tensor t_down(d_down.p, DType::BF16, {2 * D, kRank, S});
    Tensor t_gain(d_gain.p, DType::BF16, {kRank, D, S});
    Tensor t_forget(d_forget.p, DType::BF16, {kRank, D, S});
    Tensor t_norm(d_norm.p, DType::BF16, {D, Sw});

    // BF16 bits of columns [offset, offset+width) computed by one call of that width.
    const auto call = [&](std::int32_t offset, std::int32_t width) {
        DeviceBuffer d_dest    = to_device_f32(columns(dest, D, T, Sd, offset, width));
        DeviceBuffer d_message = to_device_f32(columns(message, D, T, S, offset, width));
        DeviceBuffer d_out(static_cast<std::size_t>(D) * width * S * 2);
        Tensor t_dest(d_dest.p, DType::FP32, {D, width, Sd});
        Tensor t_message(d_message.p, DType::FP32, {D, width, S});
        Tensor t_out(d_out.p, DType::BF16, {D, width, S});
        ops::loop_message_blend(t_dest, t_message, t_down, t_gain, t_forget, t_norm, 1.0e-6F,
                                1.0e-6F, t_out, nullptr);
        cuda_synchronize();
        return from_device<std::uint16_t>(d_out.p, static_cast<std::size_t>(D) * width * S);
    };
    const std::vector<std::uint16_t> full = call(0, T);
    int failures = 0;
    for (const std::int32_t width : {1, 2, 63, 64, 65, 513, 4096}) {
        for (const std::int32_t offset : {0, 5, 601}) {
            const std::vector<std::uint16_t> part = call(offset, width);
            for (std::int32_t s = 0; s < S && failures == 0; ++s) {
                for (std::size_t i = 0; i < static_cast<std::size_t>(D) * width; ++i) {
                    const std::uint16_t want =
                        full[(static_cast<std::size_t>(s) * T + offset) * D + i];
                    const std::uint16_t have = part[static_cast<std::size_t>(s) * width * D + i];
                    if (want != have) {
                        std::cerr << label << ": width " << width << " offset " << offset
                                  << " stream " << s << " element " << i << " bits " << have
                                  << " != full-call bits " << want << '\n';
                        ++failures;
                        break;
                    }
                }
            }
        }
    }
    if (failures == 0) {
        std::cout << "    " << label
                  << ": bit-identical across widths {1,2,63,64,65,513,4096} and offsets\n";
    }
    return failures;
}

int run_rejects() {
    DeviceBuffer buf(64 * 1024);
    Tensor f32(buf.p, DType::FP32, {2304, 1, 1});
    Tensor bad_down(buf.p, DType::BF16, {4608, 32, 1});
    Tensor gate(buf.p, DType::BF16, {64, 2304, 1});
    Tensor norm(buf.p, DType::BF16, {2304, 1});
    Tensor out(buf.p, DType::BF16, {2304, 1, 1});
    try {
        ops::loop_message_blend(f32, f32, bad_down, gate, gate, norm, 1e-6F, 1e-6F, out, nullptr);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "loop_message_blend: rank 32 down was accepted\n";
    return 1;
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
