#include "block_scaled_oracle.h"
#include "ninfer/ops/block_scaled_experts.h"
#include "core/device.h"
#include <fstream>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace ninfer;
using namespace block_oracle;

namespace {
constexpr int H = 2304, I = 1152, E = 128, R = 64;

// Each synthetic expert is dense and differs from its neighbors. Repeating output
// row motifs keep a full logical FP64 oracle feasible at the real model geometry.
struct Bank {
    bool nv;
    int k, pack, group;
    DeviceBuffer codes, scales, amax, denom;
    ops::ExpertBank view;
    std::vector<uint8_t> q, s;
    std::vector<float> outer;
    int motifs        = R;
    float denominator = 64;

    Bank(bool nv, int k)
        : nv(nv), k(k), pack(nv ? 2 : 1), group(nv ? 16 : 32), codes(size_t(E) * H * k / pack),
          scales(size_t(E) * H * k / group), amax(E * 4), denom(4), q(E * R * k / pack),
          s(E * R * k / group), outer(E) {
        std::mt19937 gen(k + pack);
        for (auto& c : q) {
            unsigned a = gen();
            c          = nv ? a : ((a & 128) | (40 + (a % 19)));
        }
        for (auto& c : s) c = nv ? 48 + (gen() % 13) : 121 + (gen() % 3);
        for (int e = 0; e < E; e++) outer[e] = 1.f + float(e % 13) / 16;
        amax.copy_from_host(outer.data(), 4 * E);
        denom.copy_from_host(&denominator, 4);
        auto upload = [&](DeviceBuffer& d, const std::vector<uint8_t>& src, int cols) {
            std::vector<uint8_t> rows(H * cols);
            for (int e = 0; e < E; e++) {
                for (int n = 0; n < H; n += R)
                    std::copy_n(src.data() + e * R * cols, R * cols, rows.data() + n * cols);
                d.copy_from_host(rows.data(), rows.size(), size_t(e) * rows.size());
            }
        };
        upload(codes, q, k / pack);
        upload(scales, s, k / group);
        view.codes  = Tensor(codes.p, nv ? DType::U8 : DType::FP8_E4M3FN, {k / pack, H, E});
        view.scales = Tensor(scales.p, nv ? DType::FP8_E4M3FN : DType::U8, {k / group, H, E});
        if (nv) {
            view.amax        = Tensor(amax.p, DType::FP32, {E});
            view.denominator = Tensor(denom.p, DType::FP32, {1});
        }
    }

    // Python slices just eight experts, preserving the original bytes. Distinct
    // rows in a real bank disable the synthetic fixture's repeated-row shortcut.
    void load_checkpoint(const std::string& root) {
        const auto name = root + (nv ? "/0." : "/20.") + (k == H ? "w13" : "w2");
        auto read       = [&](const char* suffix, void* p, size_t bytes) {
            std::ifstream f(name + suffix, std::ios::binary);
            if (!f.read(static_cast<char*>(p), bytes) || f.peek() != EOF)
                throw std::runtime_error("Invalid expert fixture: " + name + suffix);
        };
        motifs = H;
        q.resize(size_t(8) * H * k / pack);
        s.resize(size_t(8) * H * k / group);
        read(".codes", q.data(), q.size());
        read(".scales", s.data(), s.size());
        codes.copy_from_host(q.data(), q.size());
        scales.copy_from_host(s.data(), s.size());
        if (nv) {
            read(".amax", outer.data(), 8 * sizeof(float));
            read(".denominator", &denominator, sizeof(float));
            amax.copy_from_host(outer.data(), 8 * sizeof(float));
            denom.copy_from_host(&denominator, sizeof(float));
        }
    }

    std::vector<double> project(int e, const Row& act) const {
        std::vector<double> x(k), out(motifs);
        for (int j = 0; j < k; j++) x[j] = value(act, j, nv);
        for (int n = 0; n < motifs; n++) {
            size_t row = e * motifs + n;
            double dot = 0;
            for (int j = 0; j < k; j++) {
                int code = q[row * (k / pack) + j / pack], sc = s[row * (k / group) + j / group];
                double v;
                if (nv) {
                    code = (code >> (4 * (j % 2))) & 15;
                    v    = (code & 8 ? -1 : 1) * double(fp4[code & 7]) * fp8(sc) * outer[e] /
                        denominator;
                } else
                    v = std::ldexp(double(fp8(code)), sc - 127);
                dot += x[j] * v;
            }
            out[n] = dot;
        }
        return out;
    }
};

int id(int proto, int rank) { return (proto * 8 + rank * 17) % E; }

float gamma(int proto, int rank) { return .625f + float((rank + proto) % 8) / 8; }

struct Inputs {
    std::vector<uint16_t> x;
    std::vector<int> ids;
    std::vector<float> gammas;
};

Inputs inputs(int prototypes) {
    std::mt19937 gen(845);
    Inputs p;
    p.x.resize(prototypes * H);
    for (auto& v : p.x) v = bf(std::uniform_real_distribution<float>(-2, 2)(gen));
    for (int i = 0; i < prototypes; i++)
        for (int j = 0; j < 8; j++) {
            p.ids.push_back(id(i, j));
            p.gammas.push_back(gamma(i, j));
        }
    return p;
}

std::vector<double> oracle(const Bank& up, const Bank& down, const Inputs& p, int proto) {
    std::vector<float> x(H);
    for (int j = 0; j < H; j++) x[j] = from_bf(p.x[proto * H + j]);
    auto ax = quant(x, up.nv);
    std::vector<double> out(H);
    for (int rank = 0; rank < 8; rank++) {
        int e   = p.ids[8 * proto + rank];
        auto gu = up.project(e, ax);
        std::vector<float> y(I);
        for (int i = 0; i < I; i++) {
            double g = from_bf(bf(gu[2 * i % gu.size()])),
                   u = from_bf(bf(gu[(2 * i + 1) % gu.size()]));
            double a = (4 * std::tanh(g / 4) / (1 + std::exp(-g))) * (25 * std::tanh(u / 25)) *
                       p.gammas[8 * proto + rank];
            y[i] = from_bf(bf(a));
        }
        auto z = down.project(e, quant(y, up.nv));
        for (int j = 0; j < H; j++) out[j] += from_bf(bf(z[j % z.size()]));
    }
    return out;
}

void run(bool nv, bool bench, const std::string& fixture) {
    auto f = nv ? ops::ExpertBlockFormat::Nvfp4 : ops::ExpertBlockFormat::Mxfp8;
    Bank up(nv, H), down(nv, I);
    auto p    = inputs(16);
    bool real = !fixture.empty();
    if (real) {
        up.load_checkpoint(fixture);
        down.load_checkpoint(fixture);
        for (int i = 0; i < 8; i++) p.ids[i] = i;
    }
    DeviceContext ctx;
    std::vector<std::vector<double>> ref;
    std::vector<std::vector<float>> first(16);
    if (!bench)
        for (int i = 0; i < (real ? 1 : 16); i++) ref.push_back(oracle(up, down, p, i));
    double peak = 0, norm = 0;
    for (int t : (real    ? std::vector<int>{1}
                  : bench ? std::vector<int>{1, 8, 4096}
                          : std::vector<int>{1, 2, 3, 7, 8, 9, 17, 24, 25, 64, 127, 128, 129, 257,
                                             1024, 1025})) {
        std::vector<uint16_t> x(t * H);
        std::vector<int> ids(t * 8);
        std::vector<float> gammas(t * 8);
        auto proto = [&](int i) { return (i + ((t == 1 || bench) ? 0 : 15)) % 16; };
        for (int i = 0; i < t; i++) {
            int n = proto(i);
            std::copy_n(p.x.data() + n * H, H, x.data() + i * H);
            std::copy_n(p.ids.data() + n * 8, 8, ids.data() + i * 8);
            std::copy_n(p.gammas.data() + n * 8, 8, gammas.data() + i * 8);
        }
        DeviceBuffer dx(2 * x.size()), di(4 * ids.size()), dg(4 * gammas.size()), out(4 * x.size());
        dx.copy_from_host(x.data(), dx.bytes);
        di.copy_from_host(ids.data(), di.bytes);
        dg.copy_from_host(gammas.data(), dg.bytes);
        Tensor xt(dx.p, DType::BF16, {H, t}), it(di.p, DType::I32, {8, t}),
            gt(dg.p, DType::FP32, {8, t}), ot(out.p, DType::FP32, {H, t});
        size_t bytes = ops::block_scaled_experts_workspace_capacity_bytes(f, 1, t);
        WorkspaceArena arena(bytes);
        WorkspaceArena planes(size_t(t) * 2400 + 3 * 256);
        auto act = ops::alloc_expert_activation(planes, f, t);
        if (nv)
            ops::nvfp4_activation_quant(xt, act.codes, act.scales, act.amax, ctx.stream);
        else
            ops::mxfp8_activation_quant(xt, act.codes, act.scales, ctx.stream);
        auto launch = [&] {
            ops::block_scaled_experts(act, it, gt, f, up.view, down.view, ot, arena, ctx.stream);
        };
        launch();
        ctx.synchronize();
        if (bench) {
            int loops = t <= 8 ? 64 : 4;
            // Sweep all 128 experts, not the same cached eight from the warm-up.
            // At T=8 alternate disjoint sets of 64; at T=4096 every bank is read.
            DeviceBuffer routes(p.ids.size() * sizeof(int));
            routes.copy_from_host(p.ids.data(), routes.bytes);
            CudaEventTimer timer(ctx);
            timer.start();
            for (int i = 0; i < loops; i++) {
                if (t <= 8) it.data = static_cast<int*>(routes.p) + ((i * t) % 16) * 8;
                launch();
            }
            double ms      = timer.stop_ms() / loops;
            size_t unique  = std::min(t * 8, E);
            double traffic = double(unique) * H * (H + I) * (1. / up.pack + 1. / up.group);
            std::cout << (nv ? "NV" : "MX") << " T=" << t << " ws=" << bytes << " ms=" << ms
                      << " unique-bank GB/s=" << traffic / ms / 1e6
                      << " useful TF/s=" << (2. * t * 8 * H * (H + I)) / ms / 1e9 << '\n';
            continue;
        }
        std::vector<float> y(t * H);
        out.copy_to_host(y.data(), out.bytes);
        for (int i = 0; i < t; i++) {
            int n = proto(i);
            if (first[n].empty())
                first[n].assign(y.begin() + i * H, y.begin() + (i + 1) * H);
            else if (std::memcmp(first[n].data(), y.data() + i * H, H * sizeof(float)))
                throw std::runtime_error("invariance failed");
            double err = 0, den = 0, point = 0, largest = 0;
            for (int j = 0; j < H; j++) {
                double d = y[i * H + j] - ref[n][j];
                if (!std::isfinite(d)) throw std::runtime_error("nonfinite expert output");
                err += d * d;
                den += ref[n][j] * ref[n][j];
                point   = std::max(point, std::abs(d));
                largest = std::max(largest, std::abs(ref[n][j]));
            }
            norm = std::max(norm, std::sqrt(err / den));
            peak = std::max(peak, point);
            // FP32 accumulation order may cross an occasional BF16 midpoint,
            // including just before requantization; systematic raw-dot precision
            // loss must not pass. The independent FP64 oracle never sees workspace.
            constexpr double kRelativeL2 = 1e-3, kGrossRelativePeak = .015;
            if (std::sqrt(err / den) > kRelativeL2 || point > kGrossRelativePeak * largest) {
                std::cerr << "nv=" << nv << " T=" << t << " proto=" << n
                          << " err=" << std::sqrt(err / den) << " peak=" << point
                          << " largest=" << largest << '\n';
                throw std::runtime_error("expert oracle mismatch");
            }
        }
        if (t == 17) {
            ot = Tensor(out.p, DType::BF16, {H, t});
            launch();
            ctx.synchronize();
            std::vector<uint16_t> h(t * H);
            out.copy_to_host(h.data(), h.size() * 2);
            for (int i = 0; i < t * H; i++)
                if (h[i] != bf(y[i])) throw std::runtime_error("BF16 destination mismatch");
        }
    }
    if (!bench)
        std::cout << (nv ? "NV" : "MX") << " expert max abs=" << peak << " max relative L2=" << norm
                  << '\n';
}
} // namespace

int main(int argc, char** argv) {
    bool bench          = argc == 2 && std::string(argv[1]) == "--bench";
    std::string fixture = argc == 3 && std::string(argv[1]) == "--fixture" ? argv[2] : "";
    for (bool nv : {true, false}) run(nv, bench, fixture);
}
