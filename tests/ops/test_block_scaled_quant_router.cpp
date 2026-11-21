#include "block_scaled_oracle.h"
#include "ninfer/ops/block_scaled_experts.h"
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace ninfer;
using namespace block_oracle;

namespace {
template <class T>
std::vector<T> read(const DeviceBuffer& d) {
    std::vector<T> v(d.bytes / sizeof(T));
    d.copy_to_host(v.data(), d.bytes);
    return v;
}

void codec(int k, bool nv) {
    constexpr int t = 103;
    std::mt19937 gen(41);
    std::uniform_real_distribution<float> random(-4, 4);
    std::vector<uint16_t> h(t * k);
    for (int r = 0; r < t; r++)
        for (int j = 0; j < k; j++) {
            uint16_t c = bf(random(gen));
            if (r == 0) c = (j % 2) << 15;
            if (r == 1) c = j % 128;
            if (r == 2) c = bf(j % 2 ? 448.f : 448.f / 256);
            if (r == 3) c = bf(NAN);
            if (r == 4 && j == 5) c = bf(INFINITY);
            if (r == 5) c = 0x7f7f;
            if (r == 6 && j == 0) c = bf(NAN);
            if (r == 7) c = bf(j % 16 == 15 ? 6.f : (j % 15) * .25f);
            h[r * k + j] = c;
        }
    DeviceBuffer x(h.size() * 2), q(nv ? h.size() / 2 : h.size()), s(h.size() / (nv ? 16 : 32)),
        a(4 * t);
    x.copy_from_host(h.data(), x.bytes);
    Tensor xt(x.p, DType::BF16, {k, t}),
        qt(q.p, nv ? DType::U8 : DType::FP8_E4M3FN, {nv ? k / 2 : k, t}),
        st(s.p, nv ? DType::FP8_E4M3FN : DType::U8, {nv ? k / 16 : k / 32, t}),
        at(a.p, DType::FP32, {t});
    if (nv)
        ops::nvfp4_activation_quant(xt, qt, st, at, nullptr);
    else
        ops::mxfp8_activation_quant(xt, qt, st, nullptr);
    auto qc = read<uint8_t>(q), sc = read<uint8_t>(s);
    auto ac = nv ? read<float>(a) : std::vector<float>{};
    for (int r = 0; r < t; r++) {
        std::vector<float> v(k);
        std::transform(h.begin() + r * k, h.begin() + (r + 1) * k, v.begin(), from_bf);
        auto ref = quant(v, nv);
        if (!std::equal(ref.codes.begin(), ref.codes.end(), qc.begin() + r * ref.codes.size()) ||
            !std::equal(ref.scales.begin(), ref.scales.end(), sc.begin() + r * ref.scales.size()) ||
            (nv && std::bit_cast<uint32_t>(ref.amax) != std::bit_cast<uint32_t>(ac[r])))
            throw std::runtime_error("codec mismatch row " + std::to_string(r) +
                                     " nv=" + std::to_string(nv));
    }
}

void router() {
    int k = 2304, t = 17;
    std::mt19937 gen(651);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<uint16_t> w(k * 128);
    std::vector<float> b(128);
    std::vector<uint16_t> x(k * t);
    for (auto& v : w) v = bf(random(gen) * .02f);
    for (int j = 0; j < k * t; j++) x[j] = j < k ? 0 : bf(random(gen));
    for (int e = 0; e < 128; e++) b[e] = (e % 8) * .01f;
    DeviceBuffer dx(x.size() * 2), dw(w.size() * 2), db(512), di(t * 32), dp(t * 32);
    dx.copy_from_host(x.data(), dx.bytes);
    dw.copy_from_host(w.data(), dw.bytes);
    db.copy_from_host(b.data(), db.bytes);
    Tensor xt(dx.p, DType::BF16, {k, t}), wt(dw.p, DType::BF16, {k, 128}),
        bt(db.p, DType::FP32, {128}), it(di.p, DType::I32, {8, t}), pt(dp.p, DType::FP32, {8, t});
    ops::sigmoid_top8_router(xt, wt, bt, it, pt, nullptr);
    auto ids     = read<int>(di);
    auto weights = read<float>(dp);
    double worst = 0;
    for (int r = 0; r < t; r++) {
        std::array<double, 128> s;
        std::array<int, 128> perm;
        std::iota(perm.begin(), perm.end(), 0);
        for (int e = 0; e < 128; e++) {
            double z = 0;
            for (int j = 0; j < k; j++) z += double(from_bf(x[r * k + j])) * from_bf(w[e * k + j]);
            s[e] = 1 / (1 + std::exp(-z));
        }
        std::stable_sort(perm.begin(), perm.end(),
                         [&](int i, int j) { return s[i] + b[i] > s[j] + b[j]; });
        double sum = 0;
        for (int j = 0; j < 8; j++) {
            int i = ids[8 * r + j];
            if (i < 0 || i >= 128 || i != perm[j]) throw std::runtime_error("router selection");
            sum += s[i];
        }
        for (int j = 0; j < 8; j++) {
            double err = std::abs(weights[r * 8 + j] - 8 * s[perm[j]] / (sum + 1e-20));
            if (!(err < 1e-6)) throw std::runtime_error("router gamma");
            worst = std::max(worst, err);
        }
    }
    std::cout << "router max absolute gamma error " << worst << '\n';
}
} // namespace

int main() {
    for (int k : {32, 1152, 2304})
        for (bool nv : {false, true}) codec(k, nv);
    codec(16, true);
    router();
    std::cout << "exact codecs passed\n";
}
