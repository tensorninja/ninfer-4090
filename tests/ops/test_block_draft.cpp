#include "ninfer/ops/bidirectional_gqa_attention.h"
#include "ninfer/ops/recurrent_readout.h"
#include "ops/op_tester.h"
#include <numeric>

namespace {
using namespace ninfer;
using namespace ninfer::test;
using Shape       = std::initializer_list<int>;
constexpr auto BF = DType::BF16;
constexpr int D = 2304, R = 256, B = 3, S = 7, V = 201024;

double rounded(double a) { return bf16_to_f32(f32_to_bf16(float(a))); }

struct Data {
    std::vector<float> h;
    DeviceBuffer d;
    Tensor t;

    Data(Shape dims, int seed, float scale = 1)
        : h(std::accumulate(dims.begin(), dims.end(), size_t(1), std::multiplies<>())),
          d(h.size() * 2), t(d.p, BF, dims) {
        fill_uniform(h, seed, -scale, scale);
        round_to_bf16(h);
        d      = to_device_bf16(h);
        t.data = d.p;
    }
};

int compare(const char* name, Tensor actual, const std::vector<double>& ideal) {
    return verify_reduction(name, from_device_bf16(actual.data, actual.numel()), ideal,
                            {.004, .004, .008});
}

void identical(const Tensor& a, const Tensor& b) {
    if (from_device<uint8_t>(a.data, a.bytes()) != from_device<uint8_t>(b.data, b.bytes()))
        throw std::runtime_error("column invariance failure");
}

int readout() {
    int errors = 0;
    DeviceArena arena(12 << 20);
    auto bf = [&](Shape s) { return arena.alloc(BF, s); };
    Data hidden({D, S, B}, 17), f({D, B}, 18), w({5120, 768}, 19, .03), bias({768}, 20),
        gain({D}, 21), alpha({4}, 22);
    std::array<Data, 4> tap{Data({D, B}, 1), Data({D, B}, 2), Data({D, B}, 3), Data({D, B}, 4)};
    std::array<Tensor, 4> views;
    for (int i = 0; i < 4; i++) views[i] = tap[i].t;
    auto mixed = bf({D, B});
    ops::weighted_mix_rmsnorm(views, alpha.t, gain.t, 1e-6, mixed, nullptr);
    double z = 0;
    for (float a : alpha.h) z += std::exp(double(a));
    std::vector<double> ref(D * B);
    for (int b = 0; b < B; b++) {
        double sq = 0;
        for (int i = 0; i < D; i++) {
            auto j = b * D + i;
            for (int k = 0; k < 4; k++)
                ref[j] += rounded(std::exp(double(alpha.h[k])) / z) * tap[k].h[j];
            sq += ref[j] * ref[j];
        }
        for (int i = 0; i < D; i++) ref[b * D + i] *= gain.h[i] / std::sqrt(sq / D + 1e-6);
        for (int k = 0; k < 4; k++) views[k] = tap[k].t.slice(1, b, 1);
        auto single = bf({D});
        ops::weighted_mix_rmsnorm(views, alpha.t, gain.t, 1e-6, single, nullptr);
        identical(mixed.slice(1, b, 1), single);
    }
    errors += compare("weighted mix", mixed, ref);
    auto ctx = arena.alloc(DType::FP32, {768, B, S});
    ops::recurrent_context(hidden.t, f.t, w.t, bias.t, ctx, nullptr);
    ref.resize(ctx.numel());
    for (int s = 0; s < S; s++)
        for (int b = 0; b < B; b++)
            for (int r = 0; r < 768; r++) {
                double a = bias.h[r];
                for (int k = 0; k < D; k++) {
                    a += double(w.h[r * 5120 + 512 + k]) * hidden.h[(b * S + s) * D + k];
                    a += double(w.h[r * 5120 + 512 + D + k]) * f.h[b * D + k];
                }
                ref[(s * B + b) * 768 + r] = a;
            }
    auto host_ctx = from_device<float>(ctx.data, ctx.numel());
    errors +=
        verify_reduction("recurrent context", std::vector<double>(host_ctx.begin(), host_ctx.end()),
                         ref, {1e-6, 1e-6, 3e-6});
    std::vector<float> raw(B * 768);
    fill_uniform(raw, 23, -3, 3);
    auto buf = to_device(raw);
    Tensor cr(buf.p, DType::FP32, {768, B});
    Data state({R, B}, 24), embed({R, V}, 25);
    std::vector<int> pid{200055, 57, 1007};
    auto di = to_device(pid);
    Tensor ids(di.p, DType::I32, {B});
    auto next = bf({R, B}), latent = bf({R, B});
    ops::recurrent_gate(cr, w.t, state.t, embed.t, ids, next, latent, nullptr);
    ref.resize(R * B);
    std::vector<double> lat(ref.size());
    for (int b = 0; b < B; b++)
        for (int i = 0; i < R; i++) {
            double u[3];
            for (int j = 0; j < 3; j++) {
                int r    = i + j * R;
                double v = raw[b * 768 + r];
                for (int k = 0; k < R; k++) {
                    v += double(w.h[r * 5120 + k]) * state.h[b * R + k];
                    v += double(w.h[r * 5120 + R + k]) * embed.h[pid[b] * R + k];
                }
                u[j] = rounded(v);
            }
            double g       = rounded(1 / (1 + std::exp(-u[0])));
            ref[b * R + i] = rounded(g * state.h[b * R + i]) +
                             rounded(rounded(1 - g) * rounded(std::tanh(u[1])));
            lat[b * R + i] = std::tanh(u[2]);
        }
    errors += compare("recurrent state", next, ref);
    errors += compare("recurrent latent", latent, lat);
    Data a({V, B}, 26, 4), weights({R, V}, 27, .03), fb({V}, 28);
    auto logits = bf({V, B});
    ops::projected_softcap(a.t, state.t, weights.t, fb.t, 30, logits, nullptr);
    ref.resize(V * B);
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < V; i++) {
            double v = fb.h[i];
            for (int k = 0; k < R; k++) v += double(weights.h[i * R + k]) * state.h[b * R + k];
            ref[b * V + i] = 30 * std::tanh(rounded(a.h[b * V + i] + rounded(v)) / 30);
        }
        auto single = bf({V});
        ops::projected_softcap(a.t.slice(1, b, 1), state.t.slice(1, b, 1), weights.t, fb.t, 30,
                               single, nullptr);
        identical(single, logits.slice(1, b, 1));
        auto one = bf({R}), lc = bf({R});
        ops::recurrent_gate(cr.slice(1, b, 1), w.t, state.t.slice(1, b, 1), embed.t,
                            ids.slice(0, b, 1), one, lc, nullptr);
        identical(one, next.slice(1, b, 1));
        identical(lc, latent.slice(1, b, 1));
        for (int s = 0; s < S; s++) {
            auto h   = hidden.t.slice(2, b, 1).slice(1, s, 1).view({D});
            auto out = arena.alloc(DType::FP32, {768});
            ops::recurrent_context(h, f.t.slice(1, b, 1), w.t, bias.t, out, nullptr);
            identical(out, ctx.slice(2, s, 1).slice(1, b, 1));
        }
    }
    errors += compare("projected softcap", logits, ref);
    // Fold a tile of real-width rows including both ends of a CTA; each output has the full inner
    // dimension.
    Data head({D, 33}, 30), projection({R, D}, 31), hb({D}, 32);
    auto fw = bf({R, 33}), bb = bf({33});
    ops::fold_affine_readout(head.t, projection.t, hb.t, fw, bb, nullptr);
    ref.resize(33 * R);
    lat.resize(33);
    for (int i = 0; i < 33; i++) {
        double y = 0;
        for (int k = 0; k < D; k++) y += double(head.h[i * D + k]) * hb.h[k];
        lat[i] = y;
        for (int j = 0; j < R; j++) {
            double v = 0;
            for (int k = 0; k < D; k++) v += double(head.h[i * D + k]) * projection.h[k * R + j];
            ref[i * R + j] = v;
        }
    }
    errors += compare("fold matrix", fw, ref);
    errors += compare("fold bias", bb, lat);
    // Real vocabulary with periodic represented rows: compute each distinct FP64
    // oracle row once, then check every produced bit, including the vocabulary tail.
    DeviceBuffer full_head(2ULL * V * D), full_weight(2ULL * V * R), full_bias(2 * V);
    auto* dest = static_cast<uint16_t*>(full_head.p);
    cuda_check(cudaMemcpy(dest, head.t.data, head.t.bytes(), cudaMemcpyDeviceToDevice),
               "fold tile");
    for (int n = 33; n < V; n *= 2)
        cuda_check(cudaMemcpy(dest + size_t(n) * D, dest, size_t(std::min(n, V - n)) * D * 2,
                              cudaMemcpyDeviceToDevice),
                   "fold input");
    Tensor full_fw(full_weight.p, BF, {R, V}), full_fb(full_bias.p, BF, {V});
    ops::fold_affine_readout(Tensor(dest, BF, {D, V}), projection.t, hb.t, full_fw, full_fb,
                             nullptr);
    auto fw_bits     = from_device<uint16_t>(full_weight, V * R),
         fb_bits     = from_device<uint16_t>(full_bias, V);
    auto expected_fw = from_device<uint16_t>(fw.data, fw.numel()),
         expected_fb = from_device<uint16_t>(bb.data, bb.numel());
    for (int i = 0; i < V; i++)
        if (fb_bits[i] != expected_fb[i % 33] ||
            !std::equal(fw_bits.begin() + R * i, fw_bits.begin() + R * (i + 1),
                        expected_fw.begin() + R * (i % 33)))
            throw std::runtime_error("full vocabulary fold mismatch");
    return errors;
}

int attention(bool ring) {
    constexpr int W = 8, P = 34, Pad = 1088;
    std::vector<int> len{0, 66, 2107}, sel{2, 0, 1}, tbl(P * B);
    std::iota(tbl.rbegin(), tbl.rend(), 0);
    auto dl = to_device(len), ds = to_device(sel), dt = to_device(tbl);
    Tensor lens(dl.p, DType::I32, {B}), lanes(ds.p, DType::I32, {B});
    Data q({128, 24, W, B}, 77), k({128, 8, W, B}, 78), v({128, 8, W, B}, 79),
        ck({128, (ring ? Pad : 64), 8, (ring ? B : P * B)}, 80),
        cv({128, (ring ? Pad : 64), 8, (ring ? B : P * B)}, 81);
    ops::BlockContextCache cache;
    if (ring)
        cache = CyclicKVCacheLayerView{ck.t, cv.t, 1032, Pad, 8, 128, B};
    else
        cache = PagedKVBatchLayerView{.k_pages      = ck.t,
                                      .v_pages      = cv.t,
                                      .block_tables = Tensor(dt.p, DType::I32, {P, B}),
                                      .head_dim     = 128,
                                      .num_kv_heads = 8};
    DeviceBuffer dest(q.t.bytes());
    Tensor out(dest.p, BF, {128, 24, W, B});
    WorkspaceArena ws(ops::block_context_workspace_bytes(ring, P * 64, W, B));
    ops::bidirectional_gqa_attention(q.t, k.t, v.t, lens, lanes, cache, P * 64, ws, out, nullptr);
    std::vector<double> ref(q.t.numel());
    for (int b = 0; b < B; b++) {
        int L = len[b], first = ring ? std::max(0, L - 1024) : 0;
        for (int col = 0; col < W; col++)
            for (int h = 0; h < 24; h++) {
                int off = 128 * (h + 24 * (col + W * b));
                std::vector<double> scores;
                std::vector<const float*> vals;
                for (int p = first; p < L + W; p++) {
                    const float *key, *val;
                    if (p < L) {
                        int i =
                            ring ? 128 * ((p % 1032) + Pad * (h / 3 + 8 * sel[b]))
                                 : 128 * ((p % 64) + 64 * (h / 3 + 8 * tbl[P * sel[b] + p / 64]));
                        key = &ck.h[i];
                        val = &cv.h[i];
                    } else {
                        int i = 128 * (h / 3 + 8 * (p - L + W * b));
                        key   = &k.h[i];
                        val   = &v.h[i];
                    }
                    scores.push_back(std::inner_product(key, key + 128, q.h.begin() + off, 0.,
                                                        std::plus<double>(),
                                                        std::multiplies<double>()) /
                                     std::sqrt(128.));
                    vals.push_back(val);
                }
                double z = 0;
                for (auto& s : scores) {
                    s = std::exp(s);
                    z += s;
                }
                for (size_t j = 0; j < scores.size(); j++)
                    for (int d = 0; d < 128; d++) ref[off + d] += scores[j] / z * vals[j][d];
            }
        DeviceBuffer single(2 * 3072 * W);
        Tensor o(single.p, BF, {128, 24, W, 1});
        ops::bidirectional_gqa_attention(q.t.slice(3, b, 1), k.t.slice(3, b, 1), v.t.slice(3, b, 1),
                                         lens.slice(0, b, 1), lanes.slice(0, b, 1), cache, L, ws, o,
                                         nullptr);
        identical(o, out.slice(3, b, 1));
    }
    return compare(ring ? "wrapped block context" : "paged block context", out, ref);
}
} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) return 77;
    try {
        return (readout() + attention(true) + attention(false)) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
