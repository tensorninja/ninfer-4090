#include "core/decode_graph.h"
#include "ninfer/ops/ple.h"
#include "ops/op_tester.h"

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

namespace {
constexpr int H = 2048, C = 4 * H, P = 31;
using Words = std::vector<uint16_t>;
constexpr ReductionCriterion residual_profile{0.0025, 1e-4, 0.0065};
constexpr ReductionCriterion record_profile{0.002, 1e-5, 0.004};

Words random_words(int n, unsigned seed, float scale) {
    std::vector<float> f(n);
    fill_uniform(f, seed, -scale, scale);
    Words w;
    w.reserve(n);
    for (float x : f) w.push_back(f32_to_bf16(x));
    return w;
}

double get(const Words& w, int i) { return bf16_to_f32(w[i]); }

// Reuse a 31-column, lane-phase-shifted fixture. This permits testing the full B,T matrix
// without a second 8x4096x8192 tensor of doubles. The oracle computes each distinct column
// from its represented BF16 inputs, including the first nine columns of every continuation.
struct Fixture {
    Words h = random_words(C * P, 11, .8), k = random_words(C * P, 22, .9),
          v  = random_words(H * P, 33, 1.3);
    Words wk = random_words(C, 4, .4), wq = random_words(C, 5, .6), wc = random_words(C, 6, .45);
    Words conv = random_words(C * 4, 7, .7), initial = random_words(C * 9 * 8, 8, 1.5);
    std::vector<double> gv, z;

    Fixture() : gv(C * P), z(C * P) {
        // A zero gate, a saturated negative gate and a value near the norm epsilon.
        std::fill_n(k.begin(), H, 0);
        for (int j = H; j < 2 * H; ++j) k[j] = h[j] ^ 0x8000;
        for (int j = 0; j < H; ++j) v[j] = f32_to_bf16(get(v, j) * .001);
        for (int t = 0; t < P; ++t)
            for (int s = 0; s < 4; ++s) {
                int base  = t * C + s * H;
                double kk = 0, qq = 0;
                for (int j = 0; j < H; ++j) {
                    kk += std::pow(get(k, base + j), 2);
                    qq += std::pow(get(h, base + j), 2);
                }
                double dot = 0;
                for (int j = 0; j < H; ++j) {
                    double nk =
                        get(k, base + j) / std::sqrt(kk / H + 1e-6f) * (1 + get(wk, s * H + j));
                    double nq =
                        get(h, base + j) / std::sqrt(qq / H + 1e-6f) * (1 + get(wq, s * H + j));
                    dot += nk * nq;
                }
                double g = dot / std::sqrt(double(H));
                double gate =
                    1 /
                    (1 + std::exp(-((g > 0) - (g < 0)) * std::sqrt(std::max(std::abs(g), 1e-6))));
                double vv = 0;
                for (int j = 0; j < H; ++j) {
                    gv[base + j] = gate * get(v, t * H + j);
                    vv += std::pow(gv[base + j], 2);
                }
                for (int j = 0; j < H; ++j)
                    z[base + j] =
                        gv[base + j] * (1 + get(wc, s * H + j)) / std::sqrt(vv / H + 1e-6f);
            }
    }

    static int col(int b, int t) { return (t + 7 * b) % P; }

    double record(int b, int t, int c, bool shared = false) const {
        return t < 0 ? get(initial, ((shared ? 0 : b) * 9 + t + 9) * C + c) : z[col(b, t) * C + c];
    }

    std::vector<double> residual(int b, int t, bool shared = false) const {
        std::vector<double> y(C);
        int base = col(b, t) * C;
        for (int c = 0; c < C; ++c) {
            double conv_out = 0;
            for (int j = 0; j < 4; ++j)
                conv_out += record(b, t - 9 + j * 3, c, shared) * get(conv, j * C + c);
            y[c] = get(h, base + c) + gv[base + c] + conv_out / (1 + std::exp(-conv_out));
        }
        return y;
    }
};

// Replicate a period per lane before upload, not the much larger oracle in host memory.
void upload(DeviceBuffer& buf, const Words& pattern, int width, const std::vector<int>& seg) {
    for (int b = 0; b < int(seg.size()) / 2; ++b) {
        int len = seg[2 * b + 1];
        Words lane(std::size_t(len) * width);
        for (int t = 0; t < len; ++t)
            std::copy_n(pattern.data() + Fixture::col(b, t) * width, width,
                        lane.data() + std::size_t(t) * width);
        if (len)
            buf.copy_from_host(lane.data(), lane.size() * 2, std::size_t(seg[2 * b]) * width * 2);
    }
}

int mix_case(const Fixture& f, int width, int bcount, bool record, bool ragged, cudaStream_t stream,
             bool shared = false) {
    std::vector<int> seg;
    int n = 0;
    for (int b = 0; b < bcount; ++b) {
        int len = ragged ? (b == 1 ? 0 : std::max(1, width - b)) : width;
        if (shared) len = 1 + (7 * b) % width;
        seg.insert(seg.end(), {n, len});
        n += len;
    }
    DeviceBuffer hd(std::size_t(n) * C * 2), kd(hd.bytes), vd(std::size_t(n) * H * 2);
    DeviceBuffer state(std::size_t(shared ? 1 : bcount) * 9 * C * 2), zd(record ? hd.bytes : 2);
    auto segments = to_device(seg), wk = to_device(f.wk), wq = to_device(f.wq),
         wc = to_device(f.wc), conv = to_device(f.conv);
    state.copy_from_host(f.initial.data(), state.bytes);
    upload(hd, f.h, C, seg);
    upload(kd, f.k, C, seg);
    upload(vd, f.v, H, seg);
    constexpr auto bf = DType::BF16;
    Tensor h(hd.p, bf, {C, n}), k(kd.p, bf, {C, n}), v(vd.p, bf, {H, n}),
        history(state.p, bf, {C, 9, shared ? 1 : bcount});
    Tensor rows(segments.p, DType::I32, {2, bcount});
    PleMixWeights weights{
        {wk.p, bf, {C}}, {wq.p, bf, {C}}, {wc.p, bf, {C}}, {conv.p, bf, {C, 4}}, 1e-6f};
    WorkspaceArena arena(ple_mix_workspace_bytes(
        record ? PleMixForm::RecordWindow : PleMixForm::UpdateHistory, 1, n));
    auto call = [&] {
        if (record) {
            Tensor z(zd.p, bf, {C, n});
            ple_mix_window(h, k, v, weights, rows, history, z, arena, stream);
        } else
            ple_mix(h, k, v, weights, rows, history, arena, stream);
    };
    if (width <= 7) {
        DecodeGraphDefinition graph;
        DecodeGraphExecutable exec;
        graph.capture(stream, call);
        exec.instantiate(graph);
        exec.launch(stream);
        cuda_synchronize(stream);
    } else {
        call();
        cuda_synchronize(stream);
    }

    for (int b = 0; b < bcount; ++b) {
        int len = seg[2 * b + 1], start = seg[2 * b];
        std::vector<std::vector<double>> oracle;
        for (int t = 0; t < std::min(len, P + 9); ++t) oracle.push_back(f.residual(b, t, shared));
        Words got(std::size_t(C) * len), normalized(record ? got.size() : 0);
        if (len) hd.copy_to_host(got.data(), got.size() * 2, std::size_t(start) * C * 2);
        if (record && len)
            zd.copy_to_host(normalized.data(), got.size() * 2, std::size_t(start) * C * 2);
        std::vector<double> actual(C);
        for (int t = 0; t < len; ++t) {
            int ref = t < 9 ? t : 9 + (t - 9) % P;
            for (int c = 0; c < C; ++c) actual[c] = get(got, t * C + c);
            auto stats = compute_reduction_stats(actual.data(), oracle[ref].data(), C);
            if (!reduction_passes(stats, C, residual_profile))
                return verify_reduction("residual", actual, oracle[ref], residual_profile);
            if (record) {
                for (int c = 0; c < C; ++c) actual[c] = get(normalized, t * C + c);
                std::span<const double> expected(f.z.data() + Fixture::col(b, t) * C, C);
                stats = compute_reduction_stats(actual.data(), expected.data(), C);
                if (!reduction_passes(stats, C, record_profile))
                    return verify_reduction("record", actual, expected, record_profile);
            }
        }
        if (shared) {
            // Each ordinary window call starts from the original history, not its neighbour.
            Words src;
            for (int t = 0; t < len; ++t) {
                auto it = f.h.begin() + Fixture::col(b, t) * C;
                src.insert(src.end(), it, it + C);
            }
            auto single = to_device(src), one = to_device(std::vector<int>{0, len});
            DeviceBuffer records(len * C * 2);
            Tensor hs(single.p, bf, {C, len}), zs(records.p, bf, {C, len});
            ple_mix_window(hs, {(uint16_t*)kd.p + start * C, bf, {C, len}},
                           {(uint16_t*)vd.p + start * H, bf, {H, len}}, weights,
                           {one.p, DType::I32, {2}}, history, zs, arena, stream);
            cuda_synchronize(stream);
            if (verify_exact("shared residual parity", got,
                             from_device<uint16_t>(single, len * C)) ||
                verify_exact("shared record parity", normalized,
                             from_device<uint16_t>(records, len * C)))
                return 1;
        }
        Words final(C * 9);
        state.copy_to_host(final.data(), final.size() * 2, std::size_t(shared ? 0 : b) * C * 9 * 2);
        std::vector<double> expected(C);
        for (int j = 0; j < 9; ++j) {
            for (int c = 0; c < C; ++c) {
                int t = (record ? 0 : len) - 9 + j;
                if (t < 0 && final[j * C + c] != f.initial[((shared ? 0 : b) * 9 + t + 9) * C + c])
                    return 1;
                expected[c] = f.record(b, t, c, shared);
                actual[c]   = get(final, j * C + c);
            }
            if (verify_reduction("history", actual, expected, record_profile)) return 1;
        }
    }
    return 0;
}

// ple_mix_commit is an exact transform: each lane keeps the last nine words of its history
// followed by its committed record columns.
int commit_case(cudaStream_t stream) {
    constexpr int B = 4, N = 24;
    const std::vector<int> commits{0, 2, 5, 0, 6, 4, 12, 9};
    const Words record = random_words(C * N, 41, 2.0), initial = random_words(C * 9 * B, 42, 2.0);
    DeviceBuffer zd(record.size() * 2), state(initial.size() * 2);
    zd.copy_from_host(record.data(), zd.bytes);
    state.copy_from_host(initial.data(), state.bytes);
    auto table = to_device(commits);
    Tensor z(zd.p, DType::BF16, {C, N}), history(state.p, DType::BF16, {C, 9, B});
    Tensor rows(table.p, DType::I32, {2, B});
    ple_mix_commit(z, rows, history, stream);
    cuda_synchronize(stream);
    Words got(initial.size());
    state.copy_to_host(got.data(), state.bytes);
    for (int b = 0; b < B; ++b) {
        const int first = commits[2 * b], len = commits[2 * b + 1];
        for (int j = 0; j < 9; ++j) {
            const int src = len - 9 + j;
            for (int c = 0; c < C; ++c) {
                const uint16_t want = src < 0 ? initial[(b * 9 + j + len) * C + c]
                                              : record[(first + src) * C + c];
                if (got[(b * 9 + j) * C + c] != want) {
                    std::fprintf(stderr, "ple_mix_commit lane %d column %d channel %d\n", b, j, c);
                    return 1;
                }
            }
        }
    }
    return 0;
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    Fixture f;
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream), "stream");
    for (int b : {1, 4, 8})
        for (int t : {1, 7, 513, 4096})
            if (mix_case(f, t, b, t == 7, false, stream)) return 1;
    for (bool record : {true, false})
        if (mix_case(f, 7, 8, record, true, stream)) return 1;
    if (mix_case(f, 19, 13, true, false, stream, true)) return 1;
    if (commit_case(stream)) return 1;
    cuda_check(cudaStreamDestroy(stream), "stream");
    return 0;
}
