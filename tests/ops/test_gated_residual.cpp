// Gated residual (four-stream hyper-connection) Op suite: read, combine+read, expand+read and
// combine-only, in the sublayer (inject) and final-mixer forms, against one FP64 oracle at the
// real geometry (S=4, H=2048, R=256, W8G32 down/up).
#include "ninfer/ops/gated_residual.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;
namespace qw = ninfer::test::quantized_weight;

namespace {

constexpr int kS     = kGatedResidualStreams;
constexpr int kH     = kGatedResidualHidden;
constexpr int kHS    = kS * kH;
constexpr int kR     = kGatedResidualRank;
constexpr float kEps = 1.0e-6F;

// x: BF16 output of two rank-limited contractions over BF16 operands (z, the dequantized
// weights and silu(a/S) are BF16 MMA operands) and a four-term gated mean.
constexpr ReductionCriterion x_criterion() {
    return {/*relative_l2*/ 6.0e-3, /*gross_absolute*/ 1.0e-3,
            /*gross_relative_to_max_reference*/ 2.0e-2};
}

// w = 2 sigmoid(c/4) in FP32, c an 8192-term dot product over BF16 z. The z rounding moves c by
// up to ~0.04 at |c| ~ 45, so w by up to ~5e-3 (5.3e-3 on the real layer-0 inject weights, where
// the reference's own BF16 path errs by 9.1e-3). The limit is one BF16 ulp of w in [1, 2), the
// quantum of the reference's materialized w.
constexpr PointwiseCriterion w_criterion() { return {/*absolute*/ 0x1p-7, /*relative*/ 0.0}; }

// The combined residual: one BF16 rounding of the FP32 FMA (at most half a BF16 ulp plus the
// FP32 step), compared with the exact FP64 sum.
constexpr PointwiseCriterion residual_criterion() {
    return {/*absolute*/ 0.0, /*relative*/ 3.92e-3};
}

enum class Form { Read, Combine, Expand };

const char* form_name(Form f) {
    switch (f) {
    case Form::Read: return "read";
    case Form::Combine: return "combine_read";
    case Form::Expand: return "expand_read";
    }
    return "?";
}

std::vector<std::uint16_t> to_bf16_words(const std::vector<float>& v) {
    std::vector<std::uint16_t> w(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) { w[i] = f32_to_bf16(v[i]); }
    return w;
}

std::vector<float> from_words(const std::vector<std::uint16_t>& w) {
    std::vector<float> v(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) { v[i] = bf16_to_f32(w[i]); }
    return v;
}

DeviceBuffer device_words(const std::vector<std::uint16_t>& w) { return to_device(w); }

// Host weights resembling the checkpoint's: down/up ~ N(0, 0.05/0.12) with a few heavy columns,
// inject ~ N(0, 0.05), norm offsets mostly in [-1, 2] with some large gains.
struct HostWeights {
    qw::PackedWeight down, up;
    std::vector<std::uint16_t> norm, inject; // inject [S][HS]
    std::vector<float> norm_f, inject_f;
};

HostWeights make_weights(std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> down(static_cast<std::size_t>(kR) * kHS), up(static_cast<std::size_t>(kHS) * kR);
    for (auto& v : down) { v = 0.05F * normal(rng); }
    for (int k = 0; k < kHS; k += 97) {
        for (int j = 0; j < kR; ++j) { down[static_cast<std::size_t>(j) * kHS + k] *= 6.0F; }
    }
    for (auto& v : up) { v = 0.12F * normal(rng); }
    HostWeights w;
    round_to_bf16(down);
    round_to_bf16(up);
    w.down = qw::pack_w8g32_row_split(down, kR, kHS);
    w.up   = qw::pack_w8g32_row_split(up, kHS, kR);
    w.norm_f.resize(kHS);
    std::uniform_real_distribution<float> uniform(-1.0F, 2.0F);
    for (int i = 0; i < kHS; ++i) { w.norm_f[i] = (i % 211 == 5) ? 9.0F : uniform(rng); }
    w.inject_f.resize(static_cast<std::size_t>(kS) * kHS);
    for (auto& v : w.inject_f) { v = 0.05F * normal(rng); }
    round_to_bf16(w.norm_f);
    round_to_bf16(w.inject_f);
    w.norm   = to_bf16_words(w.norm_f);
    w.inject = to_bf16_words(w.inject_f);
    return w;
}

struct DeviceWeights {
    DeviceBuffer down, up, norm, inject;
    GatedResidualWeights sublayer, mixer;
};

DeviceWeights upload(const HostWeights& h) {
    DeviceWeights d;
    d.down   = to_device(h.down.payload);
    d.up     = to_device(h.up.payload);
    d.norm   = device_words(h.norm);
    d.inject = device_words(h.inject);
    GatedResidualWeights base;
    base.norm = Tensor(d.norm.p, DType::BF16, {kHS});
    base.down = h.down.device_weight(d.down.p);
    base.up   = h.up.device_weight(d.up.p);
    d.mixer   = base;
    d.sublayer        = base;
    d.sublayer.inject = Tensor(d.inject.p, DType::BF16, {kHS, kS});
    return d;
}

struct Inputs {
    int T = 0;
    std::vector<std::uint16_t> h, y, e; // h [HS,T], y/e [H,T]
    std::vector<float> w_prev;          // [S,T]
};

// Streams with distinct scales, a shared component and an outlier feature, so the per-stream
// norms, the gates and the stream mean are all non-trivial.
Inputs make_inputs(int T, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> coef(0.05F, 1.95F);
    const float scale[kS] = {1.0F, 3.0F, 0.3F, 10.0F};
    Inputs in;
    in.T = T;
    std::vector<float> h(static_cast<std::size_t>(kHS) * T), y(static_cast<std::size_t>(kH) * T),
        e(static_cast<std::size_t>(kH) * T);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < kH; ++d) {
            const float shared = normal(rng);
            for (int s = 0; s < kS; ++s) {
                float v = scale[s] * (shared + 0.5F * normal(rng));
                if (d == 7) { v *= 40.0F; }
                h[static_cast<std::size_t>(t) * kHS + s * kH + d] = v;
            }
            y[static_cast<std::size_t>(t) * kH + d] = 2.0F * normal(rng);
            e[static_cast<std::size_t>(t) * kH + d] = (d == 7 ? 30.0F : 1.0F) * normal(rng);
        }
    }
    in.h = to_bf16_words(h);
    in.y = to_bf16_words(y);
    in.e = to_bf16_words(e);
    in.w_prev.resize(static_cast<std::size_t>(kS) * T);
    for (auto& v : in.w_prev) { v = coef(rng); }
    return in;
}

double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// The semantic residual r of the read, as FP64 values of BF16 words (combine rounded once).
std::vector<double> residual_ref(Form form, const Inputs& in, int t) {
    std::vector<double> r(kHS);
    for (int i = 0; i < kHS; ++i) {
        const int s = i / kH, d = i % kH;
        if (form == Form::Expand) {
            r[i] = bf16_to_f32(in.e[static_cast<std::size_t>(t) * kH + d]);
        } else {
            const double h = bf16_to_f32(in.h[static_cast<std::size_t>(t) * kHS + i]);
            if (form == Form::Combine) {
                const double exact = h + static_cast<double>(in.w_prev[t * kS + s]) *
                                             bf16_to_f32(in.y[static_cast<std::size_t>(t) * kH + d]);
                r[i] = bf16_to_f32(f32_to_bf16(static_cast<float>(exact)));
            } else {
                r[i] = h;
            }
        }
    }
    return r;
}

// The complete read of one column in FP64 from the decoded weights.
void read_ref(const HostWeights& w, bool inject, const std::vector<double>& r, double* x,
              double* wout) {
    std::vector<double> n(kHS);
    for (int s = 0; s < kS; ++s) {
        double ss = 0.0;
        for (int d = 0; d < kH; ++d) { ss += r[s * kH + d] * r[s * kH + d]; }
        const double rho = 1.0 / std::sqrt(ss / kH + static_cast<double>(kEps));
        for (int d = 0; d < kH; ++d) {
            const int i = s * kH + d;
            n[i]        = r[i] * rho * (1.0 + static_cast<double>(w.norm_f[i]));
        }
    }
    std::vector<double> u(kR);
    for (int j = 0; j < kR; ++j) {
        const float* row = w.down.dequant.data() + static_cast<std::size_t>(j) * kHS;
        double a         = 0.0;
        for (int i = 0; i < kHS; ++i) { a += static_cast<double>(row[i]) * n[i]; }
        a /= kS;
        u[j] = a * sigmoid(a);
    }
    for (int d = 0; d < kH; ++d) {
        double acc = 0.0;
        for (int s = 0; s < kS; ++s) {
            const int i      = s * kH + d;
            const float* row = w.up.dequant.data() + static_cast<std::size_t>(i) * kR;
            double b         = 0.0;
            for (int j = 0; j < kR; ++j) { b += static_cast<double>(row[j]) * u[j]; }
            acc += sigmoid(b) * n[i];
        }
        x[d] = acc / kS;
    }
    if (inject) {
        for (int k = 0; k < kS; ++k) {
            double c = 0.0;
            for (int i = 0; i < kHS; ++i) {
                c += static_cast<double>(w.inject_f[static_cast<std::size_t>(k) * kHS + i]) * n[i];
            }
            wout[k] = 2.0 * sigmoid(c / kS);
        }
    }
}

struct Outputs {
    std::vector<std::uint16_t> x, residual;
    std::vector<float> w;
};

struct Run {
    DeviceBuffer h, y, e, w_prev, residual, x, w, workspace;
};

// The persistent hand-over counters, zeroed once and shared by every call (one stream at a time).
DeviceBuffer* g_sync = nullptr;

Tensor sync_tensor() { return Tensor(g_sync->p, DType::I32, {kGatedResidualSyncInts}); }

// The split route leaves every counter at zero.
int check_sync_clear(const std::string& label) {
    const auto words = from_device<std::int32_t>(*g_sync, kGatedResidualSyncInts);
    for (std::int32_t v : words) {
        if (v != 0) {
            std::cerr << label << ": sync counters not zero on return\n";
            return 1;
        }
    }
    return 0;
}

Run prepare(const Inputs& in) {
    const int T = in.T;
    Run run;
    run.h      = device_words(in.h);
    run.y      = device_words(in.y);
    run.e      = device_words(in.e);
    run.w_prev = to_device(in.w_prev);
    run.residual = DeviceBuffer(static_cast<std::size_t>(kHS) * T * 2);
    run.x        = DeviceBuffer(static_cast<std::size_t>(kH) * T * 2);
    run.w        = DeviceBuffer(static_cast<std::size_t>(kS) * T * 4);
    run.workspace = DeviceBuffer(gated_residual_workspace_capacity_bytes(T, T));
    return run;
}

void invoke(Form form, bool inject, bool in_place, const DeviceWeights& dw, Run& run, int T,
            cudaStream_t stream) {
    Tensor h(run.h.p, DType::BF16, {kHS, T});
    Tensor y(run.y.p, DType::BF16, {kH, T});
    Tensor e(run.e.p, DType::BF16, {kH, T});
    Tensor w_prev(run.w_prev.p, DType::FP32, {kS, T});
    Tensor residual(in_place ? run.h.p : run.residual.p, DType::BF16, {kHS, T});
    Tensor x(run.x.p, DType::BF16, {kH, T});
    Tensor w = inject ? Tensor(run.w.p, DType::FP32, {kS, T}) : Tensor{};
    WorkspaceArena arena(DeviceSpan{run.workspace.p, run.workspace.bytes});
    Tensor sync = sync_tensor();
    const GatedResidualWeights& weights = inject ? dw.sublayer : dw.mixer;
    switch (form) {
    case Form::Read: ops::gated_residual_read(h, weights, kEps, x, w, arena, sync, stream); break;
    case Form::Combine:
        ops::gated_residual_combine_read(h, y, w_prev, weights, kEps, residual, x, w, arena, sync,
                                         stream);
        break;
    case Form::Expand:
        ops::gated_residual_expand_read(e, weights, kEps, residual, x, w, arena, sync, stream);
        break;
    }
}

Outputs fetch(const Run& run, Form form, bool inject, bool in_place, int T) {
    Outputs out;
    out.x = from_device<std::uint16_t>(run.x, static_cast<std::size_t>(kH) * T);
    if (inject) { out.w = from_device<float>(run.w, static_cast<std::size_t>(kS) * T); }
    if (form != Form::Read) {
        out.residual = from_device<std::uint16_t>(in_place ? run.h : run.residual,
                                                  static_cast<std::size_t>(kHS) * T);
    }
    return out;
}

// Columns the oracle checks: all of a small call, a spread sample of a large one.
std::vector<int> checked_columns(int T) {
    std::vector<int> cols;
    if (T <= 80) {
        for (int t = 0; t < T; ++t) { cols.push_back(t); }
        return cols;
    }
    for (int t : {0, 1, 31, 32, 63, 64, 127, 128, T / 2, T - 2, T - 1}) {
        if (t < T) { cols.push_back(t); }
    }
    for (int k = 0; k < 13; ++k) { cols.push_back(static_cast<int>((static_cast<long>(k) * 7919) % T)); }
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    return cols;
}

struct Worst {
    double x_rel_l2 = 0.0, w_abs = 0.0, residual_ratio = 0.0;
} g_worst;

int verify(const HostWeights& hw, const Inputs& in, Form form, bool inject, const Outputs& out,
           const std::string& label) {
    int failures = 0;
    std::vector<double> got_x, ref_x, got_w, ref_w, got_r, ref_r;
    for (int t : checked_columns(in.T)) {
        const std::vector<double> r = residual_ref(form, in, t);
        std::vector<double> x(kH), w(kS);
        read_ref(hw, inject, r, x.data(), w.data());
        for (int d = 0; d < kH; ++d) {
            got_x.push_back(bf16_to_f32(out.x[static_cast<std::size_t>(t) * kH + d]));
            ref_x.push_back(x[d]);
        }
        if (inject) {
            for (int k = 0; k < kS; ++k) {
                got_w.push_back(out.w[t * kS + k]);
                ref_w.push_back(w[k]);
            }
        }
        if (form == Form::Expand) {
            for (int i = 0; i < kHS; ++i) {
                if (out.residual[static_cast<std::size_t>(t) * kHS + i] !=
                    in.e[static_cast<std::size_t>(t) * kH + i % kH]) {
                    std::cerr << label << ": expanded residual word mismatch at t=" << t
                              << " i=" << i << '\n';
                    ++failures;
                    break;
                }
            }
        } else if (form == Form::Combine) {
            for (int i = 0; i < kHS; ++i) {
                const int s = i / kH, d = i % kH;
                got_r.push_back(bf16_to_f32(out.residual[static_cast<std::size_t>(t) * kHS + i]));
                ref_r.push_back(static_cast<double>(bf16_to_f32(in.h[static_cast<std::size_t>(t) * kHS + i])) +
                                static_cast<double>(in.w_prev[t * kS + s]) *
                                    bf16_to_f32(in.y[static_cast<std::size_t>(t) * kH + d]));
            }
        }
    }
    const ReductionStats xs = compute_reduction_stats(got_x.data(), ref_x.data(),
                                                      static_cast<std::int64_t>(got_x.size()));
    g_worst.x_rel_l2 = std::max(g_worst.x_rel_l2, xs.relative_l2);
    failures += verify_reduction(label + " x", got_x, ref_x, x_criterion());
    if (inject) {
        const PointwiseStats ws = compute_pointwise_stats(got_w.data(), ref_w.data(),
                                                          static_cast<std::int64_t>(got_w.size()),
                                                          w_criterion());
        g_worst.w_abs = std::max(g_worst.w_abs, ws.maximum_absolute_error);
        failures += verify_pointwise(label + " w", got_w, ref_w, w_criterion());
    }
    if (form == Form::Combine) {
        const PointwiseStats rs = compute_pointwise_stats(
            got_r.data(), ref_r.data(), static_cast<std::int64_t>(got_r.size()),
            residual_criterion());
        g_worst.residual_ratio = std::max(g_worst.residual_ratio, rs.maximum_criterion_ratio);
        failures += verify_pointwise(label + " residual", got_r, ref_r, residual_criterion());
    }
    return failures;
}

int run_case(const HostWeights& hw, const DeviceWeights& dw, Form form, bool inject, int T,
             bool in_place, std::uint32_t seed) {
    const std::string label = std::string(form_name(form)) + (inject ? "" : " mixer") +
                              (in_place ? " in-place" : "") + " T=" + std::to_string(T);
    const Inputs in = make_inputs(T, seed);
    Run run         = prepare(in);
    invoke(form, inject, in_place, dw, run, T, nullptr);
    cuda_synchronize();
    const Outputs out = fetch(run, form, inject, in_place, T);
    int failures      = verify(hw, in, form, inject, out, label);

    // Determinism: the same call reproduces every output bit (restore an in-place residual).
    if (in_place) { run.h.copy_from_host(in.h.data(), in.h.size() * 2); }
    invoke(form, inject, in_place, dw, run, T, nullptr);
    cuda_synchronize();
    const Outputs again = fetch(run, form, inject, in_place, T);
    if (again.x != out.x || again.w != out.w || again.residual != out.residual) {
        std::cerr << label << ": repeated call is not bit-identical\n";
        ++failures;
    }
    return failures + check_sync_clear(label);
}

// A captured call replays to the eager result.
int run_graph(const DeviceWeights& dw, int T, std::uint32_t seed) {
    const Inputs in = make_inputs(T, seed);
    Run run         = prepare(in);
    invoke(Form::Combine, true, false, dw, run, T, nullptr);
    cuda_synchronize();
    const Outputs eager = fetch(run, Form::Combine, true, false, T);
    run.x.fill(0);
    run.w.fill(0);
    run.residual.fill(0);

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t exec  = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    invoke(Form::Combine, true, false, dw, run, T, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    // Several replays: the counters must be back at zero for each.
    for (int replay = 0; replay < 3; ++replay) {
        cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
    }
    cuda_synchronize(stream);
    const Outputs replay = fetch(run, Form::Combine, true, false, T);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    if (replay.x != eager.x || replay.w != eager.w || replay.residual != eager.residual) {
        std::cerr << "graph T=" << T << ": replay differs from the eager call\n";
        return 1;
    }
    return check_sync_clear("graph T=" + std::to_string(T));
}

int run_combine_only(int T, bool in_place, std::uint32_t seed) {
    const Inputs in = make_inputs(T, seed);
    Run run         = prepare(in);
    Tensor h(run.h.p, DType::BF16, {kHS, T});
    Tensor y(run.y.p, DType::BF16, {kH, T});
    Tensor w_prev(run.w_prev.p, DType::FP32, {kS, T});
    Tensor out(in_place ? run.h.p : run.residual.p, DType::BF16, {kHS, T});
    ops::gated_residual_combine(h, y, w_prev, out, nullptr);
    cuda_synchronize();
    const auto got_words =
        from_device<std::uint16_t>(in_place ? run.h : run.residual, static_cast<std::size_t>(kHS) * T);
    std::vector<double> got(got_words.size()), ref(got_words.size());
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < kHS; ++i) {
            const std::size_t k = static_cast<std::size_t>(t) * kHS + i;
            got[k]              = bf16_to_f32(got_words[k]);
            ref[k] = static_cast<double>(bf16_to_f32(in.h[k])) +
                     static_cast<double>(in.w_prev[t * kS + i / kH]) *
                         bf16_to_f32(in.y[static_cast<std::size_t>(t) * kH + i % kH]);
        }
    }
    return verify_pointwise("combine T=" + std::to_string(T) + (in_place ? " in-place" : ""), got,
                            ref, residual_criterion());
}

template <class F>
int expect_reject(const char* label, F&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "expected rejection: " << label << '\n';
    return 1;
}

int run_rejects(const DeviceWeights& dw) {
    const int T     = 4;
    const Inputs in = make_inputs(T, 99U);
    Run run         = prepare(in);
    Tensor h(run.h.p, DType::BF16, {kHS, T});
    Tensor x(run.x.p, DType::BF16, {kH, T});
    Tensor w(run.w.p, DType::FP32, {kS, T});
    Tensor none{};
    WorkspaceArena arena(DeviceSpan{run.workspace.p, run.workspace.bytes});
    Tensor sync = sync_tensor();
    int failures = 0;
    failures += expect_reject("mixer form with w", [&] {
        ops::gated_residual_read(h, dw.mixer, kEps, x, w, arena, sync, nullptr);
    });
    failures += expect_reject("sublayer form without w", [&] {
        ops::gated_residual_read(h, dw.sublayer, kEps, x, none, arena, sync, nullptr);
    });
    failures += expect_reject("x aliasing h", [&] {
        Tensor bad(run.h.p, DType::BF16, {kH, T});
        ops::gated_residual_read(h, dw.sublayer, kEps, bad, w, arena, sync, nullptr);
    });
    failures += expect_reject("partially overlapping residual_out", [&] {
        Tensor y(run.y.p, DType::BF16, {kH, T});
        Tensor wp(run.w_prev.p, DType::FP32, {kS, T});
        Tensor shifted(static_cast<std::uint8_t*>(run.h.p) + 16, DType::BF16, {kHS, T});
        ops::gated_residual_combine(h, y, wp, shifted, nullptr);
    });
    failures += expect_reject("short sync", [&] {
        Tensor bad(g_sync->p, DType::I32, {kGatedResidualSyncInts - 1});
        ops::gated_residual_read(h, dw.sublayer, kEps, x, w, arena, bad, nullptr);
    });
    failures += expect_reject("non-W8 down", [&] {
        GatedResidualWeights bad = dw.sublayer;
        bad.down.qtype           = QType::Q4G64_F16S;
        ops::gated_residual_read(h, bad, kEps, x, w, arena, sync, nullptr);
    });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const HostWeights hw   = make_weights(1234U);
    const DeviceWeights dw = upload(hw);
    DeviceBuffer sync(static_cast<std::size_t>(kGatedResidualSyncInts) * 4);
    sync.fill(0);
    g_sync       = &sync;
    int failures = 0;
    std::uint32_t seed     = 100U;

    // Decode/verify extents (1..8 lanes x up to 4 columns), the split route's bound at 32 and
    // the full route's K splits (32, 16, 8, 4 slices, then fused from T = 2049).
    for (const int T : {1, 2, 3, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257, 520}) {
        failures += run_case(hw, dw, Form::Combine, true, T, false, seed++);
    }
    for (const int T : {1, 4, 32, 33}) {
        failures += run_case(hw, dw, Form::Read, true, T, false, seed++);
        failures += run_case(hw, dw, Form::Expand, true, T, false, seed++);
        failures += run_case(hw, dw, Form::Combine, false, T, false, seed++);
        failures += run_case(hw, dw, Form::Combine, true, T, true, seed++);
    }
    // Prefill extents, sampled columns.
    for (const int T : {200, 1029, 2049, 4096, 4127}) {
        failures += run_case(hw, dw, Form::Combine, true, T, true, seed++);
    }
    failures += run_case(hw, dw, Form::Expand, true, 777, false, seed++);
    failures += run_case(hw, dw, Form::Combine, false, 2048, false, seed++);
    failures += run_graph(dw, 8, seed++);
    failures += run_graph(dw, 100, seed++);
    failures += run_graph(dw, 512, seed++);
    for (const int T : {1, 37}) {
        failures += run_combine_only(T, false, seed++);
        failures += run_combine_only(T, true, seed++);
    }
    failures += run_rejects(dw);

    std::cout << "worst: x rel_l2=" << g_worst.x_rel_l2 << " (limit " << x_criterion().relative_l2
              << "), w abs=" << g_worst.w_abs << " (limit " << w_criterion().absolute
              << "), residual ratio=" << g_worst.residual_ratio << '\n';
    std::cout << (failures ? "FAIL" : "OK") << " gated_residual\n";
    return failures ? 1 : 0;
}
