#include "ninfer/ops/short_conv.h"
#include "ops/op_tester.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// y is one BF16 rounding (relative bound 2^-8) of an FP32 five-term sum.
constexpr PointwiseCriterion conv_bf16_criterion() { return {2.0e-5, 3.95e-3}; }

// Residual update of BF16(y): the final BF16 rounding plus, where FP32 and FP64 y straddle a BF16
// rounding boundary, one BF16 step of y.
constexpr ReductionCriterion conv_residual_criterion() {
    return {/*relative_l2*/ 2.5e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 8.0e-3};
}

double bf16_round(double v) { return bf16_to_f32(f32_to_bf16(static_cast<float>(v))); }

struct Problem {
    bool dynamic   = false;
    std::int32_t C = 0;
    std::int32_t H = 0; // dynamic heads
    std::vector<float> weight;      // static: [C][4] native (oldest first); dynamic: [4][C] lag-major
    std::vector<float> taps_matrix; // dynamic: [tokens][x_rows] fused matrix, rows C..C+4H
};

// Reference over one sequence. x_cols[t] points at column t (C values). taps(t, k) gives the
// per-token delta. Returns y in FP64 and updates `state` (oldest first, [3][C]).
template <class XAt, class TapAt>
std::vector<double> oracle(const Problem& p, std::int32_t T, XAt x_at, TapAt tap_at,
                           std::vector<float>& state) {
    std::vector<double> y(static_cast<std::size_t>(p.C) * T);
    const std::int32_t P = p.dynamic ? p.C / p.H : 1;
    for (std::int32_t c = 0; c < p.C; ++c) {
        double u[3] = {state[c], state[p.C + c], state[2 * p.C + c]};
        for (std::int32_t t = 0; t < T; ++t) {
            const double xv = x_at(t, c);
            double acc      = 0.0;
            if (p.dynamic) {
                const double win[4] = {xv, u[2], u[1], u[0]};
                for (int l = 0; l < 4; ++l) {
                    const double tap = static_cast<double>(p.weight[l * p.C + c]) + tap_at(t, 4 * (c / P) + l);
                    acc += tap * win[l];
                }
                y[static_cast<std::size_t>(t) * p.C + c] = (acc + xv) / 3.0;
            } else {
                const double win[4] = {u[0], u[1], u[2], xv};
                for (int j = 0; j < 4; ++j) { acc += static_cast<double>(p.weight[static_cast<std::size_t>(c) * 4 + j]) * win[j]; }
                y[static_cast<std::size_t>(t) * p.C + c] = (acc + xv) / std::sqrt(5.0);
            }
            u[0] = u[1];
            u[1] = u[2];
            u[2] = xv;
        }
        for (int j = 0; j < 3; ++j) { state[j * p.C + c] = static_cast<float>(u[j]); }
    }
    return y;
}

std::vector<std::uint16_t> to_bits(const std::vector<float>& v) {
    std::vector<std::uint16_t> b(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16(v[i]);
    return b;
}

std::vector<float> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

// --- sequence forms -------------------------------------------------------------------------

enum class Epilogue { None, Addend, ResidualAddend };

struct SequenceCase {
    bool dynamic;
    std::int32_t C;
    std::int32_t T;
    std::int32_t x_rows; // rows of the matrix x is a view of (>= C; dynamic: >= C + 4H)
    Epilogue epilogue;
    bool alias_state;
    std::vector<std::int32_t> chunks; // chunk lengths summing to T (empty: one call)
};

int run_sequence(const SequenceCase& sc, std::uint32_t seed) {
    std::string label = std::string(sc.dynamic ? "dynamic" : "static") +
                        " C=" + std::to_string(sc.C) + " T=" + std::to_string(sc.T) +
                        " rows=" + std::to_string(sc.x_rows) +
                        (sc.epilogue == Epilogue::None ? ""
                         : sc.epilogue == Epilogue::Addend ? " addend" : " residual+addend") +
                        (sc.alias_state ? " alias" : "") +
                        (sc.chunks.empty() ? "" : " chunks=" + std::to_string(sc.chunks.size()));
    Problem p;
    p.dynamic = sc.dynamic;
    p.C       = sc.C;
    p.H       = sc.dynamic ? 8 : 0;
    p.weight  = random_bf16(static_cast<std::size_t>(4) * sc.C, seed, -1.0F, 1.0F);
    // The fused matrix: x occupies rows [0,C); dynamic taps occupy rows [C,C+4H).
    std::vector<float> matrix = random_bf16(static_cast<std::size_t>(sc.x_rows) * sc.T, seed + 1, -4.0F, 4.0F);
    if (sc.dynamic) {
        for (std::int32_t t = 0; t < sc.T; ++t) {
            for (int k = 0; k < 4 * p.H; ++k) {
                float& v = matrix[static_cast<std::size_t>(t) * sc.x_rows + sc.C + k];
                v        = bf16_to_f32(f32_to_bf16(v * 0.125F));
            }
        }
    }
    std::vector<float> state0 = random_bf16(static_cast<std::size_t>(3) * sc.C, seed + 2, -4.0F, 4.0F);
    const std::size_t plane   = static_cast<std::size_t>(sc.C) * sc.T;
    std::vector<float> residual = random_bf16(plane, seed + 3, -8.0F, 8.0F);
    std::vector<float> addend   = random_bf16(plane, seed + 4, -8.0F, 8.0F);

    std::vector<float> ref_state = state0;
    const auto x_at   = [&](std::int32_t t, std::int32_t c) {
        return static_cast<double>(matrix[static_cast<std::size_t>(t) * sc.x_rows + c]);
    };
    const auto tap_at = [&](std::int32_t t, std::int32_t k) {
        return static_cast<double>(matrix[static_cast<std::size_t>(t) * sc.x_rows + sc.C + k]);
    };
    const std::vector<double> y = oracle(p, sc.T, x_at, tap_at, ref_state);
    std::vector<double> ref(plane);
    for (std::size_t i = 0; i < plane; ++i) {
        switch (sc.epilogue) {
        case Epilogue::None: ref[i] = y[i]; break;
        case Epilogue::Addend: ref[i] = static_cast<double>(addend[i]) + bf16_round(y[i]); break;
        case Epilogue::ResidualAddend:
            ref[i] = static_cast<double>(residual[i]) + addend[i] + bf16_round(y[i]);
            break;
        }
    }

    DeviceBuffer d_matrix   = to_device_bf16(matrix);
    DeviceBuffer d_weight   = to_device_bf16(p.weight);
    DeviceBuffer d_residual = to_device_bf16(residual);
    DeviceBuffer d_addend   = to_device_bf16(addend);
    DeviceBuffer d_state_a  = to_device_bf16(state0);
    DeviceBuffer d_state_b(static_cast<std::size_t>(3) * sc.C * 2);
    GuardedDeviceBuffer d_out(plane * 2);
    d_out.fill(0xff);

    const std::vector<std::int32_t> chunks = sc.chunks.empty() ? std::vector<std::int32_t>{sc.T} : sc.chunks;
    Tensor weight = sc.dynamic ? Tensor(d_weight.p, DType::BF16, {sc.C, 4})
                               : Tensor(d_weight.p, DType::BF16, {4, sc.C});
    void* state_cur = d_state_a.p;
    void* state_nxt = sc.alias_state ? d_state_a.p : d_state_b.p;
    std::int32_t t0 = 0;
    for (const std::int32_t len : chunks) {
        Tensor full(d_matrix.p, DType::BF16, {sc.x_rows, sc.T});
        Tensor cols = full.slice(1, t0, len);
        Tensor x    = cols.slice(0, 0, sc.C);
        Tensor taps = sc.dynamic ? cols.slice(0, sc.C, 4 * p.H) : Tensor();
        Tensor out(static_cast<std::uint16_t*>(d_out.data()) + static_cast<std::size_t>(t0) * sc.C,
                   DType::BF16, {sc.C, len});
        Tensor s_in(state_cur, DType::BF16, {sc.C, 3});
        Tensor s_out(state_nxt, DType::BF16, {sc.C, 3});
        if (sc.dynamic) {
            ops::dynamic_short_conv(x, taps, weight, s_in, s_out, out, nullptr);
        } else {
            Tensor res, add;
            if (sc.epilogue != Epilogue::None) {
                add = Tensor(static_cast<std::uint16_t*>(d_addend.p) + static_cast<std::size_t>(t0) * sc.C,
                             DType::BF16, {sc.C, len});
            }
            if (sc.epilogue == Epilogue::ResidualAddend) {
                res = Tensor(static_cast<std::uint16_t*>(d_residual.p) + static_cast<std::size_t>(t0) * sc.C,
                             DType::BF16, {sc.C, len});
            }
            if (sc.epilogue == Epilogue::None) { add.data = nullptr; }
            if (sc.epilogue != Epilogue::ResidualAddend) { res.data = nullptr; }
            ops::short_conv(x, weight, s_in, s_out, res, add, out, nullptr);
        }
        if (!sc.alias_state) { std::swap(state_cur, state_nxt); }
        t0 += len;
    }
    cuda_synchronize();

    int failures = 0;
    const std::vector<double> got = from_device_bf16(d_out.data(), plane);
    if (sc.epilogue == Epilogue::None) {
        failures += verify_pointwise(label, got, ref, conv_bf16_criterion());
    } else {
        failures += verify_reduction(label, got, ref, conv_residual_criterion());
    }
    failures += d_out.verify_guards(label + " out");
    failures += verify_exact((label + " state").c_str(),
                             from_device<std::uint16_t>(state_cur, ref_state.size()),
                             to_bits(ref_state));
    return failures;
}

// Call invariance: every token's output bits (and the carried state) are independent of the call
// width, the chunk boundaries, the token's column inside a call, and the form (sequence or
// snapshot row). Every call is compared bit-for-bit with one single sequence call over all tokens.
int run_call_invariance(bool dynamic, std::int32_t C, bool epilogue, std::uint32_t seed) {
    const std::string label = std::string(dynamic ? "dynamic" : "static") + " invariance C=" +
                              std::to_string(C) + (epilogue ? " residual+addend" : "");
    constexpr std::int32_t T = 4700;
    const std::int32_t H     = 8;
    const std::int32_t rows  = dynamic ? C + 4 * H : C + 6;
    std::vector<float> matrix = random_bf16(static_cast<std::size_t>(rows) * T, seed, -4.0F, 4.0F);
    if (dynamic) {
        for (std::int32_t t = 0; t < T; ++t) {
            for (int k = 0; k < 4 * H; ++k) {
                float& v = matrix[static_cast<std::size_t>(t) * rows + C + k];
                v        = bf16_to_f32(f32_to_bf16(v * 0.125F));
            }
        }
    }
    const std::size_t plane = static_cast<std::size_t>(C) * T;
    DeviceBuffer d_matrix   = to_device_bf16(matrix);
    DeviceBuffer d_w        = to_device_bf16(random_bf16(static_cast<std::size_t>(4) * C, seed + 1, -1.0F, 1.0F));
    DeviceBuffer d_res      = to_device_bf16(random_bf16(plane, seed + 3, -8.0F, 8.0F));
    DeviceBuffer d_add      = to_device_bf16(random_bf16(plane, seed + 4, -8.0F, 8.0F));
    const std::vector<float> s0 = random_bf16(static_cast<std::size_t>(3) * C, seed + 2, -4.0F, 4.0F);
    const Tensor weight = dynamic ? Tensor(d_w.p, DType::BF16, {C, 4}) : Tensor(d_w.p, DType::BF16, {4, C});
    const Tensor full(d_matrix.p, DType::BF16, {rows, T});

    // One sequence call over [t0, t0+len) writing out columns [t0, t0+len).
    const auto call = [&](std::int32_t t0, std::int32_t len, void* state, void* out_base) {
        Tensor cols = full.slice(1, t0, len);
        Tensor x    = cols.slice(0, 0, C);
        Tensor out(static_cast<std::uint16_t*>(out_base) + static_cast<std::size_t>(t0) * C, DType::BF16, {C, len});
        Tensor st(state, DType::BF16, {C, 3});
        if (dynamic) {
            ops::dynamic_short_conv(x, cols.slice(0, C, 4 * H), weight, st, st, out, nullptr);
        } else {
            Tensor res, add;
            res.data = add.data = nullptr;
            if (epilogue) {
                res = Tensor(static_cast<std::uint16_t*>(d_res.p) + static_cast<std::size_t>(t0) * C, DType::BF16, {C, len});
                add = Tensor(static_cast<std::uint16_t*>(d_add.p) + static_cast<std::size_t>(t0) * C, DType::BF16, {C, len});
            }
            ops::short_conv(x, weight, st, st, res, add, out, nullptr);
        }
    };

    DeviceBuffer ref_state = to_device_bf16(s0);
    DeviceBuffer ref_out(plane * 2);
    call(0, T, ref_state.p, ref_out.p);
    cuda_synchronize();
    const std::vector<std::uint16_t> want     = from_device<std::uint16_t>(ref_out, plane);
    const std::vector<std::uint16_t> want_end = from_device<std::uint16_t>(ref_state, s0.size());

    int failures = 0;
    for (const std::int32_t width : {1, 2, 63, 64, 65, 513, 4096}) {
        for (const std::int32_t offset : {0, 5, 1000}) {
            DeviceBuffer state = to_device_bf16(s0);
            DeviceBuffer out(plane * 2);
            std::int32_t t0 = 0;
            if (offset > 0) {
                call(0, offset, state.p, out.p);
                t0 = offset;
            }
            for (; t0 < T; t0 += width) { call(t0, std::min(width, T - t0), state.p, out.p); }
            cuda_synchronize();
            const std::string what = label + " width=" + std::to_string(width) + " offset=" + std::to_string(offset);
            failures += verify_exact(what.c_str(), from_device<std::uint16_t>(out, plane), want);
            failures += verify_exact((what + " state").c_str(), from_device<std::uint16_t>(state, s0.size()), want_end);
        }
    }

    // Snapshot rows: row b covers tokens [start + b*W, start + (b+1)*W) and starts from the state
    // the sequence held before them (the three preceding inputs, or s0 near the start).
    const std::vector<std::uint16_t> s0_bits = to_bits(s0);
    const std::vector<std::uint16_t> m_bits  = to_bits(matrix);
    const auto window_before = [&](std::int32_t t, std::vector<std::uint16_t>& dst, std::size_t at) {
        for (int j = 0; j < 3; ++j) {
            const std::int32_t src = t - 3 + j;
            for (std::int32_t c = 0; c < C; ++c) {
                dst[at + static_cast<std::size_t>(j) * C + c] =
                    src >= 0 ? m_bits[static_cast<std::size_t>(src) * rows + c] : s0_bits[static_cast<std::size_t>(3 + src) * C + c];
            }
        }
    };
    struct Placement { std::int32_t W, B, start; };
    for (const Placement pl : {Placement{1, 1, 0}, Placement{1, 8, 2}, Placement{2, 3, 777},
                               Placement{8, 8, 4031}, Placement{16, 2, 1}, Placement{16, 8, 4572}}) {
        const std::size_t slot  = static_cast<std::size_t>(3) * C;
        const std::int32_t slots = pl.B + pl.B * pl.W;
        std::vector<std::uint16_t> states(slot * slots, 0);
        std::vector<std::int32_t> initial(pl.B), base(pl.B);
        for (std::int32_t b = 0; b < pl.B; ++b) {
            initial[b] = b;
            base[b]    = pl.B + b * pl.W;
            window_before(pl.start + b * pl.W, states, slot * b);
        }
        std::vector<std::uint16_t> want_states = states;
        for (std::int32_t b = 0; b < pl.B; ++b) {
            for (std::int32_t col = 0; col < pl.W; ++col) {
                window_before(pl.start + b * pl.W + col + 1, want_states, slot * (base[b] + col));
            }
        }
        DeviceBuffer d_states  = to_device(states);
        DeviceBuffer d_initial = to_device_i32(initial);
        DeviceBuffer d_base    = to_device_i32(base);
        const std::int32_t cols = pl.W * pl.B;
        DeviceBuffer d_out(static_cast<std::size_t>(C) * cols * 2);
        Tensor view = full.slice(1, pl.start, cols);
        Tensor x    = view.slice(0, 0, C);
        x.ne[1] = pl.W; x.ne[2] = pl.B; x.nb[2] = x.nb[1] * pl.W;
        Tensor states_t(d_states.p, DType::BF16, {C, 3, slots});
        Tensor none;
        none.data = nullptr;
        Tensor initial_t(d_initial.p, DType::I32, {pl.B});
        Tensor base_t(d_base.p, DType::I32, {pl.B});
        Tensor out(d_out.p, DType::BF16, {C, pl.W, pl.B});
        if (dynamic) {
            Tensor taps = view.slice(0, C, 4 * H);
            taps.ne[1] = pl.W; taps.ne[2] = pl.B; taps.nb[2] = taps.nb[1] * pl.W;
            const ops::ShortConvSnapshotStream one{
                .x = x, .weight = weight, .taps = taps, .states = states_t, .out = out};
            ops::dynamic_short_conv_snapshot({&one, 1}, none, initial_t, base_t, nullptr);
        } else {
            Tensor res = none, add = none;
            if (epilogue) {
                res = Tensor(static_cast<std::uint16_t*>(d_res.p) + static_cast<std::size_t>(pl.start) * C, DType::BF16, {C, pl.W, pl.B});
                add = Tensor(static_cast<std::uint16_t*>(d_add.p) + static_cast<std::size_t>(pl.start) * C, DType::BF16, {C, pl.W, pl.B});
            }
            const ops::ShortConvSnapshotStream one{.x        = x,
                                                   .weight   = weight,
                                                   .states   = states_t,
                                                   .residual = res,
                                                   .addend   = add,
                                                   .out      = out};
            ops::short_conv_snapshot({&one, 1}, none, initial_t, base_t, nullptr);
        }
        cuda_synchronize();
        const std::string what = label + " snapshot W=" + std::to_string(pl.W) + " B=" +
                                 std::to_string(pl.B) + " start=" + std::to_string(pl.start);
        const std::vector<std::uint16_t> want_cols(want.begin() + static_cast<std::ptrdiff_t>(pl.start) * C,
                                                   want.begin() + static_cast<std::ptrdiff_t>(pl.start + cols) * C);
        failures += verify_exact(what.c_str(), from_device<std::uint16_t>(d_out, want_cols.size()), want_cols);
        failures += verify_exact((what + " states").c_str(), from_device<std::uint16_t>(d_states, want_states.size()), want_states);
    }
    std::cout << "    " << label << ": " << (failures ? "FAIL" : "bit-identical") << " across widths {1,2,63,64,65,513,4096}, offsets and snapshot rows\n";
    return failures;
}

// --- snapshot forms -------------------------------------------------------------------------

struct SnapshotCase {
    bool dynamic;
    std::int32_t C;
    std::int32_t W;
    std::int32_t B;
    bool masked;
    bool epilogue;
    bool paired = false; // a second stream with its own weights, states and out in the same call
};

int run_snapshot(const SnapshotCase& sc, std::uint32_t seed) {
    const std::string label = std::string(sc.dynamic ? "dynamic" : "static") + " snapshot C=" +
                              std::to_string(sc.C) + " W=" + std::to_string(sc.W) + " B=" +
                              std::to_string(sc.B) + (sc.masked ? " masked" : "") +
                              (sc.epilogue ? " residual+addend" : "");
    const std::int32_t H     = 8;
    const std::int32_t rows  = sc.dynamic ? sc.C + 4 * H : sc.C + 6; // x is a column view
    const std::int32_t cols  = sc.W * sc.B;
    const std::size_t plane  = static_cast<std::size_t>(sc.C) * cols;
    std::vector<float> matrix = random_bf16(static_cast<std::size_t>(rows) * cols, seed, -4.0F, 4.0F);
    if (sc.dynamic) {
        for (std::int32_t t = 0; t < cols; ++t) {
            for (int k = 0; k < 4 * H; ++k) {
                float& v = matrix[static_cast<std::size_t>(t) * rows + sc.C + k];
                v        = bf16_to_f32(f32_to_bf16(v * 0.125F));
            }
        }
    }
    Problem p;
    p.dynamic = sc.dynamic;
    p.C       = sc.C;
    p.H       = H;
    p.weight  = random_bf16(static_cast<std::size_t>(4) * sc.C, seed + 1, -1.0F, 1.0F);
    std::vector<float> residual = random_bf16(plane, seed + 3, -8.0F, 8.0F);
    std::vector<float> addend   = random_bf16(plane, seed + 4, -8.0F, 8.0F);

    // Slot plan: row b's initial window lives in slot 2*B*W + b (outside every reservation) except
    // row 0, whose initial slot is the first slot of its own reservation.
    const std::int32_t slots = 2 * sc.B * sc.W + sc.B;
    std::vector<float> states = random_bf16(static_cast<std::size_t>(3) * sc.C * slots, seed + 5, -4.0F, 4.0F);
    std::vector<std::int32_t> initial(sc.B), base(sc.B), valid(sc.B);
    for (std::int32_t b = 0; b < sc.B; ++b) {
        base[b]    = 2 * b * sc.W; // gaps between reservations stay untouched
        initial[b] = b == 0 ? base[0] : 2 * sc.B * sc.W + b;
        valid[b]   = sc.masked ? 1 + (b * 5 + 3) % sc.W : sc.W;
    }

    std::vector<float> expected_states = states;
    std::vector<double> ref(plane, 0.0);
    const std::size_t slot_elems = static_cast<std::size_t>(3) * sc.C;
    for (std::int32_t b = 0; b < sc.B; ++b) {
        std::vector<float> window(states.begin() + initial[b] * slot_elems,
                                  states.begin() + (initial[b] + 1) * slot_elems);
        for (std::int32_t col = 0; col < valid[b]; ++col) {
            const std::int32_t token = b * sc.W + col;
            const auto x_at   = [&](std::int32_t, std::int32_t c) {
                return static_cast<double>(matrix[static_cast<std::size_t>(token) * rows + c]);
            };
            const auto tap_at = [&](std::int32_t, std::int32_t k) {
                return static_cast<double>(matrix[static_cast<std::size_t>(token) * rows + sc.C + k]);
            };
            const std::vector<double> y = oracle(p, 1, x_at, tap_at, window);
            for (std::int32_t c = 0; c < sc.C; ++c) {
                const std::size_t i = static_cast<std::size_t>(token) * sc.C + c;
                ref[i] = sc.epilogue ? static_cast<double>(residual[i]) + addend[i] + bf16_round(y[c]) : y[c];
            }
            std::copy(window.begin(), window.end(), expected_states.begin() + (base[b] + col) * slot_elems);
        }
    }

    DeviceBuffer d_matrix   = to_device_bf16(matrix);
    DeviceBuffer d_weight   = to_device_bf16(p.weight);
    DeviceBuffer d_residual = to_device_bf16(residual);
    DeviceBuffer d_addend   = to_device_bf16(addend);
    DeviceBuffer d_states   = to_device_bf16(states);
    DeviceBuffer d_initial  = to_device_i32(initial);
    DeviceBuffer d_base     = to_device_i32(base);
    DeviceBuffer d_valid    = to_device_i32(valid);
    GuardedDeviceBuffer d_out(plane * 2);
    d_out.fill(0xff);

    Tensor full = Tensor(d_matrix.p, DType::BF16, {rows, sc.W, sc.B});
    Tensor x    = full.slice(0, 0, sc.C);
    Tensor weight = sc.dynamic ? Tensor(d_weight.p, DType::BF16, {sc.C, 4})
                               : Tensor(d_weight.p, DType::BF16, {4, sc.C});
    Tensor states_t(d_states.p, DType::BF16, {sc.C, 3, slots});
    Tensor valid_t = sc.masked ? Tensor(d_valid.p, DType::I32, {sc.B}) : Tensor();
    if (!sc.masked) { valid_t.data = nullptr; }
    Tensor initial_t(d_initial.p, DType::I32, {sc.B});
    Tensor base_t(d_base.p, DType::I32, {sc.B});
    Tensor out(d_out.data(), DType::BF16, {sc.C, sc.W, sc.B});
    const Tensor taps = sc.dynamic ? full.slice(0, sc.C, 4 * H) : Tensor();
    Tensor res, add;
    if (sc.epilogue) {
        res = Tensor(d_residual.p, DType::BF16, {sc.C, sc.W, sc.B});
        add = Tensor(d_addend.p, DType::BF16, {sc.C, sc.W, sc.B});
    }
    const auto snapshot = [&](std::span<const ops::ShortConvSnapshotStream> streams) {
        if (sc.dynamic) {
            ops::dynamic_short_conv_snapshot(streams, valid_t, initial_t, base_t, nullptr);
        } else {
            ops::short_conv_snapshot(streams, valid_t, initial_t, base_t, nullptr);
        }
    };
    // The paired stream: its own weights, states and out over the same x, taps and epilogue.
    const std::vector<float> weight2 =
        random_bf16(static_cast<std::size_t>(4) * sc.C, seed + 11, -1.0F, 1.0F);
    DeviceBuffer d_weight2 = to_device_bf16(weight2);
    DeviceBuffer d_states2 = to_device_bf16(states);
    DeviceBuffer d_out2(plane * 2);
    Tensor weight2_t = weight;
    weight2_t.data   = d_weight2.p;
    const ops::ShortConvSnapshotStream first{.x        = x,
                                             .weight   = weight,
                                             .taps     = taps,
                                             .states   = states_t,
                                             .residual = res,
                                             .addend   = add,
                                             .out      = out};
    ops::ShortConvSnapshotStream second = first;
    second.weight                       = weight2_t;
    second.states                       = Tensor(d_states2.p, DType::BF16, {sc.C, 3, slots});
    second.out                          = Tensor(d_out2.p, DType::BF16, {sc.C, sc.W, sc.B});
    const std::array<ops::ShortConvSnapshotStream, 2> pair{first, second};
    snapshot(std::span<const ops::ShortConvSnapshotStream>(pair.data(), sc.paired ? 2 : 1));
    cuda_synchronize();

    int failures                  = 0;
    const std::vector<double> got = from_device_bf16(d_out.data(), plane);
    // Invalid-tail columns are exact zero.
    std::vector<double> got_valid, ref_valid;
    for (std::int32_t b = 0; b < sc.B; ++b) {
        for (std::int32_t col = 0; col < sc.W; ++col) {
            for (std::int32_t c = 0; c < sc.C; ++c) {
                const std::size_t i = (static_cast<std::size_t>(b) * sc.W + col) * sc.C + c;
                if (col < valid[b]) {
                    got_valid.push_back(got[i]);
                    ref_valid.push_back(ref[i]);
                } else if (std::signbit(got[i]) || got[i] != 0.0) {
                    std::cerr << label << ": invalid-tail column not zero\n";
                    return failures + 1;
                }
            }
        }
    }
    if (sc.epilogue) {
        failures += verify_reduction(label, got_valid, ref_valid, conv_residual_criterion());
    } else {
        failures += verify_pointwise(label, got_valid, ref_valid, conv_bf16_criterion());
    }
    failures += d_out.verify_guards(label + " out");
    failures += verify_exact((label + " states").c_str(),
                             from_device<std::uint16_t>(d_states, expected_states.size()),
                             to_bits(expected_states));
    if (sc.paired) {
        // The paired stream reproduces its own single-stream call bit for bit.
        DeviceBuffer d_states3 = to_device_bf16(states);
        DeviceBuffer d_out3(plane * 2);
        ops::ShortConvSnapshotStream alone = second;
        alone.states                       = Tensor(d_states3.p, DType::BF16, {sc.C, 3, slots});
        alone.out                          = Tensor(d_out3.p, DType::BF16, {sc.C, sc.W, sc.B});
        snapshot({&alone, 1});
        cuda_synchronize();
        failures +=
            verify_exact((label + " paired out").c_str(), from_device<std::uint16_t>(d_out2, plane),
                         from_device<std::uint16_t>(d_out3, plane));
        failures += verify_exact((label + " paired states").c_str(),
                                 from_device<std::uint16_t>(d_states2, states.size()),
                                 from_device<std::uint16_t>(d_states3, states.size()));
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 9100U;
    // Static: hidden-stream convs (C=2304, contiguous, residual epilogue on the MLP conv) and local
    // K/V convs (C=1024 column views of a wider projection output).
    for (const std::int32_t T : {1, 2, 3, 8, 16, 17, 64, 513, 4096}) {
        failures += run_sequence({false, 2304, T, 2304, Epilogue::None, false, {}}, seed++);
        failures += run_sequence({false, 2304, T, 2304, Epilogue::ResidualAddend, T % 2 == 1, {}}, seed++);
        failures += run_sequence({false, 1024, T, 1024 + 6168, Epilogue::None, false, {}}, seed++);
        failures += run_sequence({true, 1024, T, 1024 + 32, Epilogue::None, T % 2 == 0, {}}, seed++);
    }
    failures += run_sequence({false, 2304, 8, 2304, Epilogue::Addend, false, {}}, seed++);
    failures += run_sequence({false, 2304, 513, 2304, Epilogue::Addend, true, {100, 1, 2, 410}}, seed++);
    failures += run_sequence({true, 1024, 513, 1056, Epilogue::None, true, {1, 255, 257}}, seed++);
    failures += run_call_invariance(false, 2304, true, seed++);
    failures += run_call_invariance(false, 1024, false, seed++);
    failures += run_call_invariance(true, 1024, false, seed++);
    // Snapshot: batched decode (W=1) and speculative verify (W up to 8, masked tails).
    for (const bool dynamic : {false, true}) {
        const std::int32_t C = dynamic ? 1024 : 2304;
        failures += run_snapshot({dynamic, C, 1, 1, false, false}, seed++);
        failures += run_snapshot({dynamic, C, 1, 8, false, !dynamic}, seed++);
        failures += run_snapshot({dynamic, C, 8, 3, true, false}, seed++);
        failures += run_snapshot({dynamic, C, 8, 8, true, !dynamic}, seed++);
        failures += run_snapshot({dynamic, C, 16, 2, false, false}, seed++);
    }
    failures += run_snapshot({false, 1024, 4, 5, true, false}, seed++);
    // Paired key/value streams of one visit: local (static) and global (dynamic) layers.
    for (const std::int32_t B : {1, 3}) {
        failures += run_snapshot({false, 1024, 1, B, false, false, true}, seed++);
        failures += run_snapshot({true, 1024, 1, B, false, false, true}, seed++);
    }
    failures += run_snapshot({false, 2304, 8, 3, true, true, true}, seed++);
    std::cout << (failures ? "FAIL" : "OK") << " short_conv\n";
    return failures ? 1 : 0;
}
