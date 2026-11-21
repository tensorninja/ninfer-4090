#include "ninfer/ops/relative_attention.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <span>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

namespace {
using Bits = uint16_t;
using Row  = std::array<double, 128>;
enum class Profile { Ring, Bf16, I8, R8, R4, E8 };

float bf(float x) { return bf16_to_f32(f32_to_bf16(x)); }

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

uint32_t hash(uint32_t i) {
    i ^= i >> 16;
    i *= 0x21f0aaadu;
    i ^= i >> 15;
    i *= 0x735a2d97u;
    return i ^ (i >> 15);
}

std::vector<Bits> values(size_t n, int seed, float amp) {
    std::vector<Bits> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = f32_to_bf16((int(hash(i + seed) % 129) - 64) * (amp / 64));
    return v;
}

struct Plane {
    std::vector<uint8_t> bytes;
    DeviceBuffer gpu;
    Tensor view;

    Plane(DType type, std::initializer_list<int> dims)
        : bytes(Tensor(nullptr, type, dims).bytes()), gpu(bytes.size()), view(gpu.p, type, dims) {}

    void upload() { gpu.copy_from_host(bytes.data(), bytes.size()); }

    std::vector<uint8_t> fetch() const {
        std::vector<uint8_t> out(bytes.size());
        gpu.copy_to_host(out.data(), out.size());
        return out;
    }
};

struct Codec {
    bool local, quant, rot, pk, pv, e8;
    int kd, vd;

    explicit Codec(Profile mode)
        : local(mode == Profile::Ring), quant(mode >= Profile::I8), rot(mode >= Profile::R8),
          pk(mode == Profile::R4), pv(rot), e8(mode == Profile::E8), kd(e8   ? 32
                                                                        : pk ? 64
                                                                             : 128),
          vd(pv ? 64 : 128) {}

    DType kt() const { return pk || e8 ? DType::U8 : quant ? DType::I8 : DType::BF16; }

    DType vt() const { return pv ? DType::U8 : quant ? DType::I8 : DType::BF16; }

    size_t kbytes() const { return size_t(kd) * (quant ? 1 : 2); }

    size_t vbytes() const { return size_t(vd) * (quant ? 1 : 2); }

    // Independent decode of one stored row to its logical value. Natural-order H64 is self-inverse.
    void decode(bool key, const uint8_t* p, const uint8_t* scales, Row& x) const {
        static constexpr float rad[] = {0,       .0992f,  .125f, .1575f, .1984f, .25f,
                                        .315f,   .3969f,  .5f,   .63f,   .7937f, 1,
                                        1.2599f, 1.5874f, 2,     2.5198f};
        for (int d = 0; d < 128; ++d) {
            if (!quant) {
                Bits val;
                memcpy(&val, p + d * 2, 2);
                x[d] = bf16_to_f32(val);
                continue;
            }
            _Float16 s;
            memcpy(&s, scales + 2 * (d / 64), 2);
            int code = 0;
            if (e8 && key) {
                int root = p[2 * (d / 8)], ra = p[2 * (d / 8) + 1], i = d % 8;
                if (root < 112) {
                    int pair = 0;
                    for (int a = 0; a < 7; ++a)
                        for (int b = a + 1; b < 8; ++b, ++pair)
                            if (pair == root / 4) {
                                if (a == i) code = (root & 2) ? 4 : -4;
                                if (b == i) code = (root & 1) ? 4 : -4;
                            }
                } else if (root < 240) {
                    int signs = root - 112;
                    code      = i == 7 ? (std::popcount(unsigned(signs)) % 2 ? 2 : -2)
                                       : ((signs >> i) & 1 ? 2 : -2);
                }
                if (i == (ra & 15) / 2) code += (ra & 1) ? -1 : 1;
                code = int(std::nearbyint(code * rad[ra >> 4]));
            } else if (key ? pk : pv) {
                int c = (p[d / 2] >> (4 * (d % 2))) & 15;
                code  = 2 * (c >= 8 ? c - 16 : c) + 1;
            } else
                code = int8_t(p[d]);
            x[d] = code * float(s);
        }
        if (rot) {
            for (int m = 1; m < 64; m *= 2)
                for (int base = 0; base < 128; base += 2 * m)
                    for (int j = 0; j < m; ++j) {
                        double a = x[base + j], b = x[base + m + j];
                        x[base + j]     = a + b;
                        x[base + m + j] = a - b;
                    }
            for (auto& v : x) v *= 0.125;
        }
    }
};

// Committed state of `lanes` lanes (the test addresses the last) with random stored bytes: every
// byte pattern is a decodable codec row. Pages are mapped in reverse, interleaved order.
struct State {
    Codec codec;
    int lanes, lane, pages;
    Plane k, v, ks, vs;
    DeviceBuffer table;

    int phys(int ln, int j) const { return (pages - 1 - j / 64) * lanes + ln; }

    size_t row(int h, int j) const {
        return codec.local ? (size_t(lane) * 8 + h) * 1152 + j % 1032
                           : (size_t(phys(lane, j)) * 8 + h) * 64 + j % 64;
    }

    State(Profile mode, int positions, int lane_count)
        : codec(mode), lanes(lane_count), lane(lane_count - 1), pages((positions + 63) / 64),
          k(codec.kt(),
            {codec.kd, codec.local ? 1152 : 64, 8, codec.local ? lanes : pages * lanes}),
          v(codec.vt(),
            {codec.vd, codec.local ? 1152 : 64, 8, codec.local ? lanes : pages * lanes}),
          ks(DType::FP16, {2, 64, 8, codec.quant ? pages * lanes : 1}),
          vs(DType::FP16, {2, 64, 8, codec.quant ? pages * lanes : 1}), table(pages * lanes * 4) {
        for (auto* pl : {&k, &v}) {
            uint32_t seed = pl == &k ? 123 : 891;
            if (codec.quant)
                for (size_t i = 0; i < pl->bytes.size(); ++i)
                    pl->bytes[i] = uint8_t(hash(i + seed));
            else
                for (size_t i = 0; i < pl->bytes.size(); i += 2) {
                    Bits val = f32_to_bf16((int(hash(i + seed) % 129) - 64) / 64.f);
                    memcpy(pl->bytes.data() + i, &val, 2);
                }
        }
        if (codec.quant)
            for (auto* pl : {&ks, &vs})
                for (size_t i = 0; i < pl->bytes.size(); i += 2) {
                    _Float16 val = static_cast<_Float16>((pl == &ks && codec.e8 ? 0.25f
                                                          : codec.rot           ? 0.0625f
                                                                                : 0.0078125f) *
                                                         (1 + (i % 3)));
                    memcpy(pl->bytes.data() + i, &val, 2);
                }
        std::vector<int> map(pages * lanes);
        for (int ln = 0; ln < lanes; ++ln)
            for (int j = 0; j < pages; ++j) map[ln * pages + j] = phys(ln, 64 * j);
        table.copy_from_host(map.data(), table.bytes);
        upload();
    }

    void upload() {
        for (auto* pl : {&k, &v, &ks, &vs}) pl->upload();
    }

    CyclicKVCacheLayerView ring() const { return {k.view, v.view, 1032, 1152, 8, 128, lanes}; }

    PagedKVBatchLayerView paged() const {
        const bool q = codec.quant;
        return PagedKVBatchLayerView{k.view,
                                     v.view,
                                     q ? ks.view : Tensor{},
                                     q ? vs.view : Tensor{},
                                     Tensor(table.p, DType::I32, {pages, lanes}),
                                     128,
                                     8,
                                     q ? DType::I8 : DType::BF16,
                                     q ? 64 : 0,
                                     codec.pv,
                                     codec.rot,
                                     codec.rot,
                                     codec.pk,
                                     codec.e8};
    }

    RelativeSegmentedState view() const {
        if (codec.local) return ring();
        return paged();
    }

    void decode(bool key, int h, int j, Row& x) const {
        size_t r = row(h, j);
        codec.decode(key, (key ? k : v).bytes.data() + r * (key ? codec.kbytes() : codec.vbytes()),
                     (key ? ks : vs).bytes.data() + 4 * r, x);
    }

    // Stored bytes (codes then scales) of one row, for exact comparison.
    std::vector<uint8_t> stored(const std::vector<uint8_t>* planes, bool key, size_t r) const {
        size_t n = key ? codec.kbytes() : codec.vbytes();
        std::vector<uint8_t> out(planes[key ? 0 : 1].begin() + r * n,
                                 planes[key ? 0 : 1].begin() + (r + 1) * n);
        if (codec.quant)
            out.insert(out.end(), planes[key ? 2 : 3].begin() + 4 * r,
                       planes[key ? 2 : 3].begin() + 4 * r + 4);
        return out;
    }
};

// Private branch planes on the device, with host fetches.
struct Own {
    DeviceArena arena;
    RelativeSegmentedKV kv;

    Own(const RelativeSegmentedState& state, int n)
        : arena(size_t(n + 64) * 8 * 512 + (4 << 20)),
          kv(allocate_relative_segmented_kv(arena, state, n)) {}

    std::array<std::vector<uint8_t>, 4> fetch() const {
        std::array<std::vector<uint8_t>, 4> out;
        const Tensor* t[] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale};
        for (int i = 0; i < 4; ++i)
            if (t[i]->data) out[i] = from_device<uint8_t>(t[i]->data, t[i]->bytes());
        return out;
    }
};

size_t own_row(bool local, int c, int h) {
    return local ? size_t(c) * 8 + h : ((size_t(c) >> 6) * 8 + h) * 64 + (c & 63);
}

// Independent complete formula: two passes over logical scores including the sink, then gated
// FP64 weighted value sum. kv(x) returns the logical key and value rows of position x.
template <class KV>
Row ideal(KV kv, int first, const Bits* q, const Bits* r, const Bits* proj, Bits sink,
          const Bits* gate, int pos) {
    std::vector<double> scores(pos - first + 1);
    double mx = bf16_to_f32(sink);
    Row out{};
    for (int j = first; j <= pos; ++j) {
        double dot = 0, bias = 0;
        const Row& key = kv(j).first;
        for (int d = 0; d < 128; ++d) dot += bf16_to_f32(q[d]) * key[d];
        int dist = pos - j;
        if (dist < 1024)
            for (int d = 0; d < 16; ++d)
                bias += double(bf16_to_f32(r[d])) * bf16_to_f32(proj[d * 1024 + dist]);
        scores[j - first] = dot / std::sqrt(128.) + bias;
        mx                = std::max(mx, scores[j - first]);
    }
    double den = std::exp(bf16_to_f32(sink) - mx);
    for (size_t j = 0; j < scores.size(); ++j) {
        double a       = std::exp(scores[j] - mx);
        const Row& val = kv(first + int(j)).second;
        den += a;
        for (int d = 0; d < 128; ++d) out[d] += a * val[d];
    }
    for (int d = 0; d < 128; ++d) out[d] /= den * (1 + std::exp(-double(bf16_to_f32(gate[d]))));
    return out;
}

// One pass's host inputs, column-major per tensor.
struct Inputs {
    std::vector<Bits> q, k, v, r, gate, sinks;

    Inputs(int n, int seed)
        : q(values(3072 * size_t(n), 5 + seed, .9f)), k(values(1024 * size_t(n), 732 + seed, 4)),
          v(values(1024 * size_t(n), 883 + seed, 1)), r(values(384 * size_t(n), 659 + seed, 4)),
          gate(values(3072 * size_t(n), 111 + seed, 2)),
          sinks(values(24 * size_t(n), 213 + seed, 4)) {}

    // The columns [c, c+len) of this pass, appended to `dst`.
    void take(const Inputs& src, int c, int len) {
        const auto copy = [&](std::vector<Bits>& d, const std::vector<Bits>& s, int rows) {
            d.insert(d.end(), s.begin() + size_t(c) * rows, s.begin() + size_t(c + len) * rows);
        };
        copy(q, src.q, 3072);
        copy(k, src.k, 1024);
        copy(v, src.v, 1024);
        copy(r, src.r, 384);
        copy(gate, src.gate, 3072);
        copy(sinks, src.sinks, 24);
    }

    Inputs() = default;
};

struct Shared {
    std::vector<Bits> proj = values(16384, 48, .2f), qs = values(3072, 741, 5),
                      rs = values(384, 88, 2);
    DeviceBuffer dp = to_device(proj), dqs = to_device(qs), drs = to_device(rs);
};

struct Result {
    std::vector<Bits> out, q, r;
    std::array<std::vector<uint8_t>, 4> own;
};

Result run_pass(const State& state, const Shared& w, const Inputs& in, std::span<const int> lengths,
                int frontier) {
    const int n = int(in.k.size() / 1024), s = int(lengths.size());
    std::vector<int> table;
    for (int i = 0, c = 0; i < s; c += lengths[i++]) {
        table.push_back(c);
        table.push_back(lengths[i]);
    }
    int lane = state.lane;
    auto dt = to_device(table), dl = to_device(std::vector<int>{lane});
    auto dq = to_device(in.q), dk = to_device(in.k), dv = to_device(in.v), dr = to_device(in.r),
         dg = to_device(in.gate), ds = to_device(in.sinks);
    GuardedDeviceBuffer output(in.q.size() * 2);
    auto view = [&](void* p, int rows) { return Tensor(p, DType::BF16, {rows, n}); };
    Tensor tq = view(dq.p, 3072), tr = view(dr.p, 384), out = view(output.data(), 3072);
    RelativeSegmentedPass pass{Tensor(dt.p, DType::I32, {2, s}), Tensor(dl.p, DType::I32, {1}),
                               frontier};
    auto sv = state.view();
    Own own(sv, n);
    relative_attention_segmented_prologue(
        tq, view(dk.p, 1024), view(dv.p, 1024), tr, Tensor(w.dqs.p, DType::BF16, {128, 24}),
        Tensor(w.drs.p, DType::BF16, {16, 24}), pass, sv, own.kv, nullptr);
    DeviceArena arena(relative_attention_segmented_workspace_bytes(state.codec.local, frontier, n));
    relative_attention_segmented(tq, tr, Tensor(w.dp.p, DType::BF16, {1024, 16}), view(ds.p, 24),
                                 view(dg.p, 3072), pass, sv, own.kv, arena, out, nullptr);
    cuda_synchronize();
    require(!output.verify_guards("segmented output"), "output overflow");
    return {from_device<Bits>(out.data, in.q.size()), from_device<Bits>(dq, in.q.size()),
            from_device<Bits>(dr, in.r.size()), own.fetch()};
}

// Rows of branch b of result `x` (pass column origin c, length len): output, q, r and own codes.
bool same_branch(const State& st, const Result& a, int ca, const Result& b, int cb, int len) {
    auto eq = [&](const std::vector<Bits>& x, const std::vector<Bits>& y, int rows) {
        return std::equal(x.begin() + size_t(ca) * rows, x.begin() + size_t(ca + len) * rows,
                          y.begin() + size_t(cb) * rows);
    };
    if (!eq(a.out, b.out, 3072) || !eq(a.q, b.q, 3072) || !eq(a.r, b.r, 384)) return false;
    for (int c = 0; c < len; ++c)
        for (int h = 0; h < 8; ++h)
            for (bool key : {true, false})
                if (st.stored(a.own.data(), key, own_row(st.codec.local, ca + c, h)) !=
                    st.stored(b.own.data(), key, own_row(st.codec.local, cb + c, h)))
                    return false;
    return true;
}

int run(Profile profile, int frontier, std::vector<int> lengths) {
    const int n = std::accumulate(lengths.begin(), lengths.end(), 0), s = int(lengths.size());
    const int longest = *std::max_element(lengths.begin(), lengths.end());
    std::string label = "segmented mode=" + std::to_string(int(profile)) +
                        " F=" + std::to_string(frontier) + " S=" + std::to_string(s) +
                        " N=" + std::to_string(n);
    State st(profile, frontier + longest, frontier > 16384 ? 1 : 2);
    const bool local = st.codec.local;
    Shared w;
    Inputs in(n, 0);
    std::vector<int> start(s);
    for (int i = 1; i < s; ++i) start[i] = start[i - 1] + lengths[i - 1];
    Result got = run_pass(st, w, in, lengths, frontier);

    // The state is read-only.
    const std::vector<uint8_t>* original[] = {&st.k.bytes, &st.v.bytes, &st.ks.bytes, &st.vs.bytes};
    const Plane* planes[]                  = {&st.k, &st.v, &st.ks, &st.vs};
    for (int i = 0; i < 4; ++i)
        require(planes[i]->fetch() == *original[i], "segmented call wrote the state");

    // Prologue boundaries: clip, tau from each column's own position, and the BF16 storage
    // boundaries of the private K/V (the observed decode is the logical value of quantized rows).
    std::vector<int> pos(n);
    for (int b = 0; b < s; ++b)
        for (int j = 0; j < lengths[b]; ++j) pos[start[b] + j] = frontier + j;
    for (int i = 0; i < n; ++i) {
        double tau = local ? 1 : 1 + .1 * std::log(std::max(1., (pos[i] + 1) / 8192.));
        for (int dim : {16, 128})
            for (int h = 0; h < 24; ++h) {
                auto& raw  = dim == 16 ? in.r : in.q;
                auto& sc   = dim == 16 ? w.rs : w.qs;
                auto& norm = dim == 16 ? got.r : got.q;
                Row x{};
                double ss = 0;
                for (int j = 0; j < dim; ++j) {
                    x[j] = bf16_to_f32(raw[(size_t(i) * 24 + h) * dim + j]) *
                           bf16_to_f32(sc[h * dim + j]);
                    ss += x[j] * x[j];
                }
                double a =
                    std::min(1., (dim == 16 ? 8. : std::sqrt(512.)) / (std::sqrt(ss) + 1e-6));
                for (int j = 0; j < dim; ++j) {
                    double z   = x[j] * a;
                    double err = a == 1 ? 0 : std::abs(z) * 1e-6;
                    double obs = bf16_to_f32(norm[(size_t(i) * 24 + h) * dim + j]);
                    require(obs >= bf(bf(z - err) * tau - std::abs(z * tau) * 1e-7) &&
                                obs <= bf(bf(z + err) * tau + std::abs(z * tau) * 1e-7),
                            "prologue clip/tau");
                }
            }
    }
    const auto own_decode = [&](const Result& res, bool key, int c, int h, Row& x) {
        size_t r = own_row(local, c, h);
        st.codec.decode(
            key, res.own[key ? 0 : 1].data() + r * (key ? st.codec.kbytes() : st.codec.vbytes()),
            st.codec.quant ? res.own[key ? 2 : 3].data() + 4 * r : nullptr, x);
    };
    if (!st.codec.quant)
        for (int c = 0; c < n; ++c)
            for (int h = 0; h < 8; ++h)
                for (bool key : {true, false}) {
                    Row x{}, y{};
                    double ss = 0;
                    for (int j = 0; j < 128; ++j) {
                        x[j] = bf16_to_f32((key ? in.k : in.v)[(size_t(c) * 8 + h) * 128 + j]);
                        ss += x[j] * x[j];
                    }
                    double a = key ? std::min(1., std::sqrt(512.) / (std::sqrt(ss) + 1e-6))
                                   : 1. / std::sqrt(ss / 128. + 1e-6);
                    own_decode(got, key, c, h, y);
                    for (int d = 0; d < 128; ++d) {
                        double e = x[d] * a, err = 1e-6 * std::abs(e);
                        require(y[d] >= bf(e - err) && y[d] <= bf(e + err), "private KV boundary");
                    }
                }

    // Oracle: each checked column against the state keys below F and its own branch's keys.
    // Large cases check the first and last column of each branch.
    const bool sparse = size_t(frontier) * n > (size_t(1) << 20);
    std::vector<double> actual, ref;
    for (int h = 0; h < 8; ++h) {
        const int lo = local ? std::max(0, frontier - 1023) : 0;
        std::vector<Row> sk(frontier - lo), sv(frontier - lo);
        for (int j = lo; j < frontier; ++j) {
            st.decode(true, h, j, sk[j - lo]);
            st.decode(false, h, j, sv[j - lo]);
        }
        for (int b = 0; b < s; ++b) {
            std::vector<Row> ok(lengths[b]), ov(lengths[b]);
            for (int j = 0; j < lengths[b]; ++j) {
                own_decode(got, true, start[b] + j, h, ok[j]);
                own_decode(got, false, start[b] + j, h, ov[j]);
            }
            const auto kv = [&](int x) {
                return x < frontier
                           ? std::pair<const Row&, const Row&>(sk[x - lo], sv[x - lo])
                           : std::pair<const Row&, const Row&>(ok[x - frontier], ov[x - frontier]);
            };
            for (int j = 0; j < lengths[b]; ++j) {
                if (sparse && j != 0 && j != lengths[b] - 1) continue;
                const int c = start[b] + j, p = frontier + j;
                const int first = local ? std::max(0, p - 1023) : 0;
                for (int hh = 3 * h; hh < 3 * h + 3; ++hh) {
                    size_t idx = (size_t(c) * 24 + hh) * 128;
                    Row res    = ideal(kv, first, got.q.data() + idx,
                                       got.r.data() + (size_t(c) * 24 + hh) * 16, w.proj.data(),
                                       in.sinks[size_t(c) * 24 + hh], in.gate.data() + idx, p);
                    for (int d = 0; d < 128; ++d) {
                        actual.push_back(bf16_to_f32(got.out[idx + d]));
                        ref.push_back(res[d]);
                    }
                }
            }
        }
    }
    int failures = verify_reduction(label, actual, ref,
                                    st.codec.quant ? ReductionCriterion{.00315, .003, .005}
                                                   : ReductionCriterion{.0028, .001, .0027});

    // Pack invariance: the branches in reverse order, and the longest branch alone.
    std::vector<int> reversed(lengths.rbegin(), lengths.rend());
    Inputs rin;
    for (int b = s - 1; b >= 0; --b) rin.take(in, start[b], lengths[b]);
    Result back = run_pass(st, w, rin, reversed, frontier);
    for (int b = 0; b < s; ++b) {
        const int c = std::accumulate(lengths.begin() + b + 1, lengths.end(), 0);
        if (!same_branch(st, got, start[b], back, c, lengths[b])) {
            std::cerr << label << ": branch " << b << " changed bits when repacked\n";
            ++failures;
            break;
        }
    }
    const int alone = int(std::max_element(lengths.begin(), lengths.end()) - lengths.begin());
    Inputs ain;
    ain.take(in, start[alone], lengths[alone]);
    Result single = run_pass(st, w, ain, std::span<const int>(&lengths[alone], 1), frontier);
    if (!same_branch(st, got, start[alone], single, 0, lengths[alone])) {
        std::cerr << label << ": branch alone differs from packed\n";
        ++failures;
    }

    // Relation to the ordinary route continuing the same state over the longest branch alone:
    // identical stored rows, and identical outputs when F starts a split.
    const int len = lengths[alone];
    if (len >= 2) {
        auto dq = to_device(ain.q), dk = to_device(ain.k), dv = to_device(ain.v),
             dr = to_device(ain.r), dg = to_device(ain.gate), ds = to_device(ain.sinks);
        std::vector<int> p(len);
        std::iota(p.begin(), p.end(), frontier);
        auto dpos = to_device(p), dsel = to_device(std::vector<int>{st.lane});
        DeviceBuffer dk2(local && len > 8 ? size_t(len) * 2048 : 0), dv2(dk2.bytes),
            output(ain.q.size() * 2);
        RelativeAttentionBatch batch{Tensor(dpos.p, DType::I32, {len, 1}),
                                     Tensor(dsel.p, DType::I32, {1}), Tensor()};
        RelativeAttentionCache cache;
        if (local)
            cache = RelativeSlidingCache{st.ring(), Tensor(dk2.p, DType::BF16, {1024, len, 1}),
                                         Tensor(dv2.p, DType::BF16, {1024, len, 1})};
        else
            cache = st.paged();
        auto view = [&](void* q, int rows) { return Tensor(q, DType::BF16, {rows, len, 1}); };
        Tensor tq = view(dq.p, 3072), tr = view(dr.p, 384), out = view(output.p, 3072);
        relative_attention_prologue(tq, view(dk.p, 1024), view(dv.p, 1024), tr,
                                    Tensor(w.dqs.p, DType::BF16, {128, 24}),
                                    Tensor(w.drs.p, DType::BF16, {16, 24}), batch, cache, nullptr);
        DeviceArena arena(relative_attention_workspace_bytes(local, frontier + len, len, 1));
        relative_attention(tq, tr, Tensor(w.dp.p, DType::BF16, {1024, 16}), view(ds.p, 24),
                           view(dg.p, 3072), batch, cache, frontier + len, arena, out, nullptr);
        std::vector<uint8_t> after[4];
        for (int i = 0; i < 4; ++i) after[i] = planes[i]->fetch();
        for (int j = local ? std::max(0, len - 1032) : 0; j < len; ++j)
            for (int h = 0; h < 8; ++h)
                for (bool key : {true, false})
                    if (st.stored(after, key, st.row(h, frontier + j)) !=
                        st.stored(single.own.data(), key, own_row(local, j, h))) {
                        std::cerr << label << ": private row differs from the stored row\n";
                        return failures + 1;
                    }
        const bool aligned =
            local || frontier < 4096 ? frontier % 32 == 0 : (frontier - 4096) % 256 == 0;
        auto ordinary  = from_device<Bits>(output, ain.q.size());
        size_t differ  = 0;
        double largest = 0;
        for (size_t i = 0; i < ordinary.size(); ++i) {
            differ += ordinary[i] != single.out[i];
            largest = std::max(
                largest, std::abs(double(bf16_to_f32(ordinary[i])) - bf16_to_f32(single.out[i])));
        }
        std::printf("%s: ordinary route %s, %zu of %zu output values differ, max |diff| %g\n",
                    label.c_str(), aligned ? "aligned" : "unaligned", differ, ordinary.size(),
                    largest);
        if (aligned && differ) {
            std::cerr << label << ": aligned frontier differs from the ordinary route\n";
            ++failures;
        }
        st.upload();
    }
    return failures;
}

std::vector<int> mix16() { return {12, 25, 8, 31, 19, 22, 40, 5, 17, 28, 14, 33, 9, 26, 21, 24}; }

struct Case {
    Profile profile;
    int frontier;
    std::vector<int> lengths;
};
} // namespace

// An optional argument runs one case of the list by index.
int main(int argc, char** argv) {
    if (cuda_unavailable() || insufficient_cuda_memory(1536ull << 20)) return 77;
    const std::vector<Case> cases = {
        {Profile::Ring, 37, {5, 1, 17, 3, 40}}, {Profile::Ring, 1024, {2, 30, 1, 64, 7}},
        {Profile::Ring, 1032, {9, 20}},         {Profile::Ring, 3001, mix16()},
        {Profile::Ring, 1500, {1100, 3, 900}},  {Profile::Bf16, 37, {5, 1, 17, 3, 40}},
        {Profile::Bf16, 4864, {2, 30, 1, 64}},  {Profile::Bf16, 8193, mix16()},
        {Profile::Bf16, 65536, mix16()},        {Profile::R4, 100, {5, 1, 17, 3, 40}},
        {Profile::R4, 4096, {33, 2}},           {Profile::R4, 8193, mix16()},
        {Profile::R4, 65536, {17, 16}},         {Profile::I8, 1500, {7, 1, 30}},
        {Profile::R8, 2000, {3, 25}},           {Profile::E8, 777, {4, 21}},
    };
    int failures = 0;
    try {
        for (size_t i = 0; i < cases.size(); ++i)
            if (argc < 2 || std::atoi(argv[1]) == int(i))
                failures += run(cases[i].profile, cases[i].frontier, cases[i].lengths);
    } catch (const std::exception& e) {
        std::cerr << "relative_attention_segmented: " << e.what() << '\n';
        return 1;
    }
    return failures ? 1 : 0;
}
