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
    GuardedDeviceBuffer gpu;
    Tensor view;

    Plane(DType type, std::initializer_list<int> dims)
        : bytes(Tensor(nullptr, type, dims).bytes()), gpu(bytes.size()),
          view(gpu.data(), type, dims) {}

    void upload() { gpu.copy_from_host(bytes.data(), bytes.size()); }

    void fetch() {
        gpu.copy_to_host(bytes.data(), bytes.size());
        require(!gpu.verify_guards("cache plane"), "cache overflow");
    }
};

struct Cache {
    Profile profile;
    int b, w, pages, padded = 1152;
    bool local, quant, rot, pk, pv, e8;
    int kd, vd;
    Plane k, v, ks, vs;
    DeviceBuffer table, dk, dv;
    RelativeAttentionCache view;

    int phys(int lane, int j) const { return (pages - 1 - j / 64) * b + lane; }

    size_t row(int lane, int h, int j) const {
        return local ? (lane * 8 + h) * padded + j % 1032 : (phys(lane, j) * 8 + h) * 64 + j % 64;
    }

    Cache(Profile mode, int n, int width, int batch)
        : profile(mode), b(batch), w(width), pages((n + 63) / 64), local(mode == Profile::Ring),
          quant(mode >= Profile::I8), rot(mode >= Profile::R8), pk(mode == Profile::R4), pv(rot),
          e8(mode == Profile::E8), kd(e8   ? 32
                                      : pk ? 64
                                           : 128),
          vd(pv ? 64 : 128), k(pk || e8 ? DType::U8
                               : quant  ? DType::I8
                                        : DType::BF16,
                               {kd, local ? padded : 64, 8, local ? b : pages * b}),
          v(pv      ? DType::U8
            : quant ? DType::I8
                    : DType::BF16,
            {vd, local ? padded : 64, 8, local ? b : pages * b}),
          ks(DType::FP16, {2, 64, 8, quant ? pages * b : 1}),
          vs(DType::FP16, {2, 64, 8, quant ? pages * b : 1}), table(pages * b * 4),
          dk(local && w > 8 ? size_t(b) * w * 2048 : 0), dv(dk.bytes) {
        for (auto* pl : {&k, &v}) {
            for (size_t i = 0; i < pl->bytes.size();) {
                uint32_t rnd = hash(i + (pl == &k ? 123 : 891));
                if (quant) {
                    pl->bytes[i++] = uint8_t(rnd);
                } else {
                    Bits val = f32_to_bf16((int(rnd % 129) - 64) / 64.f);
                    memcpy(pl->bytes.data() + i, &val, 2);
                    i += 2;
                }
            }
            pl->upload();
        }
        if (local) {
            view = RelativeSlidingCache{{k.view, v.view, 1032, 1152, 8, 128, b},
                                        Tensor(dk.p, DType::BF16, {1024, w, b}),
                                        Tensor(dv.p, DType::BF16, {1024, w, b})};
        } else {
            std::vector<int> map(pages * b);
            for (int lane = 0; lane < b; ++lane)
                for (int j = 0; j < pages; ++j) map[lane * pages + j] = phys(lane, 64 * j);
            table.copy_from_host(map.data(), table.bytes);
            if (quant)
                for (auto* pl : {&ks, &vs}) {
                    for (size_t i = 0; i < pl->bytes.size(); i += 2) {
                        _Float16 val = static_cast<_Float16>((pl == &ks && e8 ? 0.25f
                                                              : rot           ? 0.0625f
                                                                              : 0.0078125f) *
                                                             (1 + (i % 3)));
                        memcpy(pl->bytes.data() + i, &val, 2);
                    }
                    pl->upload();
                }
            view = PagedKVBatchLayerView{k.view,
                                         v.view,
                                         quant ? ks.view : Tensor{},
                                         quant ? vs.view : Tensor{},
                                         Tensor(table.p, DType::I32, {pages, b}),
                                         128,
                                         8,
                                         quant ? DType::I8 : DType::BF16,
                                         quant ? 64 : 0,
                                         pv,
                                         rot,
                                         rot,
                                         pk,
                                         e8};
        }
    }

    // Decode from physical bytes independently. Natural-order H64 is self-inverse.
    void decode(bool key, int lane, int head, int pos, Row& x) const {
        auto& pl                     = key ? k : v;
        size_t ix                    = row(lane, head, pos);
        auto* p                      = pl.bytes.data() + ix * (key ? kd : vd) * (quant ? 1 : 2);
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
            memcpy(&s, (key ? ks : vs).bytes.data() + 4 * ix + 2 * (d / 64), 2);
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
        if (rot)
            for (int m = 1; m < 64; m *= 2)
                for (int base = 0; base < 128; base += 2 * m)
                    for (int j = 0; j < m; ++j) {
                        double a = x[base + j], b = x[base + m + j];
                        x[base + j]     = a + b;
                        x[base + m + j] = a - b;
                    }
        if (rot)
            for (auto& v : x) v *= 0.125;
    }

    void fetch_state(const std::vector<int>& select, const std::vector<int>& pos,
                     const std::vector<int>& valid) {
        const size_t rows = k.bytes.size() / (kd * (quant ? 1 : 2));
        std::vector<bool> addressed(rows);
        for (int i = 0; i < b; ++i)
            for (int c = 0; c < valid[i]; ++c)
                for (int h = 0; h < 8; ++h) addressed[row(select[i], h, pos[i * w + c])] = true;
        for (auto* pl : {&k, &v, &ks, &vs}) {
            if (!quant && (pl == &ks || pl == &vs)) continue;
            auto old = pl->bytes;
            pl->fetch();
            size_t stride = old.size() / rows;
            for (size_t i = 0; i < rows; ++i)
                if (!addressed[i])
                    require(!std::memcmp(old.data() + i * stride, pl->bytes.data() + i * stride,
                                         stride),
                            "unaddressed cache row changed");
        }
    }
};

// Independent complete formula: two passes over logical scores including the sink, then gated
// FP64 weighted value sum. No split, MMA operand casts, tile softmax or online merge in this path.
Row ideal(std::span<const Row> keys, std::span<const Row> vals, int first, const Bits* q,
          const Bits* r, const Bits* proj, Bits sink, const Bits* gate, int pos) {
    std::vector<double> scores(pos - first + 1);
    double mx = bf16_to_f32(sink);
    Row out{};
    for (int j = first; j <= pos; ++j) {
        double dot = 0, bias = 0;
        for (int d = 0; d < 128; ++d) dot += bf16_to_f32(q[d]) * keys[j - first][d];
        int dist = pos - j;
        if (dist < 1024)
            for (int d = 0; d < 16; ++d)
                bias += double(bf16_to_f32(r[d])) * bf16_to_f32(proj[d * 1024 + dist]);
        scores[j - first] = dot / std::sqrt(128.) + bias;
        mx                = std::max(mx, scores[j - first]);
    }
    double den = std::exp(bf16_to_f32(sink) - mx);
    for (size_t j = 0; j < scores.size(); ++j) {
        double a = std::exp(scores[j] - mx);
        den += a;
        for (int d = 0; d < 128; ++d) out[d] += a * vals[j][d];
    }
    for (int d = 0; d < 128; ++d) out[d] /= den * (1 + std::exp(-double(bf16_to_f32(gate[d]))));
    return out;
}

int run(Profile profile, int visible, int w, int b) {
    const int t = b * w;
    Cache cache(profile, visible, w, b);
    auto q = values(3072 * t, 5, .9f), k = values(1024 * t, 732, 4), v = values(1024 * t, 883, 1),
         r = values(384 * t, 659, 4), gate = values(3072 * t, 111, 2),
         sinks = values(24 * t, 213, 4), proj = values(16384, 48, .2f), qs = values(3072, 741, 5),
         rs = values(384, 88, 2);
    // Exact codec sentinel. H64 maps all +1 to [8,0,...,0]. This row and a zero
    // group distinguish the 128-wide scale/packed strides from the old 256-wide ones.
    if (visible == 1 && cache.quant)
        for (int h = 0; h < 8; ++h)
            for (int d = 0; d < 128; ++d) {
                k[h * 128 + d] = f32_to_bf16(d < 64 ? 1.f : 0.f);
                v[h * 128 + d] = f32_to_bf16(1.f);
            }
    // Exercise a naturally aligned BF16 projection subview at a prompt width.
    const int proj_offset = w == 512 ? 1 : 0;
    auto proj_storage     = proj;
    proj_storage.insert(proj_storage.begin(), proj_offset, 0);
    auto dq = to_device(q), dk = to_device(k), dv = to_device(v), dr = to_device(r),
         dg = to_device(gate), ds = to_device(sinks), dp = to_device(proj_storage),
         dqs = to_device(qs), drs = to_device(rs);
    GuardedDeviceBuffer output(q.size() * 2);
    std::vector<int> pos(t), select(b), valid(b);
    for (int lane = 0; lane < b; ++lane) {
        select[lane] = b - 1 - lane;
        valid[lane]  = lane == 0 ? w : (b == 8 && lane == 7 ? 0 : std::max(w - 1, 1));
        int base     = std::max(0, visible - w - 3 * lane);
        for (int c = 0; c < w; ++c)
            pos[lane * w + c] = base + std::max(0, std::min(c, valid[lane] - 1));
    }
    auto di = to_device(pos), dl = to_device(select), dn = to_device(valid);
    RelativeAttentionBatch batch{Tensor(di.p, DType::I32, {w, b}), Tensor(dl.p, DType::I32, {b}),
                                 Tensor(dn.p, DType::I32, {b})};
    auto view = [&](void* p, int n) { return Tensor(p, DType::BF16, {n, w, b}); };
    auto tq = view(dq.p, 3072), tr = view(dr.p, 384), tg = view(dg.p, 3072), ts = view(ds.p, 24),
         out = view(output.data(), 3072);
    Tensor tp(static_cast<Bits*>(dp.p) + proj_offset, DType::BF16, {1024, 16});
    relative_attention_prologue(tq, view(dk.p, 1024), view(dv.p, 1024), tr,
                                Tensor(dqs.p, DType::BF16, {128, 24}),
                                Tensor(drs.p, DType::BF16, {16, 24}), batch, cache.view, nullptr);
    WorkspaceArena arena(relative_attention_workspace_bytes(cache.local, visible, w, b));
    relative_attention(tq, tr, tp, ts, tg, batch, cache.view, visible, arena, out, nullptr);
    auto got = from_device<Bits>(out.data, q.size()), qo = from_device<Bits>(dq, q.size()),
         ro = from_device<Bits>(dr, r.size());
    for (int i = 0; i < t; ++i) {
        double tau = cache.local ? 1 : 1 + .1 * std::log(std::max(1., (pos[i] + 1) / 8192.));
        bool live  = i % w < valid[i / w];
        for (int dim : {16, 128})
            for (int h = 0; h < 24; ++h) {
                auto& raw  = dim == 16 ? r : q;
                auto& s    = dim == 16 ? rs : qs;
                auto& norm = dim == 16 ? ro : qo;
                Row x{};
                double ss = 0;
                for (int j = 0; j < dim; ++j) {
                    x[j] = bf16_to_f32(raw[(i * 24 + h) * dim + j]) * bf16_to_f32(s[h * dim + j]);
                    ss += x[j] * x[j];
                }
                double a =
                    std::min(1., (dim == 16 ? 8. : std::sqrt(512.)) / (std::sqrt(ss) + 1e-6));
                for (int j = 0; j < dim; ++j) {
                    double z = live ? x[j] * a : 0;
                    // A few FP32 ulps at a clip midpoint can select adjacent BF16s. Propagate
                    // that pre-round interval through both cast boundaries, not an output rtol.
                    double err = a == 1 ? 0 : std::abs(z) * 1e-6;
                    double obs = bf16_to_f32(norm[(i * 24 + h) * dim + j]);
                    require(obs >= bf(bf(z - err) * tau - std::abs(z * tau) * 1e-7) &&
                                obs <= bf(bf(z + err) * tau + std::abs(z * tau) * 1e-7),
                            "prologue clip/tau");
                }
            }
        if (!live)
            for (int j = 0; j < 3072; ++j)
                require(got[i * 3072 + j] == 0, "invalid output not zero");
    }
    // Check that the last live query can be issued alone with a different column and launch grid.
    int last = w - 1, one = 1;
    DeviceBuffer done(4);
    done.copy_from_host(&one, 4);
    RelativeAttentionBatch single{Tensor(static_cast<int*>(di.p) + last, DType::I32, {1}),
                                  Tensor(dl.p, DType::I32, {1}), Tensor(done.p, DType::I32, {1})};
    auto lastview = [&](DeviceBuffer& d, int n) {
        return Tensor(static_cast<Bits*>(d.p) + n * last, DType::BF16, {n, 1, 1});
    };
    DeviceBuffer solo(6144);
    Tensor single_out(solo.p, DType::BF16, {3072, 1, 1});
    relative_attention(lastview(dq, 3072), lastview(dr, 384), tp, lastview(ds, 24),
                       lastview(dg, 3072), single, cache.view, visible, arena, single_out, nullptr);
    auto alone = from_device<Bits>(solo, 3072);
    require(std::equal(alone.begin(), alone.end(), got.begin() + 3072 * last),
            "call width changed result bits");
    // For quantized rows the public cache value is its observed logical decode. For BF16
    // independently reconstruct every appended K/V from projections and compare the ring/page.
    std::vector<uint8_t> prior_k, prior_v;
    std::vector<Bits> spill_k, spill_v;
    if (cache.local) {
        prior_k = cache.k.bytes;
        prior_v = cache.v.bytes;
        if (w > 8) {
            spill_k = from_device<Bits>(cache.dk, cache.dk.bytes / 2);
            spill_v = from_device<Bits>(cache.dv, cache.dv.bytes / 2);
        }
    }
    cache.fetch_state(select, pos, valid);
    if (cache.quant && visible == 1) {
        for (int h = 0; h < 8; ++h)
            for (bool key : {true, false}) {
                auto row    = cache.row(0, h, 0);
                bool packed = key ? cache.pk : cache.pv, lattice = key && cache.e8;
                int leading = key ? cache.kd : cache.vd;
                auto* codes = (key ? cache.k : cache.v).bytes.data() + row * leading;
                for (int g = 0; g < 2; ++g) {
                    float a    = (key && g == 1) ? 0.f : cache.rot ? 8.f : 1.f;
                    _Float16 s = static_cast<_Float16>(a / (packed ? 15.f : lattice ? 7.f : 127.f));
                    require(!std::memcmp(
                                &s, (key ? cache.ks : cache.vs).bytes.data() + 4 * row + 2 * g, 2),
                            "codec scale bits");
                    for (int j = 0; j < leading / 2; ++j) {
                        int code = 0;
                        if (a != 0 && (!cache.rot || j == 0)) code = packed ? 7 : lattice ? 3 : 127;
                        if (lattice && a != 0 && j == 1) code = 0xc0;
                        require(codes[(leading / 2) * g + j] == code, "codec row bits");
                    }
                }
            }
    }
    std::vector<double> actual, ref;
    auto row_expected = [&](bool key, int i, int h, Row& x) {
        double ss = 0;
        for (int j = 0; j < 128; ++j) {
            x[j] = bf16_to_f32((key ? k : v)[(i * 8 + h) * 128 + j]);
            ss += x[j] * x[j];
        }
        double a = key ? std::min(1., std::sqrt(512.) / (std::sqrt(ss) + 1e-6))
                       : 1. / std::sqrt(ss / 128. + 1e-6);
        for (auto& val : x) val *= a;
    };
    for (int lane = 0; lane < b; ++lane) {
        if (!valid[lane]) continue;
        int base  = pos[w * lane];
        int start = cache.local ? std::max(0, base - 1023) : 0;
        int n     = base + valid[lane] - start;
        for (int h = 0; h < 8; ++h) {
            std::vector<Row> keys(n), vals(n);
            for (int j = start; j < base + valid[lane]; ++j) {
                for (bool key : {true, false}) {
                    auto& x = (key ? keys : vals)[j - start];
                    if (cache.local && j < base) {
                        auto* old =
                            (key ? prior_k : prior_v).data() + cache.row(select[lane], h, j) * 256;
                        for (int d = 0; d < 128; ++d) {
                            Bits z;
                            memcpy(&z, old + 2 * d, 2);
                            x[d] = bf16_to_f32(z);
                        }
                    } else if (cache.local && j + 1032 < base + valid[lane]) {
                        auto* evicted = (key ? spill_k : spill_v).data() +
                                        ((lane * w + j + 1032 - base) * 8 + h) * 128;
                        for (int d = 0; d < 128; ++d) x[d] = bf16_to_f32(evicted[d]);
                    } else
                        cache.decode(key, select[lane], h, j, x);
                    if (j >= base && !cache.quant) {
                        Row expect{};
                        row_expected(key, lane * w + j - base, h, expect);
                        for (int d = 0; d < 128; ++d) {
                            double err = 1e-6 * std::abs(expect[d]);
                            require(x[d] >= bf(expect[d] - err) && x[d] <= bf(expect[d] + err),
                                    "KV boundary");
                        }
                    }
                }
            }
            for (int c = 0; c < valid[lane]; ++c) {
                if (w > 8 && !(c == 0 || c == 7 || c == 255 || c == 511 || c == 1023 || c == 1032 ||
                               c == valid[lane] - 1))
                    continue;
                int i = lane * w + c, first = cache.local ? std::max(0, pos[i] - 1023) : 0;
                for (int hh = h * 3; hh < h * 3 + 3; ++hh) {
                    int idx    = (i * 24 + hh) * 128;
                    Row result = ideal(std::span(keys).subspan(first - start),
                                       std::span(vals).subspan(first - start), first,
                                       qo.data() + idx, ro.data() + (i * 24 + hh) * 16, proj.data(),
                                       sinks[i * 24 + hh], gate.data() + idx, pos[i]);
                    for (int d = 0; d < 128; ++d) {
                        actual.push_back(bf16_to_f32(got[idx + d]));
                        ref.push_back(result[d]);
                    }
                }
            }
        }
    }
    std::string label = "relative mode=" + std::to_string(int(profile)) +
                        " ctx=" + std::to_string(visible) + " B=" + std::to_string(b) +
                        " W=" + std::to_string(w);
    return verify_reduction(label, actual, ref,
                            cache.quant ? ReductionCriterion{.00315, .003, .005}
                                        : ReductionCriterion{.0028, .001, .0027}) +
           output.verify_guards(label);
}
} // namespace

int main() {
    if (cuda_unavailable() || insufficient_cuda_memory(384ull << 20)) return 77;
    int failures = 0;
    for (auto mode : {Profile::Ring, Profile::Bf16}) {
        failures += run(mode, 1, 1, 1);
        failures += run(mode, 7, 4, 2);
        failures += run(mode, 1023, 8, 8);
        failures += run(mode, 1024, 1, 3);
        failures += run(mode, 1025, 4, 1);
        failures += run(mode, 2049, 512, 1);
        failures += run(mode, 2049, 8, 8);
        failures += run(mode, 8192, 2048, 1);
        failures += run(mode, 65536, 1, 1);
    }
    for (auto mode : {Profile::I8, Profile::R8, Profile::R4, Profile::E8}) {
        failures += run(mode, 1, 1, 1);
        failures += run(mode, 1025, 8, 3);
        failures += run(mode, 2049, 512, 1);
        failures += run(mode, 8192, 2048, 1);
        failures += run(mode, 65536, 1, 1);
    }
    return failures ? 1 : 0;
}
