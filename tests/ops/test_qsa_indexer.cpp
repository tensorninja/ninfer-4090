#include "ninfer/ops/qsa_indexer.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <filesystem>
#include <fstream>
#include <numeric>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

namespace {

constexpr auto bf = DType::BF16, i32 = DType::I32;
constexpr ReductionCriterion kPrepare{
    .relative_l2 = .004, .gross_absolute = .001, .gross_relative_to_max_reference = .012};

float represented(float x) { return bf16_to_f32(f32_to_bf16(x)); }

int coord(int p, int axis, int b) { return 53 + b * 251143 + (p + 17 * b) * (2 * axis + 1); }

float angle(int pos, int pair, int b) {
    return coord(pos, pair % 3, b) * (1.f / float(std::pow(1.e7, pair / 32.)));
}

// Naive complete head, with the specified BF16 mean, RMS result and rotary operand seams.
void head(const float* x, const float* w, int pos, int b, double* out) {
    double ss = 0;
    for (int d = 0; d < 128; ++d) ss += double(x[d]) * x[d];
    for (int d = 0; d < 128; ++d)
        out[d] = represented(x[d] / std::sqrt(ss / 128 + 1.e-6) * (1. + w[d]));
    for (int i = 0; i < 32; ++i) {
        float a = angle(pos, i, b);
        float c = represented(std::cos(a)), s = represented(std::sin(a));
        double lo = out[i], hi = out[i + 32];
        out[i]      = represented(lo * c) - represented(hi * s);
        out[i + 32] = represented(hi * c) + represented(lo * s);
    }
}

int prepare_cases() {
    constexpr int B = 2, N = 73, L = 2, M = B * L;
    std::vector<float> x(B * N * 640), qw(128), kw(128);
    fill_uniform(x, 341, -3, 3);
    round_to_bf16(x);
    fill_uniform(qw, 433, -.4, .4);
    fill_uniform(kw, 51, -.6, .6);
    auto dq = to_device(qw), dk = to_device(kw);
    std::vector<int> tables = {1, 3, 2, 0}, rows = {1, 0};
    auto dt = to_device(tables), dr = to_device(rows);
    DeviceBuffer keys(M * 4096), tails(4 * kQsaTailWords * 2);
    keys.fill(0);
    tails.fill(0x33);
    Tensor tail(tails.p, bf, {kQsaTailWords, 4});
    std::vector<double> kref(M * 2048, 0);
    int start = 0, fail = 0, old = 0;
    for (int t : {1, 2, 4, 59, 3, 4}) {
        const int next = start == 1 ? old : 2 - old;
        std::vector<float> in(B * t * 640);
        std::vector<int> positions(3 * B * t), starts(B), slots(2 * B);
        std::vector<double> ref(B * t * 512);
        auto tailref = from_device<std::uint16_t>(tails, 4 * kQsaTailWords);
        for (int b = 0; b < B; ++b) {
            starts[b]        = start;
            slots[2 * b]     = old + b;
            slots[2 * b + 1] = next + b;
            for (int j = 0; j < t; ++j) {
                const int p = start + j, row = b * t + j;
                const float* src = x.data() + (b * N + p) * 640;
                std::copy_n(src, 640, in.data() + row * 640);
                for (int a = 0; a < 3; ++a) positions[a * B * t + row] = coord(p, a, b);
                for (int h = 0; h < 4; ++h)
                    head(src + h * 128, qw.data(), p, b, ref.data() + row * 512 + h * 128);
                if (p % 4 == 3) {
                    float mean[128];
                    for (int d = 0; d < 128; ++d) {
                        double s = 0;
                        for (int u = 0; u < 4; ++u) s += src[512 + d - u * 640];
                        mean[d] = represented(s / 4);
                    }
                    int phys = tables[rows[b] * L + p / 64];
                    head(mean, kw.data(), p - 3, b, kref.data() + (phys * 16 + (p % 64) / 4) * 128);
                }
            }
            auto* wanted = tailref.data() + (next + b) * kQsaTailWords;
            std::fill_n(wanted, kQsaTailWords, 0);
            const int end = start + t, n = end % 4;
            for (int u = 0; u < n; ++u)
                for (int d = 0; d < 128; ++d)
                    wanted[u * 128 + d] = f32_to_bf16(x[((b * N + end - n + u) * 640) + 512 + d]);
            if (n)
                for (int i = 0; i < 32; ++i) {
                    float a         = angle(end - n, i, b);
                    wanted[384 + i] = f32_to_bf16(std::cos(a));
                    wanted[416 + i] = f32_to_bf16(std::sin(a));
                }
        }
        auto dx = to_device_bf16(in), dp = to_device(positions), ds = to_device(starts),
             dslots = to_device(slots);
        DeviceBuffer out(B * t * 1024);
        Tensor q(out.p, bf, {512, t, B});
        QsaIndexBatch batch{
            {keys.p, bf, {128, 16, M}}, {dt.p, i32, {L, B}}, {dr.p, i32, {B}}, {ds.p, i32, {B}}};
        qsa_index_prepare({dx.p, bf, {640, t, B}}, {dp.p, i32, {B * t, 3}},
                          {dq.p, DType::FP32, {128}}, {dk.p, DType::FP32, {128}}, batch,
                          {dslots.p, i32, {2, B}}, tail, q, nullptr);
        fail += verify_reduction("index q", from_device_bf16(out, ref.size()), ref, kPrepare);
        fail += verify_reduction("paged group keys", from_device_bf16(keys, kref.size()), kref,
                                 kPrepare);
        fail += verify_exact("including untouched checkpoint",
                             from_device<uint16_t>(tails, tailref.size()), tailref);
        old = next;
        start += t;
    }
    return fail;
}

// qsa_index_carry: the tail after an accepted prefix of a T-column span, read from a seeded old
// tail and the span's raw keys, written in place or to another slot; an end at the start leaves
// the row untouched.
int carry_cases() {
    constexpr int B = 2, N = 24, L = 1, T = 4;
    std::vector<float> x(B * N * 640), qw(128, 0.f), kw(128, 0.f);
    fill_uniform(x, 977, -3, 3);
    round_to_bf16(x);
    auto dq = to_device(qw), dk = to_device(kw);
    std::vector<int> tables = {0, 1}, rows = {0, 1};
    auto dt = to_device(tables), dr = to_device(rows);
    DeviceBuffer keys(B * L * 4096);
    int fail = 0;
    const auto slice = [&](int start, int t, std::vector<float>& in, std::vector<int>& positions) {
        in.assign(B * t * 640, 0.f);
        positions.assign(3 * B * t, 0);
        for (int b = 0; b < B; ++b)
            for (int j = 0; j < t; ++j) {
                const int p = start + j, row = b * t + j;
                std::copy_n(x.data() + (b * N + p) * 640, 640, in.data() + row * 640);
                for (int a = 0; a < 3; ++a) positions[a * B * t + row] = coord(p, a, b);
            }
    };
    for (int start : {0, 1, 3, 5, 6, 11}) {
        for (auto [c0, c1, in_place] :
             {std::tuple{1, 4, true}, {2, 3, false}, {0, 4, true}, {4, 0, false}, {3, 1, true}}) {
            DeviceBuffer tails(4 * kQsaTailWords * 2);
            tails.fill(0x5a);
            Tensor tail(tails.p, bf, {kQsaTailWords, 4});
            std::vector<int> starts(B, 0);
            if (start > 0) { // seed slots 0,1 with the tail at `start`
                std::vector<float> in;
                std::vector<int> positions;
                slice(0, start, in, positions);
                std::vector<int> seed = {0, 0, 1, 1};
                auto dx = to_device_bf16(in), dp = to_device(positions), ds = to_device(starts),
                     dslots = to_device(seed);
                DeviceBuffer q(B * start * 1024);
                Tensor qt(q.p, bf, {512, start, B});
                QsaIndexBatch batch{{keys.p, bf, {128, 16, B * L}},
                                    {dt.p, i32, {L, B}},
                                    {dr.p, i32, {B}},
                                    {ds.p, i32, {B}}};
                qsa_index_prepare({dx.p, bf, {640, start, B}}, {dp.p, i32, {B * start, 3}},
                                  {dq.p, DType::FP32, {128}}, {dk.p, DType::FP32, {128}}, batch,
                                  {dslots.p, i32, {2, B}}, tail, qt, nullptr);
            }
            auto wanted = from_device<std::uint16_t>(tails, 4 * kQsaTailWords);
            const int counts[B] = {c0, c1};
            std::vector<int> slots(2 * B);
            for (int b = 0; b < B; ++b) {
                slots[2 * b]     = b;
                slots[2 * b + 1] = in_place ? b : 2 + b;
                if (counts[b] == 0) continue;
                auto* w = wanted.data() + slots[2 * b + 1] * kQsaTailWords;
                std::fill_n(w, kQsaTailWords, 0);
                const int end = start + counts[b], n = end % 4;
                for (int u = 0; u < n; ++u)
                    for (int d = 0; d < 128; ++d)
                        w[u * 128 + d] = f32_to_bf16(x[(b * N + end - n + u) * 640 + 512 + d]);
                if (n)
                    for (int i = 0; i < 32; ++i) {
                        const float a = angle(end - n, i, b);
                        w[384 + i]    = f32_to_bf16(std::cos(a));
                        w[416 + i]    = f32_to_bf16(std::sin(a));
                    }
            }
            std::vector<float> in;
            std::vector<int> positions;
            slice(start, T, in, positions);
            std::fill(starts.begin(), starts.end(), start);
            std::vector<int> ends = {start + c0, start + c1};
            auto dx = to_device_bf16(in), dp = to_device(positions), ds = to_device(starts),
                 dslots = to_device(slots), dc = to_device(ends);
            qsa_index_carry({dx.p, bf, {640, T, B}}, {dp.p, i32, {B * T, 3}}, {ds.p, i32, {B}},
                            {dslots.p, i32, {2, B}}, {dc.p, i32, {B}}, tail, nullptr);
            const std::string label = "carry start " + std::to_string(start) + " ends " +
                                      std::to_string(c0) + "," + std::to_string(c1);
            fail += verify_exact(label.c_str(), from_device<std::uint16_t>(tails, wanted.size()),
                                 wanted);
        }
    }
    return fail;
}

// Integer BF16 inputs make the dot sums exactly representable even under different
// FP32 associations. This isolates exact selection (including many cutoff ties).
int select_case(int t, int context, bool ties = false) {
    constexpr int b = 2;
    const int l = (context + 63) / 64, m = b * l;
    std::vector<float> keys(m * 2048), q(b * t * 512);
    std::mt19937 rng(1489);
    for (auto& x : keys) x = int(rng() % 9) - 4;
    for (auto& x : q) x = ties ? 0 : int(rng() % 7) - 3;
    std::vector<int> tables(m), rows = {1, 0},
                                starts = {context - t, std::max(0, context - t - 67)};
    std::iota(tables.begin(), tables.end(), 0);
    std::shuffle(tables.begin(), tables.end(), rng);
    auto dk = to_device_bf16(keys), dq = to_device_bf16(q), dt = to_device(tables),
         dr = to_device(rows), ds = to_device(starts);
    QsaIndexBatch batch{
        {dk.p, bf, {128, 16, m}}, {dt.p, i32, {l, b}}, {dr.p, i32, {b}}, {ds.p, i32, {b}}};
    DeviceBuffer di(b * t * 512 * 4), dc(b * t * 4);
    Tensor ids(di.p, i32, {512, t, b}), counts(dc.p, i32, {t, b});
    auto cap = qsa_index_select_workspace_capacity_bytes(b, context, 1, t);
    WorkspaceArena work(std::max<size_t>(256, cap));
    auto call = [&](cudaStream_t stream) {
        qsa_index_select({dq.p, bf, {512, t, b}}, batch, context, ids, counts, work, stream);
    };
    if (t == 4) {
        cudaStream_t stream;
        cuda_check(cudaStreamCreate(&stream), "create graph stream");
        DecodeGraphDefinition graph;
        DecodeGraphExecutable exec;
        graph.capture(stream, [&] { call(stream); });
        exec.instantiate(graph);
        exec.launch(stream);
        cuda_synchronize(stream);
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
    } else
        call(nullptr);
    std::vector<int> ref(b * t * 512, -1), nref(b * t);
    for (int lane = 0; lane < b; ++lane)
        for (int j = 0; j < t; ++j) {
            const int row = lane * t + j, n = (starts[lane] + j + 1) / 4, k = std::min(n, 512);
            std::vector<float> score(ties ? 0 : n);
            std::vector<int> order(ties ? k : n);
            std::iota(order.begin(), order.end(), 0);
            if (n > 512 && !ties) {
                for (int g = 0; g < n; ++g) {
                    auto* key = keys.data() + (tables[rows[lane] * l + g / 16] * 16 + g % 16) * 128;
                    double s  = 0;
                    for (int h = 0; h < 4; ++h) {
                        auto* query = q.data() + (row * 4 + h) * 128;
                        s += std::max(0., std::inner_product(key, key + 128, query, 0.));
                    }
                    score[g] = s / std::sqrt(128.);
                }
                std::stable_sort(order.begin(), order.end(),
                                 [&](int a, int b) { return score[a] > score[b]; });
                std::sort(order.begin(), order.begin() + k);
            }
            std::copy_n(order.begin(), k, ref.data() + row * 512);
            nref[row] = k;
        }
    return verify_exact("top512", from_device<int>(di, ref.size()), ref) +
           verify_exact("counts", from_device<int>(dc, nref.size()), nref);
}

// A group may start in the shared tail but finish in any of several branches.
// Compare the packed outputs both to the real-valued formula and to ordinary continuations.
int branch_case(int prefix) {
    const std::vector<int> lengths{1, 7, 3, 17, 5};
    const int n = std::accumulate(lengths.begin(), lengths.end(), 0), context = prefix + 17;
    int pages = (context + 63) / 64;
    std::vector<int> seg, pos(n * 3), table(pages);
    std::iota(table.rbegin(), table.rend(), 0);
    std::vector<float> x(n * 640), w(128), tail(kQsaTailWords, 0), pool(pages * 2048);
    fill_uniform(x, 174, -1, 1);
    round_to_bf16(x);
    fill_uniform(w, 8, -.4, .4);
    fill_uniform(tail, 591, -1, 1);
    round_to_bf16(tail);
    // Integer shared keys avoid unresolved FP32 dot cutoff near-ties.
    std::mt19937 rng(44);
    for (auto& k : pool) k = int(rng() % 5) - 2;
    for (int d = 0; d < 32; ++d) {
        float a       = angle(prefix - prefix % 4, d, 0);
        tail[384 + d] = represented(std::cos(a));
        tail[416 + d] = represented(std::sin(a));
    }
    std::vector<double> qref(n * 512), kref(n * 128, 0);
    int f = 0;
    for (int l : lengths) {
        seg.insert(seg.end(), {f, l});
        for (int j = 0; j < l; ++j) {
            int i = f + j, p = prefix + j;
            for (int a = 0; a < 3; ++a) pos[a * n + i] = coord(p, a, 0);
            for (int h = 0; h < 4; ++h)
                head(&x[i * 640 + h * 128], w.data(), p, 0, &qref[i * 512 + h * 128]);
            if (p % 4 == 3) {
                float mean[128];
                for (int d = 0; d < 128; ++d) {
                    double sum = 0;
                    for (int t = j - 3; t <= j; ++t)
                        sum +=
                            t < 0 ? tail[(prefix % 4 + t) * 128 + d] : x[(f + t) * 640 + 512 + d];
                    mean[d] = represented(sum / 4);
                }
                head(mean, w.data(), p - 3, 0, &kref[i * 128]);
            }
        }
        f += l;
    }
    auto dx = to_device_bf16(x), dw = to_device(w), dh = to_device_bf16(tail), dp = to_device(pos),
         ds = to_device(seg), dt = to_device(table), dr = to_device(std::vector<int>{0}),
         dk = to_device_bf16(pool);
    DeviceBuffer dq(n * 1024), dl(n * 256), di(n * 2048), dc(n * 4);
    dl.fill(0);
    Tensor q(dq.p, bf, {512, n}), local(dl.p, bf, {128, n}), ids(di.p, i32, {512, n}),
        counts(dc.p, i32, {n}), sg(ds.p, i32, {2, int(lengths.size())}),
        weight(dw.p, DType::FP32, {128}), h(dh.p, bf, {kQsaTailWords}),
        keys(dk.p, bf, {128, 16, pages}), tab(dt.p, i32, {pages}), row(dr.p, i32, {1});
    qsa_index_prepare_segmented({dx.p, bf, {640, n}}, {dp.p, i32, {n, 3}}, weight, weight, sg,
                                prefix, h, local, q, nullptr);
    auto qval = from_device_bf16(dq, n * 512), kval = from_device_bf16(dl, n * 128);
    int fail = verify_reduction("branch q", qval, qref, kPrepare) +
               verify_reduction("branch group keys", kval, kref, kPrepare);
    auto tailbits = from_device<uint16_t>(dh, kQsaTailWords);
    for (int d = 0; d < kQsaTailWords; ++d)
        if (tailbits[d] != f32_to_bf16(tail[d])) ++fail;
    // First check prepare byte parity, then exercise select using exact integer dots and a
    // zero-query cutoff tie. Sentinel unused local records must never be scored.
    f           = 0;
    auto starts = to_device(std::vector<int>{prefix}), slots = to_device(std::vector<int>{0, 0});
    for (int l : lengths) {
        auto per = to_device_bf16(pool), old = to_device_bf16(tail);
        DeviceBuffer oq(l * 1024);
        std::vector<int> pp;
        for (int a = 0; a < 3; ++a)
            pp.insert(pp.end(), pos.begin() + a * n + f, pos.begin() + a * n + f + l);
        auto rp = to_device(pp);
        Tensor qt(oq.p, bf, {512, l}), ht(old.p, bf, {kQsaTailWords});
        QsaIndexBatch batch{{per.p, bf, {128, 16, pages}}, tab, row, {starts.p, i32, {1}}};
        qsa_index_prepare({(uint16_t*)dx.p + f * 640, bf, {640, l}}, {rp.p, i32, {l, 3}}, weight,
                          weight, batch, {slots.p, i32, {2}}, ht, qt, nullptr);
        auto single = from_device_bf16(oq, l * 512), singlek = from_device_bf16(per, pages * 2048);
        if (!std::equal(single.begin(), single.end(), qval.begin() + 512 * f)) ++fail;
        for (int j = 0; j < l; ++j)
            if ((prefix + j) % 4 == 3) {
                int g = (prefix + j) / 4;
                if (!std::equal(kval.begin() + (f + j) * 128, kval.begin() + (f + j + 1) * 128,
                                singlek.begin() + (table[g / 16] * 16 + g % 16) * 128))
                    ++fail;
            }
        f += l;
    }
    std::vector<float> qi(n * 512), ki(n * 128);
    for (auto& a : qi) a = int(rng() % 7) - 3;
    std::fill_n(qi.begin(), 512, 0);
    for (auto& a : ki) a = int(rng() % 11) - 5;
    auto qint = to_device_bf16(qi), kint = to_device_bf16(ki);
    q.data     = qint.p;
    local.data = kint.p;
    WorkspaceArena ws(
        std::max<size_t>(256, qsa_index_select_segmented_workspace_capacity_bytes(context, n, n)));
    qsa_index_select_segmented(q, keys, tab, row, sg, prefix, local, context, ids, counts, ws,
                               nullptr);
    auto got = from_device<int>(di, n * 512), cnt = from_device<int>(dc, n);
    f = 0;
    for (int l : lengths) {
        auto combined = pool;
        for (int j = 0; j < l; ++j)
            if ((prefix + j) % 4 == 3) {
                int g = (prefix + j) / 4;
                std::copy_n(&ki[(f + j) * 128], 128,
                            &combined[(table[g / 16] * 16 + g % 16) * 128]);
            }
        auto full = to_device_bf16(combined);
        DeviceBuffer oi(l * 2048), oc(l * 4);
        QsaIndexBatch batch{{full.p, bf, {128, 16, pages}}, tab, row, {starts.p, i32, {1}}};
        Tensor it(oi.p, i32, {512, l}), ct(oc.p, i32, {l});
        qsa_index_select({(uint16_t*)q.data + f * 512, bf, {512, l}}, batch, context, it, ct, ws,
                         nullptr);
        auto single = from_device<int>(oi, l * 512), singlec = from_device<int>(oc, l);
        if (!std::equal(single.begin(), single.end(), got.begin() + 512 * f) ||
            !std::equal(singlec.begin(), singlec.end(), cnt.begin() + f))
            ++fail;
        for (int j = 0; j < l; ++j) {
            int i = f + j, vis = (prefix + j + 1) / 4, take = std::min(512, vis);
            std::vector<std::pair<double, int>> scores;
            for (int g = 0; g < vis; ++g) {
                auto* key    = &combined[(table[g / 16] * 16 + g % 16) * 128];
                double score = 0;
                for (int h = 0; h < 4; ++h)
                    score += std::max(
                        0., std::inner_product(key, key + 128, &qi[i * 512 + h * 128], 0.));
                scores.emplace_back(-score, g);
            }
            std::sort(scores.begin(), scores.end());
            std::vector<int> wanted;
            for (int u = 0; u < take; ++u) wanted.push_back(scores[u].second);
            std::sort(wanted.begin(), wanted.end());
            wanted.resize(512, -1);
            if (cnt[i] != take || !std::equal(wanted.begin(), wanted.end(), got.begin() + 512 * i))
                ++fail;
        }
        f += l;
    }
    return fail;
}

int image_case() {
    LayoutBuilder builder;
    PagedKVPoolSpec spec{.page_group_count      = 2,
                         .logical_page_capacity = 2,
                         .table_rows            = 1,
                         .planes                = {kQsaIndexPlane}};
    auto layout = plan_paged_kv_pool(builder, spec);
    DeviceBuffer mem(builder.finish());
    mem.fill(0x55);
    PagedKVPool pool({mem.p, mem.bytes}, layout);
    auto lane = pool.reserve(2);
    lane.materialize_tokens(68);
    auto image = export_paged_kv_logical(lane, 67, nullptr);
    std::vector<uint8_t> expected(8192, 0x55);
    std::fill(expected.begin() + 4096, expected.end(), 0);
    return verify_exact("rolled back partial record", image.payloads.at(0), expected);
}

// Exchange represented tensors with the optional pinned Python module, without a
// libtorch dependency in either the Op or the standalone conformance test.
void reference_run(const std::filesystem::path& dir, int t) {
    auto input = [&](const char* name, size_t bytes) {
        std::vector<char> v(bytes);
        std::ifstream f(dir / name, std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.read(v.data(), bytes);
        return to_device(v);
    };
    auto output = [&](const char* name, const DeviceBuffer& d) {
        auto v = from_device<char>(d, d.bytes);
        std::ofstream f(dir / name, std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.write(v.data(), v.size());
    };
    auto x = input("projection", t * 640 * 2), pos = input("positions", t * 3 * 4),
         qw = input("qw", 512), kw = input("kw", 512);
    const int pages = (t + 63) / 64;
    std::vector<int> table(pages);
    std::iota(table.begin(), table.end(), 0);
    auto dt = to_device(table), zero = to_device(std::vector<int>{0, 0});
    DeviceBuffer keys(pages * 4096), q(t * 1024), tails(kQsaTailWords * 2), ids(t * 512 * 4),
        counts(t * 4);
    QsaIndexBatch batch{{keys.p, bf, {128, 16, pages}},
                        {dt.p, i32, {pages}},
                        {zero.p, i32, {1}},
                        {zero.p, i32, {1}}};
    Tensor tail(tails.p, bf, {kQsaTailWords}), qt(q.p, bf, {512, t}), it(ids.p, i32, {512, t}),
        ct(counts.p, i32, {t});
    qsa_index_prepare({x.p, bf, {640, t}}, {pos.p, i32, {t, 3}}, {qw.p, DType::FP32, {128}},
                      {kw.p, DType::FP32, {128}}, batch, {zero.p, i32, {2}}, tail, qt, nullptr);
    WorkspaceArena arena(qsa_index_select_workspace_capacity_bytes(1, t, t, t));
    qsa_index_select(qt, batch, t, it, ct, arena, nullptr);
    // Replay identical represented rows across the verify/decode/prefill widths.
    for (int width : {1, 4, 5}) {
        int first     = t - width;
        auto ds       = to_device(std::vector<int>{first});
        batch.starts  = {ds.p, i32, {1}};
        Tensor qslice = qt.slice(1, first, width), islice = it.slice(1, first, width);
        DeviceBuffer check_ids(width * 512 * 4), check_n(width * 4);
        Tensor ci(check_ids.p, i32, {512, width}), cn(check_n.p, i32, {width});
        qsa_index_select(qslice, batch, t, ci, cn, arena, nullptr);
        if (from_device<int>(islice.data, width * 512) != from_device<int>(check_ids, width * 512))
            throw std::runtime_error("QSA call width changed selected groups");
    }
    output("queries", q);
    output("keys", keys);
    output("ids", ids);
    output("tail", tails);
}
} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) return 77;
    if (argc == 3) {
        reference_run(argv[1], std::stoi(argv[2]));
        return 0;
    }
    int failures = prepare_cases() + carry_cases() + image_case();
    for (auto [t, c] :
         {std::pair{1, 1}, {3, 2048}, {4, 2052}, {5, 4517}, {17, 32768}, {257, 2305}, {1, 262144},
          // One span from position 0 across the 2048-token dense limit, and a split continuation.
          {2600, 2600}, {700, 3000}})
        failures += select_case(t, c);
    for (int prefix : {0, 2047, 2050, 8209}) failures += branch_case(prefix);
    failures += select_case(4, 8192, true);
    failures += select_case(8192, 262144, true);
    return failures ? 1 : 0;
}
