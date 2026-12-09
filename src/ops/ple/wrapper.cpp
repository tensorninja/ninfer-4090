#include "ops/ple/launch.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

void tensor(const Tensor& t, const char* name, DType dt, int x, int y = 1, int z = 1) {
    if (!t.data || t.dtype != dt || x <= 0 || y <= 0 || z <= 0 || t.ne[0] != x || t.ne[1] != y ||
        t.ne[2] != z || t.ne[3] != 1 || !t.is_contiguous() ||
        reinterpret_cast<std::uintptr_t>(t.data) % dtype_size(dt))
        throw std::invalid_argument(std::string("PLE invalid contiguous tensor: ") + name);
}

int lanes(const Tensor& seg, bool shared = false) {
    int b = seg.ne[1];
    require(b >= 1 && (shared || b <= 8), "PLE expects one to eight lanes");
    tensor(seg, "segments", DType::I32, 2, b);
    return b;
}

void validate(const NgramHashParameters& p) {
    require(p.vocabulary > 0 && p.eos >= 0 && p.eos < p.vocabulary, "ngram vocabulary or EOS");
    for (auto m : p.multipliers)
        require(m > 0 && (p.vocabulary == 1 || m <= INT64_MAX / (p.vocabulary - 1)),
                "ngram token product exceeds signed I64");
    for (int h = 0; h < 16; ++h)
        require(p.offsets[h] >= 0 && p.sizes[h] > 0 && p.sizes[h] - 1 <= INT32_MAX - p.offsets[h],
                "ngram head outside I32 row domain");
}

bool prime(std::int64_t n) {
    if (n < 2 || !(n % 2)) return n == 2;
    for (std::int64_t d = 3; d * d <= n; d += 2)
        if (!(n % d)) return false;
    return true;
}

constexpr std::uint64_t gamma64 = 0x9e3779b97f4a7c15ULL;

std::uint64_t splitmix64(std::uint64_t x) {
    x += gamma64;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Scratch {
    std::size_t normalized, gates;
};

Scratch scratch(PleMixForm form, int n) {
    require(form == PleMixForm::UpdateHistory || form == PleMixForm::RecordWindow, "PLE mix form");
    return {form == PleMixForm::UpdateHistory ? std::size_t(n) * 8192 * 2 : 0,
            std::size_t(n) * 4 * sizeof(float)};
}

void mix(Tensor& h, const Tensor& k, const Tensor& v, const PleMixWeights& w, const Tensor& seg,
         const Tensor& history, Tensor* record, WorkspaceArena& ws, cudaStream_t stream) {
    const bool shared = record && history.ne[2] == 1 && seg.ne[1] > 1;
    const int n = h.ne[1], b = lanes(seg, shared);
    if (shared) require(b <= n, "PLE shared segment count exceeds packed width");
    constexpr auto bf = DType::BF16;
    tensor(h, "residual", bf, 8192, n);
    tensor(k, "key", bf, 8192, n);
    tensor(v, "value", bf, 2048, n);
    tensor(history, "history", bf, 8192, 9, shared ? 1 : b);
    tensor(w.norm_key, "norm_key", bf, 8192);
    tensor(w.norm_query, "norm_query", bf, 8192);
    tensor(w.norm_conv, "norm_conv", bf, 8192);
    tensor(w.conv, "conv", bf, 8192, 4);
    require(std::isfinite(w.epsilon) && w.epsilon > 0, "PLE norm epsilon");
    if (record) tensor(*record, "normalized", bf, 8192, n);
    const auto sizes = scratch(record ? PleMixForm::RecordWindow : PleMixForm::UpdateHistory, n);
    auto scope       = ws.scope();
    void* z          = record ? record->data : ws.alloc_bytes(sizes.normalized).data;
    auto* gates      = static_cast<float*>(ws.alloc_bytes(sizes.gates).data);
    detail::launch_mix(h, k, v, w, seg, history, z, gates, !record, stream);
}
} // namespace

NgramHashParameters make_ngram_parameters(int vocab, int eos, int base, int layer,
                                          std::uint64_t seed) {
    require(vocab > 0 && base > 0 && layer >= 0, "invalid ngram configuration");
    NgramHashParameters p{};
    p.vocabulary                   = vocab;
    p.eos                          = eos;
    const std::uint64_t half_bound = (INT64_MAX / vocab) / 2;
    for (int i = 0; i < 3; ++i)
        p.multipliers[i] =
            2 * (splitmix64(seed + 10007ULL * layer + gamma64 * (i + 1)) % half_bound) + 1;
    std::int64_t size = base - 1, offset = 0;
    for (std::int64_t i = 0; i < (std::int64_t(layer) + 1) * 16; ++i) {
        do {
            ++size;
            require(size <= INT32_MAX, "ngram prime exceeds I32");
        } while (!prime(size));
        if (i / 16 == layer) {
            p.sizes[i % 16]   = size;
            p.offsets[i % 16] = offset;
            offset += size;
        }
    }
    validate(p);
    return p;
}

void ngram_hash(const Tensor& ids, const Tensor& seg, Tensor& hist, const NgramHashParameters& p,
                Tensor& rows, cudaStream_t stream) {
    validate(p);
    int n = ids.ne[0], b = lanes(seg);
    tensor(ids, "token ids", DType::I32, n);
    tensor(hist, "hash tail", DType::I32, 2, b);
    tensor(rows, "row ids", DType::I32, 16, n);
    detail::launch_hash(ids, seg, hist, p, rows, stream);
}

void ngram_hash_segmented(const Tensor& ids, const Tensor& seg, const Tensor& hist,
                          const NgramHashParameters& p, Tensor& rows, cudaStream_t stream) {
    validate(p);
    int n = ids.ne[0], b = lanes(seg, true);
    require(b <= n, "ngram shared segment count exceeds packed width");
    tensor(ids, "token ids", DType::I32, n);
    tensor(hist, "shared hash tail", DType::I32, 2);
    tensor(rows, "row ids", DType::I32, 16, n);
    detail::launch_hash_segmented(ids, seg, hist, p, rows, stream);
}

void ple_lookup(const PleRowTable& table, const Tensor& ids, Tensor& out, cudaStream_t stream) {
    bool q4 = table.format == QType::Q4G64_F16S;
    require(q4 || table.format == QType::W8G32_F16S, "PLE row codec");
    require(table.records && !(reinterpret_cast<std::uintptr_t>(table.records) % 4) &&
                table.rows > 0 && table.bytes == std::size_t(table.rows) * (q4 ? 68 : 136),
            "invalid PLE row record table");
    tensor(ids, "row ids", DType::I32, 16, ids.ne[1]);
    tensor(out, "embedding", DType::BF16, 2048, ids.ne[1]);
    detail::launch_lookup(table, ids, out, stream);
}

std::size_t ple_mix_workspace_bytes(PleMixForm f, int lo, int hi) {
    require(lo > 0 && hi >= lo, "invalid PLE workspace interval");
    const auto s = scratch(f, hi);
    return s.normalized + s.gates;
}

void ple_mix(Tensor& h, const Tensor& k, const Tensor& v, const PleMixWeights& w, const Tensor& seg,
             Tensor& hist, WorkspaceArena& ws, cudaStream_t stream) {
    mix(h, k, v, w, seg, hist, nullptr, ws, stream);
}

void ple_mix_window(Tensor& h, const Tensor& k, const Tensor& v, const PleMixWeights& w,
                    const Tensor& seg, const Tensor& hist, Tensor& z, WorkspaceArena& ws,
                    cudaStream_t stream) {
    mix(h, k, v, w, seg, hist, &z, ws, stream);
}

void ple_mix_commit(const Tensor& z, const Tensor& commits, Tensor& hist, cudaStream_t stream) {
    const int b = lanes(commits);
    tensor(z, "normalized", DType::BF16, 8192, z.ne[1]);
    tensor(hist, "history", DType::BF16, 8192, 9, b);
    detail::launch_commit(z, commits, hist, stream);
}
} // namespace ninfer::ops
