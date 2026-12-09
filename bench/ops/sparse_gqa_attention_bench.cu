// Public-Op benchmark for sparse_gqa_attention against the dense paged gqa_attention (A1).
//
// One paged layer of 16 query heads over 2 KV heads of dimension 256 holds `context` positions;
// every lane maps the same physical pages through its own permuted block-table row. Each case
// times one captured Op call with a cold L2 (256 MiB flush): decode (T=1) and prefill chunks
// (T=4096 at the end of the context). Sparse selections hold 512 distinct groups per query: for
// decode a random set, for prefill either `shared` (7/8 of each query's groups from one drifting
// lane-wide set, the overlap the indexer produces between neighbouring queries) or `random`
// (independent sets, the union worst case). The dense entry attends the whole causal history.
//
// Usage: ninfer_sparse_gqa_attention_bench [--quick] [--hot] [--decode]
//   --quick: bf16 and rk4v4 only; --hot: no L2 flush; --decode: skip the prefill chunks.

#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ninfer/ops/sparse_gqa_attention.h"

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr std::int32_t kHeadDim     = 256;
constexpr std::int32_t kQHeads      = 16;
constexpr std::int32_t kKVHeads     = 2;
constexpr std::int32_t kQuantGroup  = 64;
constexpr std::int32_t kQuantGroups = kHeadDim / kQuantGroup;
constexpr std::int32_t kPage        = kPagedKVPageSize;
constexpr std::int32_t kMaxGroups   = ops::kSparseGqaMaximumGroups;
constexpr float kScale              = 0.0625F;
constexpr std::size_t kFlushBytes   = std::size_t{256} << 20;
constexpr int kWarmup               = 5;
constexpr int kRepeat               = 30;

struct Codec {
    const char* name;
    DType dtype;
    bool packed_k;
    bool packed_v;
    bool rotated;
    bool e8_root;

    [[nodiscard]] bool quantized() const { return dtype == DType::I8; }
    [[nodiscard]] std::int32_t k_row_bytes() const {
        if (!quantized()) return kHeadDim * 2;
        return e8_root ? kHeadDim / 4 : (packed_k ? kHeadDim / 2 : kHeadDim);
    }
    [[nodiscard]] std::int32_t v_row_bytes() const {
        if (!quantized()) return kHeadDim * 2;
        return packed_v ? kHeadDim / 2 : kHeadDim;
    }
};

constexpr Codec kCodecs[] = {
    {"bf16", DType::BF16, false, false, false, false},
    {"int8", DType::I8, false, false, false, false},
    {"rk8v4", DType::I8, false, true, true, false},
    {"rk4v4", DType::I8, true, true, true, false},
    {"rk2v4-e8", DType::I8, false, true, true, true},
};

std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Finite BF16 values of magnitude below 2, codes of any byte, FP16 scales near 1/64.
__global__ void fill_kernel(std::uint16_t* data, std::size_t count, std::uint32_t seed, int kind) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        data[i] = kind == 0   ? static_cast<std::uint16_t>(0x3f00u | (h & 0x80ffu))
                  : kind == 1 ? static_cast<std::uint16_t>(h)
                              : static_cast<std::uint16_t>(0x2400u | (h & 0x00ffu));
    }
}

void fill(DeviceBuffer& buffer, std::uint32_t seed, int kind) {
    fill_kernel<<<1024, 256>>>(static_cast<std::uint16_t*>(buffer.p), buffer.bytes / 2, seed, kind);
    CUDA_CHECK(cudaGetLastError());
}

class Layer {
public:
    Layer(const Codec& codec, std::int32_t context, std::int32_t rows)
        : codec_(codec), pages_((context + kPage - 1) / kPage + 1), rows_(rows),
          k_(plane(codec.k_row_bytes())), v_(plane(codec.v_row_bytes())),
          ks_(codec.quantized() ? plane(2 * kQuantGroups) : 16),
          vs_(codec.quantized() ? plane(2 * kQuantGroups) : 16),
          tables_(static_cast<std::size_t>(pages_) * rows * 4) {
        const int value_kind = codec.quantized() ? 1 : 0;
        fill(k_, 1, value_kind);
        fill(v_, 2, value_kind);
        if (codec.quantized()) {
            fill(ks_, 3, 2);
            fill(vs_, 4, 2);
        }
        std::vector<std::int32_t> tables(static_cast<std::size_t>(pages_) * rows);
        std::vector<std::int32_t> perm(static_cast<std::size_t>(pages_));
        for (std::int32_t r = 0; r < rows; ++r) {
            std::iota(perm.begin(), perm.end(), 0);
            for (std::int32_t i = pages_ - 1; i > 0; --i) {
                std::swap(perm[static_cast<std::size_t>(i)],
                          perm[mix(static_cast<std::uint64_t>(r) * 1000003 + static_cast<std::uint64_t>(i)) %
                               static_cast<std::uint64_t>(i + 1)]);
            }
            std::copy(perm.begin(), perm.end(), tables.begin() + static_cast<std::ptrdiff_t>(r) * pages_);
        }
        tables_.copy_from_host(tables.data(), tables.size() * 4);
    }

    [[nodiscard]] PagedKVBatchLayerView view() {
        PagedKVBatchLayerView view;
        const DType k_dtype = !codec_.quantized()                   ? DType::BF16
                              : (codec_.packed_k || codec_.e8_root) ? DType::U8
                                                                     : DType::I8;
        const DType v_dtype = !codec_.quantized() ? DType::BF16 : (codec_.packed_v ? DType::U8 : DType::I8);
        view.k_pages = Tensor(k_.p, k_dtype, {codec_.quantized() ? codec_.k_row_bytes() : kHeadDim, kPage, kKVHeads, pages_});
        view.v_pages = Tensor(v_.p, v_dtype, {codec_.quantized() ? codec_.v_row_bytes() : kHeadDim, kPage, kKVHeads, pages_});
        if (codec_.quantized()) {
            view.k_scale_pages = Tensor(ks_.p, DType::FP16, {kQuantGroups, kPage, kKVHeads, pages_});
            view.v_scale_pages = Tensor(vs_.p, DType::FP16, {kQuantGroups, kPage, kKVHeads, pages_});
            view.quant_group   = kQuantGroup;
        }
        view.block_tables = Tensor(tables_.p, DType::I32, {pages_, rows_});
        view.head_dim     = kHeadDim;
        view.num_kv_heads = kKVHeads;
        view.dtype        = codec_.dtype;
        view.packed_v     = codec_.packed_v;
        view.rotate_k     = codec_.rotated;
        view.rotate_v     = codec_.rotated;
        view.packed_k     = codec_.packed_k;
        view.e8_root      = codec_.e8_root;
        return view;
    }

private:
    [[nodiscard]] std::size_t plane(std::int32_t row_bytes) const {
        return static_cast<std::size_t>(row_bytes) * kPage * kKVHeads * static_cast<std::size_t>(pages_);
    }

    Codec codec_;
    std::int32_t pages_;
    std::int32_t rows_;
    DeviceBuffer k_, v_, ks_, vs_, tables_;
};

// 512 sorted distinct groups in [0, C) per query. `shared` draws 7/8 of them from a lane-wide
// set that drifts by a few groups per query.
void make_selection(std::int32_t T, std::int32_t B, const std::vector<std::int32_t>& positions,
                    bool shared, std::vector<std::int32_t>& ids, std::vector<std::int32_t>& counts) {
    ids.assign(static_cast<std::size_t>(T) * B * kMaxGroups, -1);
    counts.assign(static_cast<std::size_t>(T) * B, 0);
    std::uint64_t state = 0x5151;
    const auto next = [&] { return mix(state += 0x9e3779b97f4a7c15ULL); };
    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t c_first = (positions[static_cast<std::size_t>(T * b)] + 1) / 4;
        std::vector<std::int32_t> base(448);
        for (std::int32_t& g : base) g = static_cast<std::int32_t>(next() % static_cast<std::uint64_t>(std::max(c_first, 1)));
        for (std::int32_t t = 0; t < T; ++t) {
            const std::size_t col = static_cast<std::size_t>(t + T * b);
            const std::int32_t C  = (positions[col] + 1) / 4;
            if (shared && t % 8 == 0) {
                for (std::int32_t i = 0; i < 4; ++i) {
                    base[next() % base.size()] = static_cast<std::int32_t>(next() % static_cast<std::uint64_t>(C));
                }
            }
            std::vector<std::int32_t> groups;
            if (C <= kMaxGroups) {
                groups.resize(static_cast<std::size_t>(C));
                std::iota(groups.begin(), groups.end(), 0);
            } else {
                if (shared) groups = base;
                while (true) {
                    std::sort(groups.begin(), groups.end());
                    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
                    if (groups.size() >= static_cast<std::size_t>(kMaxGroups)) break;
                    for (std::size_t i = groups.size(); i < static_cast<std::size_t>(kMaxGroups); ++i) {
                        groups.push_back(static_cast<std::int32_t>(next() % static_cast<std::uint64_t>(C)));
                    }
                }
                groups.resize(kMaxGroups);
            }
            std::copy(groups.begin(), groups.end(), ids.begin() + static_cast<std::ptrdiff_t>(col * kMaxGroups));
            counts[col] = static_cast<std::int32_t>(groups.size());
        }
    }
}

template <class T>
DeviceBuffer upload(const std::vector<T>& host) {
    DeviceBuffer buffer(std::max<std::size_t>(host.size() * sizeof(T), 16));
    buffer.copy_from_host(host.data(), host.size() * sizeof(T));
    return buffer;
}

struct Timing {
    double sparse_us = 0.0;
    double dense_us  = 0.0;
};

struct Options {
    bool quick       = false; // bf16 and rk4v4 only
    bool hot         = false; // no L2 flush between launches
    bool decode_only = false;
};

Options g_options;

double measure(const TimedGraph& graph, DeviceBuffer& flush, cudaStream_t stream) {
    return (g_options.hot ? measure_graph(graph, stream, kWarmup, kRepeat)
                          : measure_cold_graph(graph, flush, stream, kWarmup, kRepeat))
        .median_us;
}

Timing run_case(Layer& layer, std::int32_t context, std::int32_t B, std::int32_t T, bool shared,
                bool dense, DeviceBuffer& flush, cudaStream_t stream) {
    std::vector<std::int32_t> positions(static_cast<std::size_t>(T) * B), rows(static_cast<std::size_t>(B));
    for (std::int32_t b = 0; b < B; ++b) {
        rows[static_cast<std::size_t>(b)] = b;
        for (std::int32_t t = 0; t < T; ++t) {
            positions[static_cast<std::size_t>(t + T * b)] = context - T + t;
        }
    }
    std::vector<std::int32_t> ids, counts;
    make_selection(T, B, positions, shared, ids, counts);
    const std::size_t q_elements = static_cast<std::size_t>(kHeadDim) * kQHeads * T * B;
    DeviceBuffer q    = make_bf16(q_elements);
    DeviceBuffer gate = make_bf16(q_elements);
    DeviceBuffer out(q_elements * 2);
    DeviceBuffer kv   = make_bf16(static_cast<std::size_t>(kHeadDim) * kKVHeads * T * B);
    DeviceBuffer dpos = upload(positions), drows = upload(rows), dids = upload(ids), dcounts = upload(counts);
    const Tensor tq(q.p, DType::BF16, {kHeadDim, kQHeads, T, B});
    const Tensor tg(gate.p, DType::BF16, {kHeadDim, kQHeads, T, B});
    Tensor tout(out.p, DType::BF16, {kHeadDim, kQHeads, T, B});
    const Tensor tp(dpos.p, DType::I32, {T, B});
    const Tensor tr(drows.p, DType::I32, {B});
    const PagedKVBatchLayerView view = layer.view();

    Timing timing;
    {
        DeviceBuffer workspace_buffer(
            std::max<std::size_t>(ops::sparse_gqa_attention_workspace_capacity_bytes(B, T, T), 256));
        WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
        TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t s) {
            ops::sparse_gqa_attention(tq, tg, Tensor{}, Tensor{}, tp, Tensor{}, tr,
                                      Tensor(dids.p, DType::I32, {kMaxGroups, T, B}),
                                      Tensor(dcounts.p, DType::I32, {T, B}), kScale, view, workspace,
                                      tout, s);
        });
        timing.sparse_us = measure(graph, flush, stream);
    }
    if (dense) {
        // A1 attends [0, p] per column; it appends the column's K/V first (a negligible write).
        const ops::GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(context),
                                                 static_cast<std::uint32_t>(context)};
        DeviceBuffer workspace_buffer(std::max<std::size_t>(
            ops::gqa_attention_workspace_capacity_bytes(kQHeads, view.dtype, envelope, B, T, T), 256));
        WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
        const Tensor tk(kv.p, DType::BF16, {kHeadDim, kKVHeads, T, B});
        TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t s) {
            ops::gqa_attention(tq, tk, tk, tp, Tensor{}, tr, kScale, view, envelope, workspace,
                               tout, s);
        });
        timing.dense_us = measure(graph, flush, stream);
    }
    return timing;
}

// One shared-state decision pass. Time public calls separately, using the indexer's
// actual selections as attention input. Compare a nonsegmented decode as a smoke timing.
void run_branches(cudaStream_t stream, DeviceBuffer& flush) {
    constexpr int prefix = 8192, S = 64, N = S * 16;
    Layer layer(kCodecs[3], prefix, 1);
    auto cache = layer.view();
    std::vector<int> pairs, coords(3 * N);
    for (int s = 0; s < S; ++s) {
        pairs.insert(pairs.end(), {s * 16, 16});
        for (int j = 0; j < 16; ++j)
            for (int a = 0; a < 3; ++a) coords[a * N + s * 16 + j] = prefix + j;
    }
    auto sg = upload(pairs), pos = upload(coords), row = upload(std::vector<int>{0});
    auto x = make_bf16(640 * N), index = make_bf16(cache.k_pages.ne[3] * 16 * 128),
         w = upload(std::vector<float>(128, 0)), tail = make_bf16(448);
    DeviceBuffer q(1024 * N), local(256 * N), ids(2048 * N), counts(4 * N);
    using enum DType;
    Tensor segments(sg.p, I32, {2, S}), r(row.p, I32, {1}), iq(q.p, BF16, {512, N}),
        lk(local.p, BF16, {128, N}), gi(ids.p, I32, {512, N}), gc(counts.p, I32, {N}),
        nw(w.p, FP32, {128});
    WorkspaceArena ws(ops::qsa_index_select_segmented_workspace_capacity_bytes(prefix + 16, N, N));
    auto aq = make_bf16(N * 4096), ag = make_bf16(N * 4096), ak = make_bf16(N * 512),
         av = make_bf16(N * 512);
    DeviceBuffer o(N * 8192);
    Tensor out(o.p, BF16, {256, 16, N});
    WorkspaceArena aws(
        ops::sparse_gqa_attention_segmented_workspace_capacity_bytes(cache.dtype, N, N));
    auto time = [&](auto call) {
        TimedGraph graph;
        graph.capture(stream, call);
        return measure(graph, flush, stream);
    };
    double prepare = time([&](cudaStream_t st) {
        ops::qsa_index_prepare_segmented({x.p, BF16, {640, N}}, {pos.p, I32, {N, 3}}, nw, nw,
                                         segments, prefix, {tail.p, BF16, {448}}, lk, iq, st);
    });
    double select  = time([&](cudaStream_t st) {
        ops::qsa_index_select_segmented(iq, {index.p, BF16, {128, 16, cache.k_pages.ne[3]}},
                                         cache.block_tables, r, segments, prefix, lk, prefix + 16,
                                         gi, gc, ws, st);
    });
    double attn    = time([&](cudaStream_t st) {
        ops::sparse_gqa_attention_segmented(
            {aq.p, BF16, {256, 16, N}}, {ag.p, BF16, {256, 16, N}}, {ak.p, BF16, {256, 2, N}},
            {av.p, BF16, {256, 2, N}}, segments, r, prefix, gi, gc, kScale, cache, aws, out, st);
    });
    auto decode    = run_case(layer, prefix, 1, 1, false, false, flush, stream);
    std::printf("rk4v4 prefix=%d %dx16 prepare_us=%.2f select_us=%.2f attention_us=%.2f "
                "ordinary_decode_us=%.2f\n",
                prefix, S, prepare, select, attn, decode.sparse_us);
}

} // namespace

int main(int argc, char** argv) {
    bool branches = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") {
            g_options.quick = true;
        } else if (arg == "--hot") {
            g_options.hot = true;
        } else if (arg == "--segmented") {
            branches = true;
        } else if (arg == "--decode") {
            g_options.decode_only = true;
        } else {
            std::fprintf(stderr, "usage: %s [--quick] [--hot] [--decode] [--segmented]\n", argv[0]);
            return 2;
        }
    }
    const bool quick    = g_options.quick;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DeviceBuffer flush(kFlushBytes);
    if (branches) {
        run_branches(stream, flush);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }

    std::printf("%-9s %-7s %3s %5s %-7s %12s %12s\n", "codec", "context", "B", "T", "select",
                "sparse_us", "dense_us");
    for (const Codec& codec : kCodecs) {
        if (quick && std::strcmp(codec.name, "bf16") != 0 && std::strcmp(codec.name, "rk4v4") != 0) {
            continue;
        }
        for (const std::int32_t context : {32768, 262144}) {
            Layer layer(codec, context, 8);
            for (const std::int32_t B : {1, 8}) {
                const Timing decode = run_case(layer, context, B, 1, false, true, flush, stream);
                std::printf("%-9s %-7d %3d %5d %-7s %12.2f %12.2f\n", codec.name, context, B, 1,
                            "random", decode.sparse_us, decode.dense_us);
            }
            if (context == 32768 && !g_options.decode_only) {
                for (const bool shared : {true, false}) {
                    const Timing prefill = run_case(layer, context, 1, 4096, shared, shared, flush, stream);
                    // The dense route ignores the selection, so it is timed once.
                    char dense[32] = "-";
                    if (shared) std::snprintf(dense, sizeof(dense), "%.2f", prefill.dense_us);
                    std::printf("%-9s %-7d %3d %5d %-7s %12.2f %12s\n", codec.name, context, 1, 4096,
                                shared ? "shared" : "random", prefill.sparse_us, dense);
                }
            }
            std::fflush(stdout);
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
