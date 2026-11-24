// Full Op chain, not a Program: no verify, RNG, rollback or target forward. The fixture
// supplies real, already-verified taps (raw BF16 [4,L,2304]) and the next sampled anchor.
#include "ninfer_bench_common.h"
#include "artifact/reader.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/bidirectional_gqa_attention.h"
#include "ninfer/ops/embedding_rmsnorm.h"
#include "ninfer/ops/kv_cache_append_prefix.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/recurrent_readout.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/silu_mul.h"
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>

namespace {
using namespace ninfer;
constexpr int D = 2304, V = 201024, Q = 3072, K = 1024, I = 9216;
constexpr auto BF   = DType::BF16;
constexpr float eps = 1e-6F;
using Shape         = std::initializer_list<int>;

struct Weights {
    std::map<std::string, Tensor> tensors;
    std::vector<DeviceBuffer> storage;
    Tensor fold, fbias;

    explicit Weights(const char* path) {
        artifact::Reader r(path);
        for (auto& obj : r.objects()) {
            auto* t = std::get_if<artifact::TensorDescriptor>(&obj);
            if (!t) continue;
            auto name = t->name;
            if (!name.starts_with("dspark/") && name != "text/embed/weight" &&
                name != "text/embed_norm/weight" && name != "text/unembed/weight")
                continue;
            auto& buf = storage.emplace_back(t->bytes);
            auto span = r.payload(obj).data;
            buf.copy_from_host(span.data(), span.size());
            int a = t->shape.back(), b = t->shape.size() == 1 ? 1 : t->shape.front();
            Tensor view(buf.p, BF, {a, b});
            if (view.bytes() != t->bytes)
                throw std::runtime_error("invalid draft binding: " + name);
            tensors.emplace(name, view);
        }
        fold  = Tensor(storage.emplace_back(2ULL * V * 256).p, BF, {256, V});
        fbias = Tensor(storage.emplace_back(2 * V).p, BF, {V});
        ops::fold_affine_readout(get("text/unembed/weight"),
                                 get("dspark/markov_head/hidden_out/weight"),
                                 get("dspark/markov_head/hidden_out/bias"), fold, fbias, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    Tensor get(const std::string& key) const { return tensors.at(key); }
};

Weight matrix(Tensor t) {
    Weight w{};
    w.qtype   = QType::BF16_CTRL;
    w.layout  = QuantLayout::Contiguous;
    w.ndim    = 2;
    w.payload = w.qdata = t.data;
    w.payload_bytes     = t.bytes();
    w.n = w.shape[0] = w.padded_shape[0] = t.ne[1];
    w.k = w.shape[1] = w.padded_shape[1] = t.ne[0];
    return w;
}

void run(Weights& weights, const std::vector<uint16_t>& taps, int anchor, int b,
         const std::string& dump) {
    int L = taps.size() / (4 * D), t = 8 * b, np = (L + 63) / 64;
    if (L < 1 || L > 1024 || size_t(L) * 4 * D != taps.size() || anchor < 0 || anchor >= 200058)
        throw std::invalid_argument("invalid benchmark fixture");
    DeviceArena arena((48ULL << 20) * b + size_t(L) * b * (4 * D + 2 * D + 3 * K) * 2 + 4096);
    auto bf   = [&](Shape s) { return arena.alloc(BF, s); };
    auto ints = [&](Shape s, const std::vector<int>& xs) {
        auto v = arena.alloc(DType::I32, s);
        CUDA_CHECK(cudaMemcpy(v.data, xs.data(), v.bytes(), cudaMemcpyHostToDevice));
        return v;
    };
    auto vec = [&](int n) { return std::vector<int>(b, n); };
    std::vector<int> lane(b), table(b * np), pos(t), pctx(L * b);
    std::iota(lane.begin(), lane.end(), 0);
    std::iota(table.begin(), table.end(), 0);
    for (int i = 0; i < t; i++) pos[i] = L + i % 8;
    for (int i = 0; i < L * b; i++) pctx[i] = i % L;
    auto anchor_ids = ints({b}, vec(anchor)), lens = ints({b}, vec(L)), lanes = ints({b}, lane),
         pages = ints({np, b}, table), positions = ints({t}, pos),
         allpositions = ints({L * b}, pctx), lastpos = ints({b}, vec(L - 1)),
         one = ints({b}, vec(1));
    std::array<Tensor, 4> all, last;
    for (int j = 0; j < 4; j++) {
        all[j]  = bf({D, L * b});
        last[j] = bf({D, b});
        for (int row = 0; row < b; row++) {
            auto p = taps.data() + j * D * L;
            CUDA_CHECK(cudaMemcpy(all[j].slice(1, row * L, L).data, p, 2LL * D * L,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(last[j].slice(1, row, 1).data, p + (L - 1) * D, 2 * D,
                                  cudaMemcpyHostToDevice));
        }
    }
    std::array<ops::BlockContextCache, 3> cache;
    for (int j : {0, 2})
        cache[j] = CyclicKVCacheLayerView{
            bf({128, 1088, 8, b}), bf({128, 1088, 8, b}), 1032, 1088, 8, 128, b};
    cache[1] = PagedKVBatchLayerView{.k_pages      = bf({128, 64, 8, np * b}),
                                     .v_pages      = bf({128, 64, 8, np * b}),
                                     .block_tables = pages,
                                     .head_dim     = 128,
                                     .num_kv_heads = 8};
    WorkspaceArena ws(std::max<size_t>(256, ops::block_context_workspace_bytes(false, L, 8, b)));
    auto get    = [&](std::string n) { return weights.get(n); };
    auto weight = [&](int l, std::string n) {
        return get("dspark/layers/" + std::to_string(l) + "/" + n + "/weight");
    };
    auto alpha = [&](int i) { return get("dspark/fuse_weight").slice(1, i, 1).view({4}); };
    auto mk    = [&](std::string n) { return get("dspark/markov_head/" + n); };
    std::size_t matrix_bytes = 0;
    auto proj                = [&](const Tensor& in, Tensor w, Tensor out, cudaStream_t s) {
        matrix_bytes += w.bytes();
        ops::linear(in, matrix(w), out, s);
    };
    auto norm = [&](Tensor a, Tensor gain, Tensor out, cudaStream_t s) {
        ops::rmsnorm(a, gain, eps, false, out, s);
    };
    auto ctx_pool = bf({D, L * b}), key_pool = bf({K, L * b}), kn_pool = bf({K, L * b}),
         val_pool = bf({K, L * b});
    auto store    = [&](int l, int width, const std::array<Tensor, 4>& features, Tensor p,
                     Tensor count, cudaStream_t s) {
        int n  = width * b;
        auto x = ctx_pool.slice(1, 0, n), k = key_pool.slice(1, 0, n), v = val_pool.slice(1, 0, n),
             kn = kn_pool.slice(1, 0, n).view({128, 8, n});
        ops::weighted_mix_rmsnorm(features, alpha(l), weight(l, "dflare_norm"), eps, x, s);
        proj(x, weight(l, "self_attn/k_proj_ctx"), k, s);
        proj(x, weight(l, "self_attn/v_proj_ctx"), v, s);
        norm(k.view({128, 8, n}), weight(l, "self_attn/k_norm_ctx"), kn, s);
        ops::rope(p, 128, 1e6F, kn, s);
        auto key = kn.view({128, 8, width, b}), val = v.view({128, 8, width, b}),
             pp = p.view({width, b});
        ops::KVCacheAppendPrefixExecutionEnvelope env{0, static_cast<unsigned>(width)};
        if (l == 1)
            ops::kv_cache_append_prefix(key, val, pp, count, lanes, env, std::get<1>(cache[l]), s,
                                           PagedKVPlaneOrder::PageMajor);
        else
            ops::kv_cache_append_prefix(key, val, pp, count, lanes, env, std::get<0>(cache[l]), s);
    };
    for (int l = 0; l < 3; l++) store(l, L, all, allpositions, lens, nullptr);
    auto root = bf({D, b}), x = bf({D, t}), y = bf({D, t}), res = bf({D, t}), q = bf({Q, t}),
         k = bf({K, t}), v = bf({K, t}), qn = bf({128, 24, t}), kn = bf({128, 8, t}),
         attn = bf({128, 24, 8, b}), gate = bf({I, t}), up = bf({I, t}), mid = bf({I, t});
    auto hidden = bf({D, 7, b}), f = bf({D, b}), ctx = arena.alloc(DType::FP32, {768, b, 7}),
         base = bf({V, 7, b}), stepbase = bf({V, b}), logits = bf({V, b, 7}), state = bf({256, b}),
         next = bf({256, b}), latent = bf({256, b}), ids = arena.alloc(DType::I32, {b, 7});
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaDeviceSynchronize());
    bench::TimedGraph graph;
    matrix_bytes = 0;
    graph.capture(stream, [&](cudaStream_t s) {
        for (int l = 0; l < 3; l++) store(l, 1, last, lastpos, one, s);
        ops::weighted_mix_rmsnorm(last, alpha(3), mk("dflare_norm/weight"), eps, f, s);
        ops::embedding_rmsnorm(anchor_ids, get("text/embed/weight"), get("text/embed_norm/weight"),
                               eps, root, s);
        for (int row = 0; row < b; row++) {
            auto dst = x.slice(1, row * 8, 8);
            CUDA_CHECK(cudaMemcpyAsync(dst.data, root.slice(1, row, 1).data, 2 * D,
                                       cudaMemcpyDeviceToDevice, s));
            for (int i = 1; i < 8; i++)
                CUDA_CHECK(cudaMemcpyAsync(dst.slice(1, i, 1).data, get("dspark/mask_embed").data,
                                           2 * D, cudaMemcpyDeviceToDevice, s));
        }
        for (int l = 0; l < 3; l++) {
            norm(x, weight(l, "input_layernorm"), y, s);
            proj(y, weight(l, "self_attn/q_proj"), q, s);
            proj(y, weight(l, "self_attn/k_proj"), k, s);
            proj(y, weight(l, "self_attn/v_proj"), v, s);
            norm(q.view({128, 24, t}), weight(l, "self_attn/q_norm"), qn, s);
            norm(k.view({128, 8, t}), weight(l, "self_attn/k_norm"), kn, s);
            ops::rope(positions, 128, 1e6F, qn, kn, s);
            ops::bidirectional_gqa_attention(qn.view({128, 24, 8, b}), kn.view({128, 8, 8, b}),
                                             v.view({128, 8, 8, b}), lens, lanes, cache[l], L, ws,
                                             attn, s);
            proj(attn.view({Q, t}), weight(l, "self_attn/o_proj"), res, s);
            ops::residual_add(res, x, s);
            norm(x, weight(l, "post_attention_layernorm"), y, s);
            proj(y, weight(l, "mlp/gate_proj"), gate, s);
            proj(y, weight(l, "mlp/up_proj"), up, s);
            ops::silu_mul(gate, up, mid, s);
            proj(mid, weight(l, "mlp/down_proj"), res, s);
            ops::residual_add(res, x, s);
        }
        for (int row = 0; row < b; row++)
            norm(x.slice(1, row * 8 + 1, 7), get("dspark/norm/weight"),
                 hidden.slice(2, row, 1).view({D, 7}), s);
        proj(hidden.view({D, 7 * b}), get("text/unembed/weight"), base.view({V, 7 * b}), s);
        auto rp = mk("rnn_proj/weight");
        ops::recurrent_context(hidden, f, rp, mk("rnn_proj/bias"), ctx, s);
        CUDA_CHECK(cudaMemsetAsync(state.data, 0, state.bytes(), s));
        auto a = state, z = next, prev = anchor_ids;
        for (int i = 0; i < 7; i++) {
            ops::recurrent_gate(ctx.slice(2, i, 1), rp, a, mk("markov_w1/weight"), prev, z, latent,
                                s);
            std::swap(a, z);
            CUDA_CHECK(cudaMemcpy2DAsync(stepbase.data, 2 * V, base.slice(1, i, 1).data, 2 * V * 7,
                                         2 * V, b, cudaMemcpyDeviceToDevice, s));
            auto out = logits.slice(2, i, 1);
            ops::projected_softcap(stepbase, latent, weights.fold, weights.fbias, 30, out, s);
            prev = ids.slice(1, i, 1);
            ops::argmax(out, prev, 200058, s);
        }
    });
    auto us      = bench::measure_graph(graph, stream, 8, 45).median_us;
    size_t bytes = matrix_bytes + 2ULL * 768 * (4608 + 7 * 512) +
                   7 * (weights.fold.bytes() + weights.fbias.bytes()) +
                   size_t(b) * (7 * 512 + 2 * D + 3 * L * 4096);
    printf("B=%d context=%d nodes=%zu median_us=%.2f logical_matrix_KV_bytes=%zu GB/s=%.1f "
           "floor_us=%.1f\n",
           b, L, graph.nodes(), us, bytes, bytes / us / 1000., bytes / 1008000.);
    if (!dump.empty()) {
        std::vector<uint16_t> host(logits.numel());
        CUDA_CHECK(cudaMemcpy(host.data(), logits.data, logits.bytes(), cudaMemcpyDeviceToHost));
        std::ofstream file(dump + ".b" + std::to_string(b), std::ios::binary);
        file.write(reinterpret_cast<const char*>(host.data()), logits.bytes());
        if (!file) throw std::runtime_error("could not write logits");
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 5)
            throw std::invalid_argument(
                "usage: block_draft_bench ARTIFACT BF16_TAPS ANCHOR [LOGIT_DUMP_PREFIX]");
        std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("missing taps");
        std::vector<uint16_t> taps(f.tellg() / 2);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(taps.data()), taps.size() * 2);
        Weights w(argv[1]);
        for (int b : {1, 3}) run(w, taps, std::stoi(argv[3]), b, argc > 4 ? argv[4] : "");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
