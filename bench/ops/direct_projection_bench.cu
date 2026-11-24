#include "direct_bf16_weight.cuh"
#include "ninfer/ops/attn_input_proj.h"

#include <numeric>
#include <array>
#include <string_view>

namespace {
using namespace ninfer;

double measure(const char* name, std::vector<int> rows, int k, int inputs, bool fp32,
               DeviceBuffer& flush) {
    std::vector<bench::DirectBf16Weight> weights;
    for (int n : rows)
        weights.emplace_back(bench::make_direct_bf16_weight(n, k, 51 + weights.size()));
    int n     = std::accumulate(rows.begin(), rows.end(), 0);
    double t1 = 0;
    for (int seq : {1, 3, 8, 24, 64, 4096}) {
        int t = fp32 && seq == 4096 ? 1 : seq;
        std::vector<DeviceBuffer> xs, ys;
        std::vector<Tensor> x, y;
        for (int i = 0; i < inputs; ++i) {
            xs.emplace_back(bench::make_bf16(static_cast<std::size_t>(seq) * k));
            x.emplace_back(static_cast<std::uint16_t*>(xs.back().p) + (seq - t) * k, DType::BF16,
                           std::initializer_list<int>{k, t});
        }
        for (int r : rows) {
            ys.emplace_back(static_cast<std::size_t>(t) * r * (fp32 ? 4 : 2));
            y.emplace_back(ys.back().p, fp32 ? DType::FP32 : DType::BF16,
                           std::initializer_list<int>{r, t});
        }
        auto p    = [&](int j) -> ops::AttnProjection { return {weights[j].weight, y[j]}; };
        auto call = [&](cudaStream_t s) {
            if (rows.size() == 8)
                ops::attn_input_proj(x[0], x[1], x[2], p(0), p(1), p(2), p(3), p(4), p(5), p(6),
                                     p(7), s);
            else if (rows.size() == 6)
                ops::attn_input_proj(x[0], x[inputs == 1 ? 0 : 1], x[inputs == 1 ? 0 : 2], p(0),
                                     p(1), p(2), p(3), p(4), p(5), s);
            else if (fp32)
                ops::linear_fp32(x[0], weights[0].weight, y[0], s);
            else
                ops::linear(x[0], weights[0].weight, y[0], s);
        };
        double us    = bench::measure_cold_launch(call, flush, nullptr, 3, 20).median_us;
        double bytes = 2. * n * k + 2. * inputs * k * t + (fp32 ? 4. : 2.) * n * t;
        std::printf("%-15s %5d %5d %10.3f %9.1f %9.2f\n", name, seq, t, us, bytes / us / 1000.,
                    2. * n * k * t / us / 1e6);
        if (seq == 1) t1 = us;
    }
    return t1;
}

Weight direct_view(void* base, std::size_t offset, int n, int k) {
    Weight w{};
    w.qdata = w.payload = static_cast<std::byte*>(base) + offset;
    w.payload_bytes     = 2ULL * n * k;
    w.shape[0] = w.padded_shape[0] = w.n = n;
    w.shape[1] = w.padded_shape[1] = w.k = k;
    w.ndim                               = 2;
    w.qtype                              = QType::BF16_CTRL;
    w.layout                             = QuantLayout::Contiguous;
    return w;
}

void graph_chain(int batch) {
    constexpr std::array rows{3072, 1024, 1024, 384, 3072, 24, 32, 32};
    constexpr std::size_t local_bytes  = 2ULL * 2304 * (8600 + 3072);
    constexpr std::size_t layers_bytes = 24 * local_bytes + 4 * 64 * 2304 * 2;
    // 24 disjoint physical layer regions. The synthetic head overlaps cold prefix
    // bytes to fit the 2 GiB cap. Its last byte precedes the final six layer
    // regions, and its tail is >700 MB from layer 0 on the next graph replay.
    constexpr std::size_t layer_start = 128ULL << 20;
    DeviceBuffer slab(layer_start + layers_bytes);
    bench::detail::fill_direct_bf16_weight_kernel<<<4096, 256>>>(
        static_cast<__nv_bfloat16*>(slab.p), slab.bytes / 2, 561);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto head = direct_view(slab.p, 0, 201024, 2304);
    std::array<std::array<Weight, 9>, 24> layers{};
    std::size_t offset = layer_start;
    for (int l = 0; l < 24; ++l) {
        for (int j = 0; j < (l % 6 == 5 ? 8 : 6); ++j) {
            auto& w = layers[l][j];
            w       = direct_view(slab.p, offset, rows[j], 2304);
            offset += w.payload_bytes;
        }
        auto& w = layers[l][8];
        w       = direct_view(slab.p, offset, 2304, 3072);
        offset += w.payload_bytes;
    }
    if (offset != slab.bytes) throw std::logic_error("projection chain weight-size mismatch");
    DeviceArena activations((2 * 3 * 2304 + 2 * 8664 + 2 * 2304 + 4 * 201024) * batch + 4096);
    auto bf   = [&](int width) { return activations.alloc(DType::BF16, {width, batch}); };
    Tensor qx = bf(2304), kx = bf(2304), vx = bf(2304), out = bf(2304);
    std::array<Tensor, 8> y;
    for (int j = 0; j < 8; ++j) y[j] = bf(rows[j]);
    Tensor logits = activations.alloc(DType::FP32, {201024, batch});
    CUDA_CHECK(cudaMemset(activations.base(), 0x3d, activations.used()));
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bench::TimedGraph graph;
    std::size_t bytes = head.payload_bytes + batch * (2 * 2304 + 4 * 201024);
    graph.capture(stream, [&](cudaStream_t s) {
        auto visit = [&](int l, bool message) {
            bool global = l % 6 == 5;
            auto p      = [&](int j) -> ops::AttnProjection { return {layers[l][j], y[j]}; };
            if (global)
                ops::attn_input_proj(qx, kx, vx, p(0), p(1), p(2), p(3), p(4), p(5), p(6), p(7), s);
            else
                ops::attn_input_proj(qx, message ? kx : qx, message ? vx : qx, p(0), p(1), p(2),
                                     p(3), p(4), p(5), s);
            ops::linear(y[0], layers[l][8], out, s);
            bytes += local_bytes + (global ? 2ULL * 64 * 2304 : 0);
            bytes += 2ULL * batch *
                     ((global || message ? 3 : 1) * 2304 + (global ? 8664 : 8600) + 3072 + 2304);
        };
        for (int l = 0; l < 6; ++l) visit(l, false);
        for (int pass = 0; pass < 3; ++pass)
            for (int l = 6; l < 18; ++l) visit(l, pass != 0);
        for (int l = 18; l < 24; ++l) visit(l, false);
        ops::linear_fp32(out, head, logits, s);
    });
    double us = bench::measure_graph(graph, stream, 3, 20).median_us;
    std::printf(
        "48 visits + head B=%d nodes=%zu model_bytes=%zu us/round=%.3f us/token=%.3f GB/s=%.1f\n",
        batch, graph.nodes(), bytes, us, us / batch, bytes / us / 1e3);
    CUDA_CHECK(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--chain") {
        graph_chain(1);
        graph_chain(3);
        return 0;
    }
    if (argc != 1) return 2;
    DeviceBuffer flush(256ULL << 20);
    flush.fill();
    std::puts("Cold L2, 3 warmup, median of 20\nprojection        seq     T         us      GB/s   "
              "TFLOP/s");
    std::vector<int> rows{3072, 1024, 1024, 384, 3072, 24};
    auto sliding = measure("sliding shared", rows, 2304, 1, false, flush);
    auto loop    = measure("sliding message", rows, 2304, 3, false, flush);
    rows.insert(rows.end(), {32, 32});
    auto global = measure("global", rows, 2304, 3, false, flush);
    auto o      = measure("output", {2304}, 3072, 1, false, flush);
    measure("taps alone", {32}, 2304, 1, false, flush);
    auto head = measure("unembed", {201024}, 2304, 1, true, flush);
    std::printf("B=1: 20 shared + 20 message + 8 global + 48 output + unembed: %.3f us\n",
                20 * (sliding + loop) + 8 * global + 48 * o + head);
}
