#include "ninfer/ops/affine_linear.h"
#include "ninfer_bench_common.h"

#include <cuda_fp16.h>
#include <numeric>
#include <string>
#include <string_view>

namespace {
using namespace ninfer;

struct Case {
    const char* name;
    int k;
    std::vector<int> rows;
    bool a8;
    QType type = QType::Q4G256_F16SO;
};

// The working set and timing represent one complete projection group. Inputs
// and auxiliary group sums are prepared before the cold-cache timing window.
void run(const Case& c, DeviceBuffer& flush, int max_t, int repeats) {
    const int k = c.k, n = std::accumulate(c.rows.begin(), c.rows.end(), 0);
    const bool frac = c.type == QType::Q4G256_F16SO, w8 = c.type == QType::W8G32_F16S;
    const int group     = frac ? 256 : 32;
    const size_t codes  = size_t(n) * k / (w8 ? 1 : 2),
                 params = size_t(n) * (k / group) * (w8 ? 1 : 2);
    DeviceBuffer weights(codes + params * 2), bias = bench::make_bf16(n);
    weights.fill(0x71);
    std::vector<half> p(params);
    for (size_t i = 0; i < params; i++)
        p[i] = w8 || i % 2 == 0 ? 0.002f : (frac ? -7.64f : -0.013f);
    weights.copy_from_host(p.data(), params * 2, codes);
    DeviceBuffer input = bench::make_bf16(size_t(k) * max_t), out(size_t(n) * max_t * 2);
    DeviceBuffer xq(size_t(k) * max_t), xs(2 * max_t), sums(4 * (k / 256) * max_t);
    for (int t : {1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 8192}) {
        if (t > max_t) break;
        Tensor x{input.p, DType::BF16, {k, t}}, b{bias.p, DType::BF16, {n}};
        ops::TokenInt8 a{{xq.p, DType::I8, {k, t}},
                         {xs.p, DType::FP16, {t}},
                         {sums.p, DType::I32, {t, k / 256}}};
        if (c.a8) ops::quantize_token_int8(x, a, nullptr);
        std::vector<ops::AffineProjection> jobs;
        int row = 0;
        for (int rows : c.rows) {
            Weight w;
            w.qdata = static_cast<char*>(weights.p) + size_t(row) * k / (w8 ? 1 : 2);
            w.scales =
                static_cast<char*>(weights.p) + codes + size_t(row) * (k / group) * (w8 ? 2 : 4);
            w.n           = rows;
            w.k           = k;
            w.group       = group;
            w.scale_dtype = DType::FP16;
            w.qtype       = c.type;
            w.layout      = w8 ? QuantLayout::RowSplit : QuantLayout::AffineN8K128;
            jobs.push_back(
                {w, {static_cast<short*>(out.p) + size_t(row) * t, DType::BF16, {rows, t}}});
            row += rows;
        }
        auto launch = [&](cudaStream_t stream) {
            if (!frac)
                ops::group32_linear_bias(x, jobs[0].weight, b, jobs[0].out, stream);
            else if (c.a8 && jobs.size() == 2)
                ops::fractional_linear_swiglu(a, jobs[0].weight, jobs[1].weight, jobs[0].out,
                                              stream);
            else if (c.a8)
                ops::fractional_linear(a, jobs, stream);
            else
                ops::fractional_linear(x, jobs, stream);
        };
        const int rounds = t <= 128 ? repeats : std::max(5, repeats * 128 / t);
        const auto us    = bench::measure_cold_launch(launch, flush, nullptr, 3, rounds).min_us;
        std::printf("%s,%d,%d,%d,%d,%.3f,%.1f,%.2f\n", c.name, n, k, t, rounds, us,
                    weights.bytes / (us * 1e3), 2. * n * k * t / (us * 1e6));
        std::fflush(stdout);
    }
}
} // namespace

int main(int argc, char** argv) {
    DeviceBuffer flush(160 << 20);
    const int max_t               = argc > 1 ? std::stoi(argv[1]) : 8192;
    const int repeats             = argc > 2 ? std::stoi(argv[2]) : 100;
    const std::string_view filter = argc > 3 ? argv[3] : "";
    if (max_t < 1 || max_t > 8192 || repeats < 1)
        throw std::invalid_argument("expected max T in 1..8192 and positive repeats");
    const Case cases[] = {
        {"a8_qkvg", 6656, {4096, 256, 256, 4096}, true},
        {"a8_o", 4096, {6656}, true},
        {"a8_swiglu", 6656, {19968, 19968}, true},
        {"a8_down", 19968, {6656}, true},
        {"a8_head", 6656, {202048}, true},
        {"a16_qkv", 6656, {4096, 1024, 1024}, false},
        {"a16_o", 4096, {6656}, false},
        {"a16_gate_up", 6656, {19968, 19968}, false},
        {"a16_down", 19968, {6656}, false},
        {"a16_fc", 33280, {6656}, false},
        {"vision_q", 1536, {1536}, false, QType::Q4G32_F16SM},
        {"vision_v", 1536, {1536}, false, QType::W8G32_F16S},
        {"vision_fc1", 1536, {8960}, false, QType::Q4G32_F16SM},
        {"vision_fc2", 8960, {1536}, false, QType::W8G32_F16S},
    };
    std::puts("case,N,K,T,rounds,min_us,weights_GB_s,TOPS");
    for (const auto& c : cases)
        if (std::string_view(c.name).starts_with(filter)) run(c, flush, max_t, repeats);
}
