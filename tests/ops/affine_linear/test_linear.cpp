#include "ninfer/ops/affine_linear.h"
#include "core/device.h"
#include "core/decode_graph.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
using B                   = __nv_bfloat16;
constexpr auto fractional = QType::Q4G256_F16SO;
constexpr auto affine     = QType::Q4G32_F16SM;
constexpr auto symmetric  = QType::W8G32_F16S;

struct Criterion {
    double rel, peak;
};

// Frobenius error and maximum absolute error relative to the reference peak.
constexpr Criterion kDistributedA8{0.004, 0.008};
constexpr Criterion kDistributedSwiGLU{0.007, 0.014};
constexpr Criterion kBf16Projection{0.0025, 0.0045};

template <class T>
struct Buffer {
    T* p;

    explicit Buffer(size_t size) { CUDA_CHECK(cudaMallocManaged(&p, size * sizeof(T))); }

    ~Buffer() { cudaFree(p); }

    T& operator[](size_t i) { return p[i]; }
};

// Decode a logical weight by its coordinates, including the trained BF16 cast.
float decode(Weight w, int r, int j) {
    const auto* params = static_cast<const half*>(w.scales);
    if (w.qtype == symmetric) {
        int q = static_cast<const signed char*>(w.qdata)[r * w.k + j];
        return float(B(q * float(params[(r * w.k + j) / 32])));
    }
    const int tile = (r / 8) * (w.k / 128) + j / 128;
    const int idx  = tile * 512 + (r % 8) * 64 + (j / 4 % 4) * 16 + (j / 32 % 4) * 4 + j % 4;
    const int q    = (static_cast<const uint8_t*>(w.qdata)[idx] >> (4 * (j / 16 % 2))) & 15;
    const int g    = ((r / 8) * (w.k / w.group) + j / w.group) * 8 + r % 8;
    float s = params[g * 2], b = params[g * 2 + 1];
    return float(B(w.qtype == fractional ? (q + b) * s : q * s + b));
}

void exercise(QType type, bool a8, int n, int k, std::vector<int> widths,
              const std::string& path = {}, int jobs = 1, bool swiglu = false, bool gelu = false) {
    std::mt19937 rng(29);
    const int group    = type == fractional ? 256 : 32;
    const bool w8      = type == symmetric;
    const int elements = n * k;
    const int qbytes = elements / (w8 ? 1 : 2), count = elements / group;
    const int size = qbytes + count * (w8 ? 2 : 4);
    Buffer<unsigned char> packed(size);
    auto* p = reinterpret_cast<half*>(packed.p + qbytes);
    if (!path.empty()) {
        std::ifstream file(path, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(packed.p), size))
            throw std::runtime_error("invalid fixture size");
    } else {
        for (int i = 0; i < qbytes; i++) packed[i] = w8 ? int(rng() % 255) - 127 : rng() % 256;
        for (int i = 0; i < count; i++) {
            float s             = (1 + rng() % 127) * (w8 ? 0.000002f : 0.000034f);
            p[i * (w8 ? 1 : 2)] = s;
            if (!w8)
                p[i * 2 + 1] = (-8.5f + (rng() % 512) / 256.f) * (type == fractional ? 1.f : s);
        }
    }
    Weight w;
    w.qdata                = packed.p;
    w.scales               = p;
    w.n                    = n;
    w.k                    = k;
    w.group                = group;
    w.scale_dtype          = DType::FP16;
    w.layout               = w8 ? QuantLayout::RowSplit : QuantLayout::AffineN8K128;
    w.qtype                = type;
    const int capacity     = *std::max_element(widths.begin(), widths.end());
    constexpr int variants = 5;
    Buffer<B> input(k * capacity), bias(n), out(n * capacity);
    Buffer<signed char> codes(k * capacity);
    Buffer<int> sums((k / 256) * capacity);
    Buffer<half> scales(capacity);
    std::vector<float> logical(k * variants);
    for (int r = 0; r < n; r++) bias[r] = float(int(rng() % 129) - 64) * 0.001f;
    for (int i = 0; i < k * variants; i++) {
        logical[i] =
            a8 ? float(int(rng() % 255) - 127) : float(B(float(int(rng() % 401) - 200) / 101.f));
    }
    for (int col = 0; col < capacity; col++) {
        scales[col] = 0.0113f + 0.001f * (col % variants);
        for (int j = 0; j < k; j++) {
            float v = logical[col % variants * k + j];
            if (a8)
                codes[col * k + j] = static_cast<signed char>(v);
            else
                input[col * k + j] = v;
        }
    }
    std::vector<int> group_sums(variants * (k / 256));
    if (a8)
        for (int col = 0; col < variants; col++)
            for (int j = 0; j < k; j++)
                group_sums[col * (k / 256) + j / 256] += int(logical[col * k + j]);
    std::vector<double> oracle(variants * n);
    // Qualify every row of the dense reference cases; sample large geometries
    // across the complete row range, testing all columns for call invariance.
    const int stride = n <= 1536 ? 1 : std::max(1, n / 256);
    for (int r = 0; r < n; r += stride) {
        double dots[variants] = {};
        for (int j = 0; j < k; j++) {
            double value = decode(w, r, j);
            for (int v = 0; v < variants; v++) dots[v] += value * logical[v * k + j];
        }
        for (int v = 0; v < variants; v++) {
            double ref        = dots[v] * (a8 ? float(half(0.0113f + 0.001f * v)) : 1.f);
            oracle[v * n + r] = ref + (type == fractional ? 0.f : float(bias[r]));
        }
    }
    std::vector<unsigned short> bits(n * variants);
    double worst = 0, peak_ratio = 0;
    for (int t : widths) {
        if (a8)
            for (int g = 0; g < k / 256; g++)
                for (int col = 0; col < t; col++)
                    sums[g * t + col] = group_sums[col % variants * (k / 256) + g];
        Tensor x{input.p, DType::BF16, {k, t}}, result{out.p, DType::BF16, {n, t}};
        ops::TokenInt8 encoded{{codes.p, DType::I8, {k, t}},
                               {scales.p, DType::FP16, {t}},
                               {sums.p, DType::I32, {t, k / 256}}};
        std::vector<ops::AffineProjection> work;
        for (int i = 0; i < jobs; i++) {
            auto part   = w;
            part.n      = n / jobs;
            part.qdata  = packed.p + i * (qbytes / jobs);
            part.scales = packed.p + qbytes + i * ((size - qbytes) / jobs);
            work.push_back({part, {out.p + i * part.n * t, DType::BF16, {part.n, t}}});
        }
        auto project = [&](cudaStream_t stream) {
            if (swiglu && a8)
                ops::fractional_linear_swiglu(encoded, work[0].weight, work[1].weight, work[0].out,
                                              stream);
            else if (swiglu)
                ops::fractional_linear_swiglu(x, work[0].weight, work[1].weight, work[0].out,
                                              stream);
            else if (gelu)
                ops::group32_linear_bias_gelu(x, w, {bias.p, DType::BF16, {n}}, result, stream);
            else if (type != fractional)
                ops::group32_linear_bias(x, w, {bias.p, DType::BF16, {n}}, result, stream);
            else if (a8)
                ops::fractional_linear(encoded, work, stream);
            else
                ops::fractional_linear(x, work, stream);
        };
        if (t == 16) {
            DeviceContext ctx;
            DecodeGraphDefinition definition;
            DecodeGraphExecutable graph;
            definition.capture(ctx.stream, [&] { project(ctx.stream); });
            graph.instantiate(definition);
            graph.launch(ctx.stream);
            ctx.synchronize();
        } else
            project(nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        double sq = 0, norm = 0, max_ref = 0, max_err = 0;
        for (int col = 0; col < t; col++)
            for (int r = 0; r < (swiglu ? n / 2 : n); r++) {
                const int per = n / jobs;
                B value       = out[(r / per * t + col) * per + r % per];
                const int key = col % variants * n + r;
                if (t == widths.front() && col < variants) bits[key] = __bfloat16_as_ushort(value);
                if (bits[key] != __bfloat16_as_ushort(value))
                    throw std::runtime_error("column or width changed output bits");
                if (r % stride) continue;
                double ref = oracle[key];
                if (swiglu) {
                    const double gate = float(B(float(ref))),
                                 up   = float(B(float(oracle[key + n / 2])));
                    ref               = gate / (1.0 + std::exp(-gate)) * up;
                }
                if (gelu) ref *= 0.5 * (1.0 + std::erf(ref / std::sqrt(2.0)));
                const double err = double(float(value)) - ref;
                if (!std::isfinite(err)) throw std::runtime_error("nonfinite projection");
                sq += err * err;
                norm += ref * ref;
                max_ref = std::max(max_ref, std::abs(ref));
                max_err = std::max(max_err, std::abs(err));
            }
        const Criterion limit = swiglu ? (a8 ? kDistributedSwiGLU : kBf16Projection)
                                : a8   ? kDistributedA8
                                       : kBf16Projection;
        worst                 = std::max(worst, std::sqrt(sq / norm));
        peak_ratio            = std::max(peak_ratio, max_err / max_ref);
        if (!(worst < limit.rel && peak_ratio < limit.peak)) {
            std::cerr << "T=" << t << " rel=" << worst << " peak=" << peak_ratio << '\n';
            throw std::runtime_error("projection exceeds oracle bounds");
        }
    }
    std::cout << n << "x" << k
              << (swiglu ? (a8 ? " A8 SwiGLU" : " A16 SwiGLU")
                  : a8   ? " A8"
                         : " A16")
              << " rel=" << worst << " peak=" << peak_ratio << std::endl;
}
} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const std::string root = argc > 1 ? std::string(argv[1]) + "/" : "";
    const auto fixture     = [&](const char* name) { return root.empty() ? root : root + name; };
    exercise(fractional, true, 256, 6656,
             {5, 1, 2, 4, 8, 15, 16, 17, 32, 63, 64, 65, 127, 128, 129, 512, 767, 768, 769, 2048},
             fixture("k"));
    exercise(fractional, false, 256, 6656, {5, 1, 16, 31, 32, 33, 63, 64, 65, 128}, fixture("k"));
    exercise(affine, false, 1536, 1536, {5, 1, 64, 257}, fixture("q"));
    exercise(symmetric, false, 1536, 1536, {5, 1, 64, 257}, fixture("v"));
    if (argc == 1) {
        exercise(fractional, true, 19968 * 2, 6656, {16, 1, 17, 64, 128, 129, 512, 769}, {}, 2,
                 true);
        exercise(fractional, false, 19968 * 2, 6656, {16, 1, 17, 32, 33, 64, 65, 128, 129}, {}, 2,
                 true);
        exercise(fractional, true, 4096, 6656, {16, 1, 97, 512}, {}, 4);
        exercise(fractional, true, 19968 * 2, 6656, {17, 1, 128, 512}, {}, 2);
        exercise(fractional, true, 6656, 4096, {17, 1, 512});
        exercise(fractional, true, 6656, 19968, {17, 1, 512});
        exercise(fractional, true, 202048, 6656, {16, 1, 4, 8, 64, 128});
        exercise(fractional, false, 6656, 33280, {16, 1, 128, 2048});
        exercise(fractional, false, 1024, 6656, {16, 1, 128});
        exercise(fractional, false, 6656, 19968, {16, 1, 128});
        exercise(fractional, false, 19968, 6656, {16, 1, 128});
        exercise(fractional, false, 6656, 4096, {16, 1, 128});
        exercise(affine, false, 8960, 1536, {16, 129, 4096}, {}, 1, false, true);
        exercise(symmetric, false, 1536, 8960, {16, 129});
    }
}
