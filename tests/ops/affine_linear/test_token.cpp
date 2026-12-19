#include "ninfer/ops/affine_linear.h"
#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ninfer;
using B = __nv_bfloat16;

void test_codec(int k) {
    constexpr int t = 5;
    B *x, *y, *z;
    int8_t* a;
    int* sums;
    half* scales;
    CUDA_CHECK(cudaMallocManaged(&x, k * t * 2));
    CUDA_CHECK(cudaMallocManaged(&y, k * t * 2));
    CUDA_CHECK(cudaMallocManaged(&z, k * t * 2));
    CUDA_CHECK(cudaMallocManaged(&a, k * t));
    CUDA_CHECK(cudaMallocManaged(&sums, k / 256 * t * 4));
    CUDA_CHECK(cudaMallocManaged(&scales, t * 2));
    Tensor input(x, DType::BF16, {k, t}), other(y, DType::BF16, {k, t}),
        out(z, DType::BF16, {k, t});
    Tensor w(y, DType::BF16, {k});
    ops::TokenInt8 encoded{
        {a, DType::I8, {k, t}}, {scales, DType::FP16, {t}}, {sums, DType::I32, {t, k / 256}}};
    for (int i = 0; i < k * t; ++i) {
        x[i] = float((i * 37) % 255 - 127) * (i < k ? 0.f : i < 2 * k ? 0x1p-26f : 0.03125f);
        // Most 1+w sums lie between BF16 words, distinguishing rounded scale
        // from the superficially similar product with an FP32 (1+w).
        y[i] = float((i * 61) % 97 - 48) * 0.00431f;
    }
    x[2 * k] = 0.078125f; // 2.5 at the exactly representable scale 1/32
    for (int mode = 0; mode < 5; mode++) {
        switch (mode) {
        case 0:
            ops::quantize_token_int8(input, encoded, nullptr);
            break;
        case 1:
        case 2:
            ops::rmsnorm_token_int8(input, w, 1e-5f, mode == 1, encoded, &out, nullptr);
            break;
        case 3:
            ops::swiglu_token_int8(input, other, encoded, &out, nullptr);
            break;
        case 4:
            ops::sigmoid_gate_token_int8(input, other, encoded, &out, nullptr);
            break;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int col = 0; col < t; col++) {
            double sq = 0;
            for (int j = 0; j < k; j++) {
                const double b = float(x[col * k + j]);
                sq += b * b;
            }
            float peak = 0;
            for (int j = 0; j < k; j++) {
                int i    = col * k + j;
                double f = float(x[i]), b = float(y[i]);
                if (mode == 1 || mode == 2)
                    f = f / std::sqrt(sq / k + 1e-5) * float(B(float(y[j]) + (mode == 1)));
                if (mode == 3) f = f / (1 + std::exp(-f)) * b;
                if (mode == 4) f = f / (1 + std::exp(-b));
                const float represented = mode ? float(z[i]) : float(x[i]);
                if (!(std::abs(represented - f) <= 0.004 * std::abs(f) + 1e-11))
                    throw std::runtime_error("producer BF16 boundary");
                peak = std::max(peak, std::abs(represented));
            }
            const half s = std::max(peak / 127.f, 0x1p-24f);
            if (float(scales[col]) != float(s)) throw std::runtime_error("scale mismatch");
            for (int g = 0; g < k / 256; g++) {
                int sum = 0;
                for (int j = 0; j < 256; j++) {
                    const int i     = col * k + g * 256 + j;
                    const float b   = mode ? float(z[i]) : float(x[i]);
                    const auto code = std::clamp(std::lrint(b / float(s)), -127L, 127L);
                    if (a[i] != code) throw std::runtime_error("code mismatch");
                    sum += code;
                }
                if (sums[g * t + col] != sum) throw std::runtime_error("sum mismatch");
            }
        }
    }
    if (k == 6656) {
        // Each column has a different, exactly known RMS. The nonuniform
        // residual checks both BF16 boundaries and the in-place update.
        for (int i = 0; i < k * t; ++i) {
            x[i] = float((i % 2 ? -1 : 1) * (1 + i / k));
            z[i] = y[i];
        }
        ops::centered_rmsnorm_add(input, w, 1e-8f, out, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int i = 0; i < k * t; ++i) {
            const double b     = float(x[i]);
            const double scale = float(B(1.f + float(y[i % k])));
            const B normalized = float(b / std::sqrt(b * b + 1e-8) * scale);
            const B expected   = float(y[i]) + float(normalized);
            if (float(z[i]) != float(expected))
                throw std::runtime_error("post RMSNorm residual mismatch");
        }
    }
    for (void* p :
         {static_cast<void*>(x), (void*)y, (void*)z, (void*)a, (void*)sums, (void*)scales})
        CUDA_CHECK(cudaFree(p));
}

void test_gather() {
    constexpr int k = 6656, n = 4, t = 3;
    unsigned char* src;
    int* ids;
    B* result;
    CUDA_CHECK(cudaHostAlloc(&src, n * k / 2 + 4 * n * (k / 256), cudaHostAllocMapped));
    CUDA_CHECK(cudaMallocManaged(&ids, t * 4));
    CUDA_CHECK(cudaMallocManaged(&result, t * k * 2));
    ids[0]  = 3;
    ids[1]  = 0;
    ids[2]  = 3;
    half* p = reinterpret_cast<half*>(src + n * k / 2);
    for (int i = 0; i < n * k / 2; i++) src[i] = (i * 119 + i / 47) % 256;
    for (int i = 0; i < n * k / 256; i++) {
        p[2 * i]     = 0.0123f * (i % 13 + 1);
        p[2 * i + 1] = -7.312f + i % 4;
    }
    Weight table;
    table.qdata       = src;
    table.scales      = p;
    table.n           = n;
    table.k           = k;
    table.group       = 256;
    table.qtype       = QType::Q4G256_F16SO;
    table.layout      = QuantLayout::AffineRow;
    table.scale_dtype = DType::FP16;
    Tensor output(result, DType::BF16, {k, t});
    for (bool norm : {false, true}) {
        ops::fractional_embedding({ids, DType::I32, {t}}, table, norm, output, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int col = 0; col < t; col++) {
            auto value = [&](int j) {
                int i = ids[col] * k + j;
                int q = (src[i / 2] >> (4 * (i % 2))) & 15;
                return float(B((q + float(p[i / 256 * 2 + 1])) * float(p[i / 256 * 2])));
            };
            double sq = 0;
            for (int j = 0; j < k; j++) sq += double(value(j)) * value(j);
            for (int j = 0; j < k; j++) {
                const double ref = norm ? value(j) / std::sqrt(sq / k + 1.e-5) : value(j);
                if (!(std::abs(float(result[col * k + j]) - ref) <=
                      (norm ? 0.004 * std::abs(ref) : 0)))
                    throw std::runtime_error("embedding mismatch");
            }
        }
    }
    CUDA_CHECK(cudaFreeHost(src));
    CUDA_CHECK(cudaFree(ids));
    CUDA_CHECK(cudaFree(result));
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int k : {4096, 6656, 19968}) test_codec(k);
    test_gather();
    std::cout << "PASS token INT8 and affine embedding\n";
}
