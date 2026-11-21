#pragma once
#include <cuda_bf16.h>

namespace ninfer::ops::detail {
using SpatialBf = __nv_bfloat16;

struct SourceCoord {
    int a, b;
    double fraction;
};

__device__ inline SourceCoord source_coord(int i, int extent) {
    double u = fmax(0., fmin(31., 32. * (i + .5) / extent - .5));
    int a    = int(u);
    return {a, min(a + 1, 31), u - a};
}

__device__ inline double interpolate(double a, double b, double t) { return fma(t, b - a, a); }

__global__ void raster_position_kernel(const SpatialBf* table, const SpatialBf* cls,
                                       const SpatialBf* cp, int w, int h, SpatialBf* rows) {
    int d = blockIdx.y * blockDim.x + threadIdx.x, t = blockIdx.x;
    auto& out = rows[static_cast<long long>(t) * 1024 + d];
    if (!t) {
        out = __float2bfloat16(float(cls[d]) + float(cp[d]));
        return;
    }
    auto x = source_coord((t - 1) % w, w), y = source_coord((t - 1) / w, h);
    const auto* a = table + y.a * 32 * 1024 + d;
    const auto* b = table + y.b * 32 * 1024 + d;
    double top    = interpolate(float(a[x.a * 1024]), float(a[x.b * 1024]), x.fraction);
    double bot    = interpolate(float(b[x.a * 1024]), float(b[x.b * 1024]), x.fraction);
    SpatialBf pos = __float2bfloat16(float(interpolate(top, bot, y.fraction)));
    out           = __float2bfloat16(float(out) + float(pos));
}

__device__ inline void rotate(SpatialBf* pair, float s, float c) {
    float a = pair[0], b = pair[1];
    pair[0] = fmaf(a, c, -b * s);
    pair[1] = fmaf(b, c, a * s);
}

// 10000^(-j/16), rounded from FP64 to FP32 once, independent of raster size.
__constant__ float raster_inv_frequency[16] = {1.f,
                                               0.562341332f,
                                               0.316227764f,
                                               0.177827939f,
                                               0.100000001f,
                                               0.0562341325f,
                                               0.0316227749f,
                                               0.0177827943f,
                                               0.00999999978f,
                                               0.00562341325f,
                                               0.00316227763f,
                                               0.00177827943f,
                                               0.00100000005f,
                                               0.000562341302f,
                                               0.000316227757f,
                                               0.000177827940f};

__global__ void raster_rope_kernel(SpatialBf* q, SpatialBf* k, int w) {
    int p = blockIdx.x, j = threadIdx.x % 32;
    int pos = j < 16 ? p % w + 1 : p / w + 1;
    float s, c;
    sincosf(pos * raster_inv_frequency[j % 16], &s, &c);
    long long offset = (static_cast<long long>(p) + 1) * 1024 + 2 * threadIdx.x;
    rotate(q + offset, s, c);
    rotate(k + offset, s, c);
}

__global__ void raster_merge_kernel(const SpatialBf* x, int w, SpatialBf* out) {
    int cell = blockIdx.x, quadrant = blockIdx.y, d = threadIdx.x * 8;
    long long patch = (2 * (cell / (w / 2)) + quadrant / 2) * static_cast<long long>(w) +
                      2 * (cell % (w / 2)) + quadrant % 2;
    *reinterpret_cast<uint4*>(out + (static_cast<long long>(cell) * 4 + quadrant) * 1024 + d) =
        *reinterpret_cast<const uint4*>(x + (patch + 1) * 1024 + d);
}

__global__ void layer_scale_kernel(const SpatialBf* update, const SpatialBf* gamma,
                                   SpatialBf* hidden) {
    int d           = blockIdx.y * blockDim.x + threadIdx.x;
    long long i     = static_cast<long long>(blockIdx.x) * 1024 + d;
    SpatialBf delta = __float2bfloat16(float(update[i]) * float(gamma[d]));
    hidden[i]       = __float2bfloat16(float(hidden[i]) + float(delta));
}
} // namespace ninfer::ops::detail
