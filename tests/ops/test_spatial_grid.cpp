#include "ninfer/ops/spatial_grid.h"
#include "ops/op_tester.h"
#include <array>
using namespace ninfer;
using namespace ninfer::test;

namespace {
std::vector<float> values(size_t n, int seed) {
    std::vector<float> v(n);
    fill_uniform(v, seed, -1.f, 1.f);
    round_to_bf16(v);
    return v;
}

double bf(double z) { return bf16_to_f32(f32_to_bf16(float(z))); }

int run(int w, int h) {
    int p = w * h, n = p + 1;
    size_t count = size_t(n) * 1024;
    auto x = values(count, 671), update = values(count, 798), g = values(1024, 843),
         c = values(1024, 256), table = values(1024 * 1024, 123);
    auto dx = to_device_bf16(x), du = to_device_bf16(update), dg = to_device_bf16(g),
         dc = to_device_bf16(c), dt = to_device_bf16(table);
    Tensor tx(dx.p, DType::BF16, {1024, n}), tu(du.p, DType::BF16, {1024, n}),
        tg(dg.p, DType::BF16, {1024}), tc(dc.p, DType::BF16, {1024}),
        tt(dt.p, DType::BF16, {1024, 1024});
    std::vector<double> expected(count);
    int fails = 0;
    ops::raster_position_add(tt, tc, tg, w, h, tx, nullptr);
    for (int t = 0; t < n; t++)
        for (int d = 0; d < 1024; d++) {
            size_t i = t * 1024 + d;
            if (t == 0) {
                expected[i] = double(c[d]) + g[d];
                continue;
            }
            double sx = std::clamp(((t - 1) % w + .5) * 32 / w - .5, 0., 31.),
                   sy = std::clamp(((t - 1) / w + .5) * 32 / h - .5, 0., 31.);
            double z  = 0;
            for (int y = int(sy); y <= int(std::ceil(sy)); y++)
                for (int col = int(sx); col <= int(std::ceil(sx)); col++)
                    z += (1 - std::abs(sx - col)) * (1 - std::abs(sy - y)) *
                         table[(32 * y + col) * 1024 + d];
            expected[i] = x[i] + bf(z);
        }
    // Compare every sum, including cancellation near zero, to the FP64 oracle.
    // Once the interpolant is represented, only a BF16 output rounding remains.
    fails += verify_pointwise("half-pixel positions and CLS", from_device_bf16(dx, count), expected,
                              {1e-8, 1.0 / 256});
    dx      = to_device_bf16(x);
    tx.data = dx.p;
    ops::layer_scale_residual(tu, tg, tx, nullptr);
    for (size_t i = 0; i < count; i++) expected[i] = x[i] + bf(double(update[i]) * g[i % 1024]);
    fails +=
        verify_pointwise("scaled residual", from_device_bf16(dx, count), expected, {1e-8, .00391});
    dx       = to_device_bf16(x);
    tx.data  = dx.p;
    Tensor q = tx.reshape({64, 16, n}), k = tu.reshape({64, 16, n});
    ops::raster_rope(q, k, w, h, nullptr);
    for (int kind : {0, 1}) {
        auto& a = kind ? update : x;
        for (size_t i = 0; i < count; i += 2) {
            int t = i / 1024, pair = i % 64 / 2;
            double theta = (t == 0      ? 0
                            : pair < 16 ? (t - 1) % w + 1
                                        : (t - 1) / w + 1) *
                           std::pow(10000., -(pair % 16) / 16.);
            expected[i]     = a[i] * std::cos(theta) - a[i + 1] * std::sin(theta);
            expected[i + 1] = a[i + 1] * std::cos(theta) + a[i] * std::sin(theta);
        }
        fails += verify_pointwise("axial adjacent pairs", from_device_bf16(kind ? du : dx, count),
                                  expected, {1e-5, .00391});
    }
    dx      = to_device_bf16(x);
    tx.data = dx.p;
    Tensor out(du.p, DType::BF16, {4096, p / 4});
    ops::raster_merge_2x2(tx, w, h, out, nullptr);
    std::vector<double> merged;
    merged.reserve(count - 1024);
    for (int cy = 0; cy < h; cy += 2)
        for (int cx = 0; cx < w; cx += 2)
            for (int dy : {0, 1})
                for (int dd : {0, 1}) {
                    auto first = x.begin() + ((1 + (cy + dy) * w + cx + dd) * 1024);
                    merged.insert(merged.end(), first, first + 1024);
                }
    fails += verify_exact("merge", from_device_bf16(du.p, count - 1024), merged);
    return fails;
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    return run(32, 24) + run(64, 48) != 0;
}
