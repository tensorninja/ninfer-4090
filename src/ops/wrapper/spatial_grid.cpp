#include "ops/launcher/spatial_grid.h"
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {
int patches(int w, int h) {
    if (w <= 0 || h <= 0 || int64_t(w) * h >= std::numeric_limits<int>::max())
        throw std::invalid_argument("raster: invalid extent");
    return w * h;
}

void check(const Tensor& x, int d, int t = 1, int z = 1) {
    if (x.dtype != DType::BF16 || !x.data || reinterpret_cast<uintptr_t>(x.data) % 16 ||
        !x.is_contiguous() || x.ne[0] != d || x.ne[1] != t || x.ne[2] != z || x.ne[3] != 1 ||
        t <= 0)
        throw std::invalid_argument("raster: invalid BF16 tensor");
}
} // namespace

void raster_position_add(const Tensor& t, const Tensor& c, const Tensor& cp, int w, int h,
                         Tensor& x, cudaStream_t s) {
    check(x, 1024, 1 + patches(w, h));
    check(t, 1024, 1024);
    check(c, 1024);
    check(cp, 1024);
    detail::position_launch(t, c, cp, w, h, x, s);
}

void raster_rope(Tensor& q, Tensor& k, int w, int h, cudaStream_t s) {
    int n = 1 + patches(w, h);
    check(q, 64, 16, n);
    check(k, 64, 16, n);
    detail::raster_rope_launch(q, k, w, h, s);
}

void raster_merge_2x2(const Tensor& x, int w, int h, Tensor& out, cudaStream_t s) {
    int n = patches(w, h);
    if ((w | h) & 1) throw std::invalid_argument("merge: odd extent");
    check(x, 1024, n + 1);
    check(out, 4096, n / 4);
    detail::merge_launch(x, w, h, out, s);
}

void layer_scale_residual(const Tensor& u, const Tensor& g, Tensor& x, cudaStream_t s) {
    check(x, 1024, x.ne[1]);
    check(u, 1024, x.ne[1]);
    check(g, 1024);
    detail::layer_scale_launch(u, g, x, s);
}
} // namespace ninfer::ops
