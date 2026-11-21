#include "ops/launcher/spatial_grid.h"
#include "ops/kernel/spatial_grid.cuh"
#include "core/device.h"

namespace ninfer::ops::detail {
namespace {
SpatialBf* ptr(const Tensor& t) { return static_cast<SpatialBf*>(t.data); }
} // namespace

void position_launch(const Tensor& t, const Tensor& c, const Tensor& cp, int w, int h, Tensor& x,
                     cudaStream_t s) {
    raster_position_kernel<<<dim3(w * h + 1, 4), 256, 0, s>>>(ptr(t), ptr(c), ptr(cp), w, h,
                                                              ptr(x));
    CUDA_CHECK(cudaGetLastError());
}

void raster_rope_launch(Tensor& q, Tensor& k, int w, int h, cudaStream_t s) {
    raster_rope_kernel<<<w * h, 512, 0, s>>>(ptr(q), ptr(k), w);
    CUDA_CHECK(cudaGetLastError());
}

void merge_launch(const Tensor& x, int w, int h, Tensor& out, cudaStream_t s) {
    raster_merge_kernel<<<dim3(w * h / 4, 4), 128, 0, s>>>(ptr(x), w, ptr(out));
    CUDA_CHECK(cudaGetLastError());
}

void layer_scale_launch(const Tensor& u, const Tensor& g, Tensor& x, cudaStream_t s) {
    layer_scale_kernel<<<dim3(x.ne[1], 4), 256, 0, s>>>(ptr(u), ptr(g), ptr(x));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
