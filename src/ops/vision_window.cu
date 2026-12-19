#include "ninfer/ops/vision_window.h"
#include "core/device.h"

#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {
__global__ void gather(const std::uint8_t* src, const int* order, __nv_bfloat16* dst) {
    src += order[blockIdx.x] * 1176;
    dst += blockIdx.x * 1176;
    for (int i = threadIdx.x; i < 1176; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(float(src[i]) * (2.f / 255.f) - 1.f);
    }
}

__global__ void shuffle(const unsigned short* src, const int* indices, ushort4* dst) {
    indices += 4 * blockIdx.x;
    const auto* a = src + 1536 * indices[0];
    const auto* b = src + 1536 * indices[1];
    const auto* c = src + 1536 * indices[2];
    const auto* d = src + 1536 * indices[3];
    dst += 1536 * blockIdx.x;
#pragma unroll
    for (int i = threadIdx.x; i < 1536; i += 256) { dst[i] = make_ushort4(a[i], b[i], c[i], d[i]); }
}

void check(const Tensor& x, DType type, int d, int n) {
    if (x.dtype != type || !x.data || !x.is_contiguous() || x.ne[0] != d || x.ne[1] != n ||
        x.ne[2] != 1 || x.ne[3] != 1 || n <= 0) {
        throw std::invalid_argument("invalid Vision window tensor");
    }
}
} // namespace

void vision_window_gather(const Tensor& patches, const Tensor& order, Tensor& out,
                          cudaStream_t stream) {
    const int p = patches.ne[1];
    check(patches, DType::U8, 1176, p);
    check(order, DType::I32, p, 1);
    check(out, DType::BF16, 1176, p);
    gather<<<p, 256, 0, stream>>>(static_cast<const std::uint8_t*>(patches.data),
                                  static_cast<const int*>(order.data),
                                  static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void vision_window_shuffle(const Tensor& x, const Tensor& indices, Tensor& out,
                           cudaStream_t stream) {
    const int n = x.ne[1] / 4;
    check(x, DType::BF16, 1536, 4 * n);
    check(indices, DType::I32, 4, n);
    check(out, DType::BF16, 6144, n);
    if ((reinterpret_cast<std::uintptr_t>(out.data) | reinterpret_cast<std::uintptr_t>(x.data)) %
        8) {
        throw std::invalid_argument("unaligned Vision shuffle");
    }
    shuffle<<<n, 256, 0, stream>>>(static_cast<const unsigned short*>(x.data),
                                   static_cast<const int*>(indices.data),
                                   static_cast<ushort4*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
