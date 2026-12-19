// ninfer::ops - qk_rmsnorm_rope validation, launch and kernel.
#include "ninfer/ops/qk_rmsnorm_rope.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim = 128;
constexpr int kPairs   = 64;
constexpr int kQHeads  = 32;
constexpr int kKHeads  = 2;
constexpr int kWarps   = 8;

struct Frequencies {
    float f[kPairs];
};

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void __launch_bounds__(kWarps * 32)
    qk_rmsnorm_rope_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                           const std::int32_t* __restrict__ positions, float eps,
                           float q_multiplier, bool rope, const Frequencies frequencies) {
    __shared__ float cosine[kPairs];
    __shared__ float sine[kPairs];
    const int column = static_cast<int>(blockIdx.x);
    if (rope) {
        if (threadIdx.x < kPairs) {
            const float angle =
                __fmul_rn(static_cast<float>(positions[column]), frequencies.f[threadIdx.x]);
            float s, c;
            sincosf(angle, &s, &c);
            cosine[threadIdx.x] = c;
            sine[threadIdx.x]   = s;
        }
        __syncthreads();
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    for (int head = warp; head < kQHeads + kKHeads; head += kWarps) {
        const bool is_q = head < kQHeads;
        __nv_bfloat16* row =
            is_q ? q + (static_cast<std::int64_t>(column) * kQHeads + head) * kHeadDim
                 : k + (static_cast<std::int64_t>(column) * kKHeads + (head - kQHeads)) * kHeadDim;
        uint2 raw                  = *reinterpret_cast<const uint2*>(row + 4 * lane);
        const __nv_bfloat162* pair = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float x[4] = {__low2float(pair[0]), __high2float(pair[0]), __low2float(pair[1]),
                      __high2float(pair[1])};
        float sum  = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        }
        // Correctly rounded FP32 steps: the BF16 rounding of n is an observable seam.
        const float inverse =
            __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(sum, static_cast<float>(kHeadDim)), eps)));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = bf16_round(x[i] * inverse);
            if (is_q) { x[i] = bf16_round(x[i] * q_multiplier); }
        }
        if (rope) {
            const bool first_half = lane < 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float partner = __shfl_xor_sync(0xffffffffu, x[i], 16);
                const int index     = (4 * lane + i) & (kPairs - 1);
                const float c = cosine[index], s = sine[index];
                x[i] = first_half ? x[i] * c - partner * s : x[i] * c + partner * s;
            }
        }
        __nv_bfloat162 out[2]                     = {__floats2bfloat162_rn(x[0], x[1]),
                                                     __floats2bfloat162_rn(x[2], x[3])};
        *reinterpret_cast<uint2*>(row + 4 * lane) = *reinterpret_cast<const uint2*>(out);
    }
}

std::int64_t columns_of(const Tensor& tensor, std::int32_t heads, const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != kHeadDim || tensor.ne[1] != heads ||
        !tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string("qk_rmsnorm_rope: invalid ") + name);
    }
    return static_cast<std::int64_t>(tensor.ne[2]) * tensor.ne[3];
}

} // namespace

void qk_rmsnorm_rope(const Tensor& positions, float eps, float q_multiplier, float rope_theta,
                     Tensor& q, Tensor& k, cudaStream_t stream) {
    const std::int64_t columns = columns_of(q, kQHeads, "q");
    if (columns_of(k, kKHeads, "k") != columns || columns < 1 ||
        columns > std::int64_t{0x7fffffff}) {
        throw std::invalid_argument("qk_rmsnorm_rope: q and k column counts differ");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps) || !std::isfinite(q_multiplier) ||
        !std::isfinite(rope_theta) || rope_theta < 0.0f) {
        throw std::invalid_argument("qk_rmsnorm_rope: invalid eps, multiplier or theta");
    }
    const bool rope = rope_theta > 0.0f;
    Frequencies frequencies{};
    if (rope) {
        if (positions.dtype != DType::I32 || positions.numel() != columns ||
            !positions.is_contiguous() || positions.data == nullptr) {
            throw std::invalid_argument("qk_rmsnorm_rope: positions must be contiguous I32 [N]");
        }
        for (int i = 0; i < kPairs; ++i) {
            const float exponent = static_cast<float>(2 * i) / static_cast<float>(kHeadDim);
            const auto power     = static_cast<float>(
                std::pow(static_cast<double>(rope_theta), static_cast<double>(exponent)));
            frequencies.f[i] = 1.0f / power;
        }
    }
    qk_rmsnorm_rope_kernel<<<static_cast<unsigned>(columns), kWarps * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<const std::int32_t*>(positions.data), eps, q_multiplier, rope, frequencies);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
