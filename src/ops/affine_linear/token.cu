#include "checks.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops {
namespace affine {

using B = __nv_bfloat16;

struct alignas(16) Values {
    B x[8];
};

template <bool Max>
__device__ __forceinline__ float reduce(float x, float* scratch) {
    const int lane = threadIdx.x % 32;
    x              = Max ? warp_max(x) : warp_sum(x);
    if (!lane) { scratch[threadIdx.x / 32] = x; }
    __syncthreads();
    x = lane < blockDim.x / 32 ? scratch[lane] : 0.f;
    return Max ? warp_max(x) : warp_sum(x);
}

enum class Source { Direct, Norm, PostNorm, SwiGLU, Gate };

// A warp owns a complete 256-element group. For the wide intermediate each
// warp owns three, keeping all BF16 boundaries in registers across the amax.
template <Source S, int Groups>
__global__ void encode(const B* x, const B* other, B* bf16, float eps, float shift,
                       signed char* codes, half* scales, int* sums) {
    __shared__ float scratch[2][32];
    const int t        = blockIdx.x;
    const size_t start = (size_t(t) * Groups * blockDim.x + threadIdx.x) * 8;
    Values values[Groups];
    float sq = 0.f;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const auto i = start + g * blockDim.x * 8;
        values[g]    = load_vec<Values>(x + i);
        if constexpr (S == Source::Norm || S == Source::PostNorm) {
#pragma unroll
            for (B b : values[g].x) { sq += float(b) * float(b); }
        } else if constexpr (S != Source::Direct) {
            const Values y = load_vec<Values>(other + i);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = values[g].x[j], b = y.x[j];
                values[g].x[j] =
                    S == Source::Gate ? a / (1.f + expf(-b)) : (a / (1.f + expf(-a))) * b;
            }
        }
    }
    if constexpr (S == Source::Norm || S == Source::PostNorm) {
        const float inv = rsqrtf(reduce<false>(sq, scratch[0]) / (Groups * blockDim.x * 8) + eps);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const Values w = load_vec<Values>(other + (g * blockDim.x + threadIdx.x) * 8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const B scale  = __float2bfloat16_rn(shift + float(w.x[j]));
                values[g].x[j] = float(values[g].x[j]) * inv * float(scale);
            }
        }
    }
    if constexpr (S == Source::PostNorm) {
        static_assert(Groups == 1);
        Values residual = load_vec<Values>(bf16 + start);
#pragma unroll
        for (int j = 0; j < 8; ++j) { residual.x[j] += values[0].x[j]; }
        store_vec(bf16 + start, residual);
        return;
    }
    float peak = 0.f;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        if (bf16) { store_vec(bf16 + start + g * blockDim.x * 8, values[g]); }
#pragma unroll
        for (B b : values[g].x) { peak = fmaxf(peak, fabsf(float(b))); }
    }
    const half s =
        __float2half_rn(fmaxf(__fdiv_rn(reduce<true>(peak, scratch[1]), 127.f), 0x1p-24f));
    if (!threadIdx.x) { scales[t] = s; }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        unsigned long long bytes = 0;
        int sum                  = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int a =
                max(-127, min(127, __float2int_rn(__fdiv_rn(float(values[g].x[j]), float(s)))));
            bytes |= static_cast<unsigned long long>(a & 255) << (j * 8);
            sum += a;
        }
        store_vec(codes + start + g * blockDim.x * 8, bytes);
        sum = __reduce_add_sync(0xffffffff, sum);
        if (threadIdx.x % 32 == 0) {
            sums[(g * blockDim.x + threadIdx.x) / 32 * size_t(gridDim.x) + t] = sum;
        }
    }
}

template <Source S>
void produce(const Tensor& x, const Tensor& other, TokenInt8 out, Tensor* bf16, float eps,
             float shift, cudaStream_t stream) {
    const int k = x.ne[0], t = x.ne[1];
    matrix(x, DType::BF16, k, t);
    token(out, k, t);
    if constexpr (S != Source::Direct) { matrix(other, DType::BF16, k, S == Source::Norm ? 1 : t); }
    if (bf16) { matrix(*bf16, DType::BF16, k, t); }
    const auto launch = [&]<int Groups>() {
        encode<S, Groups><<<t, k / (Groups * 8), 0, stream>>>(
            static_cast<const B*>(x.data), static_cast<const B*>(other.data),
            bf16 ? static_cast<B*>(bf16->data) : nullptr, eps, shift,
            static_cast<signed char*>(out.codes.data), static_cast<half*>(out.scales.data),
            static_cast<int*>(out.sums.data));
    };
    if (k == 19968) {
        launch.template operator()<3>();
    } else {
        launch.template operator()<1>();
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Normalize>
__global__ void gather(const int* ids, const unsigned* codes, const half2* params, B* out) {
    constexpr int width   = 6656;
    const size_t row      = ids[blockIdx.x];
    const int i           = threadIdx.x;
    const unsigned packed = codes[row * (width / 8) + i];
    const float2 p        = __half22float2(params[row * (width / 256) + i / 32]);
    Values result;
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const B b   = (float((packed >> (4 * j)) & 15) + p.y) * p.x;
        result.x[j] = b;
        sq += float(b) * float(b);
    }
    if constexpr (Normalize) {
        __shared__ float scratch[32];
        const float inv = rsqrtf(reduce<false>(sq, scratch) / width + 1.e-5f);
#pragma unroll
        for (B& b : result.x) { b = float(b) * inv; }
    }
    store_vec(out + size_t(blockIdx.x) * width + i * 8, result);
}
} // namespace affine

void quantize_token_int8(const Tensor& x, TokenInt8 out, cudaStream_t stream) {
    affine::produce<affine::Source::Direct>(x, {}, out, nullptr, 0, 0, stream);
}

void rmsnorm_token_int8(const Tensor& x, const Tensor& w, float eps, bool centered, TokenInt8 out,
                        Tensor* bf16, cudaStream_t stream) {
    affine::require(eps > 0 && std::isfinite(eps),
                    "token RMSNorm: epsilon must be positive and finite");
    affine::produce<affine::Source::Norm>(x, w, out, bf16, eps, centered ? 1.f : 0.f, stream);
}

void centered_rmsnorm_add(const Tensor& x, const Tensor& w, float eps, Tensor& residual,
                          cudaStream_t stream) {
    using namespace affine;
    require(eps > 0 && std::isfinite(eps), "post RMSNorm: epsilon must be positive and finite");
    const int t = x.ne[1];
    matrix(x, DType::BF16, 6656, t);
    matrix(w, DType::BF16, 6656, 1);
    matrix(residual, DType::BF16, 6656, t);
    encode<Source::PostNorm, 1><<<t, 6656 / 8, 0, stream>>>(
        static_cast<const B*>(x.data), static_cast<const B*>(w.data),
        static_cast<B*>(residual.data), eps, 1.f, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void swiglu_token_int8(const Tensor& gate, const Tensor& up, TokenInt8 out, Tensor* bf16,
                       cudaStream_t stream) {
    affine::produce<affine::Source::SwiGLU>(gate, up, out, bf16, 0, 0, stream);
}

void sigmoid_gate_token_int8(const Tensor& attention, const Tensor& gate, TokenInt8 out,
                             Tensor* bf16, cudaStream_t stream) {
    affine::produce<affine::Source::Gate>(attention, gate, out, bf16, 0, 0, stream);
}

void fractional_embedding(const Tensor& ids, const Weight& table, bool normalize, Tensor& out,
                          cudaStream_t stream) {
    using namespace affine;
    check_weight(table, 6656, QType::Q4G256_F16SO, QuantLayout::AffineRow);
    matrix(ids, DType::I32, ids.ne[0], 1, 4);
    matrix(out, DType::BF16, 6656, ids.ne[0]);
    auto kernel = normalize ? gather<true> : gather<false>;
    kernel<<<ids.ne[0], 6656 / 8, 0, stream>>>(
        static_cast<const int*>(ids.data), static_cast<const unsigned*>(table.qdata),
        static_cast<const half2*>(table.scales), static_cast<B*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
