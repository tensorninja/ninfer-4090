#pragma once

// fq4g32 device codec (fractional Q4, group 32 along the head dimension). The encoder is the
// exact registered formula of include/ninfer/ops/gqa_attention.h; every operation is an explicit
// IEEE round-to-nearest-even intrinsic so contraction cannot change a code or metadata bit.

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::d128 {

inline constexpr int kFq4Group = 32;

struct Fq4GroupMeta {
    __half scale;
    __half offset;
};

// Metadata of one group from its exact FP32 maximum and minimum.
__device__ __forceinline__ Fq4GroupMeta fq4_group_meta(float high, float low) {
    const float difference = __fsub_rn(high, low);
    const float span       = difference > 0.0f ? difference : fabsf(high);
    const float raw_scale  = fmaxf(__fdiv_rn(span, 15.0f), 5.9604644775390625e-08f); // 2^-24
    const __half scale     = __float2half_rn(raw_scale);
    const __half offset    = __float2half_rn(__fdiv_rn(low, __half2float(scale)));
    return {scale, offset};
}

__device__ __forceinline__ unsigned fq4_code(float x, float scale, float offset) {
    const float q = rintf(__fsub_rn(__fdiv_rn(x, scale), offset));
    return static_cast<unsigned>(fminf(fmaxf(q, 0.0f), 15.0f));
}

// Exact FP32 logical value of one code.
__device__ __forceinline__ float fq4_decode(unsigned code, float scale, float offset) {
    return __fmul_rn(__fadd_rn(static_cast<float>(code), offset), scale);
}

} // namespace ninfer::ops::d128
