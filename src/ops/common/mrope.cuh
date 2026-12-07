#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops {

// Text partial MRoPE: the three planes hold T/H/W coordinates. Sections
// [11,11,10] interleave their 32 pairs; they do not concatenate three bands.
__device__ __forceinline__ void text_mrope_sincos(const std::int32_t* positions, int tokens,
                                                  int token, int pair, float frequency, float* sine,
                                                  float* cosine) {
    const auto offset = static_cast<std::int64_t>(pair % 3) * tokens + token;
    sincosf(static_cast<float>(positions[offset]) * frequency, sine, cosine);
}

// Qwen4's fixed R64/theta=1e7 frequencies: first round theta^(i/32)
// to FP32, THEN take its FP32 reciprocal. Directly rounding the negative
// power differs by one ulp in 15 pairs, observable in long-context phases.
static __device__ __constant__ float kReciprocalPowerInvFrequency[32] = {1.f,
                                                                         .604296386f,
                                                                         .365174145f,
                                                                         .220673397f,
                                                                         .133352146f,
                                                                         .0805842131f,
                                                                         .0486967526f,
                                                                         .0294272732f,
                                                                         .0177827943f,
                                                                         .0107460786f,
                                                                         .00649381662f,
                                                                         .0039241896f,
                                                                         .00237137382f,
                                                                         .00143301266f,
                                                                         .000865964335f,
                                                                         .000523299095f,
                                                                         .000316227786f,
                                                                         .0001910953f,
                                                                         .000115478193f,
                                                                         6.97830546e-5f,
                                                                         4.21696532e-5f,
                                                                         2.54829665e-5f,
                                                                         1.53992642e-5f,
                                                                         9.3057206e-6f,
                                                                         5.62341347e-6f,
                                                                         3.39820826e-6f,
                                                                         2.0535249e-6f,
                                                                         1.24093776e-6f,
                                                                         7.49894241e-7f,
                                                                         4.53158378e-7f,
                                                                         2.73841977e-7f,
                                                                         1.65481708e-7f};

__device__ __forceinline__ void text_mrope_bf16(const std::int32_t* positions, int tokens,
                                                int token, int pair, __nv_bfloat16& c,
                                                __nv_bfloat16& s) {
    float sine, cosine;
    text_mrope_sincos(positions, tokens, token, pair, kReciprocalPowerInvFrequency[pair], &sine,
                      &cosine);
    c = __float2bfloat16(cosine);
    s = __float2bfloat16(sine);
}
} // namespace ninfer::ops
