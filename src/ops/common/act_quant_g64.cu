#include "ops/common/act_quant_g64.h"

#include "ops/common/int8_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kActQuantThreads       = 256;
inline constexpr int kActQuantLanesPerGroup = 8; // eight channels per lane

// Eight lanes own one (token, 64-channel group). Lane i of the octet loads channels 8i .. 8i + 7
// with one 16-byte load; in the lane order of int8_mma.cuh those channels are two 4-byte words of
// the group: the even channels are word (i & 1) * 8 + (i >> 1) and the odd channels the word four
// further on.
//
// Unit order. While the activation is L2-resident, consecutive octets take consecutive tokens of
// one group, so a warp stores four adjacent scales at xs[unit]. Once it is not, the strided token
// rows cost DRAM locality and consecutive octets take consecutive groups of one token, streaming
// the activation in address order. Both orders compute every (token, group) identically.
//
// Measured on RTX 4090 against one warp per unit: 1.4-2.3x at T = 1024..4096 for k = 5120 and 6144
// and at T = 1024 for k = 17408; the group order matches it at k = 17408, T = 2048 and 4096, where
// the token order lost 3-11%.
inline constexpr std::int64_t kActQuantTokenOrderMaxBytes = 48ll << 20;

namespace {

__device__ __forceinline__ std::uint32_t pack_codes(int c0, int c1, int c2, int c3) {
    return (static_cast<std::uint32_t>(c0) & 0xFFu) |
           ((static_cast<std::uint32_t>(c1) & 0xFFu) << 8) |
           ((static_cast<std::uint32_t>(c2) & 0xFFu) << 16) |
           (static_cast<std::uint32_t>(c3) << 24);
}

template <bool TokenOrder>
__global__ __launch_bounds__(kActQuantThreads) void act_quant_g64_kernel(
    const __nv_bfloat16* __restrict__ x, std::int8_t* __restrict__ xq, float* __restrict__ xs,
    std::int32_t k, std::int32_t cols, std::int32_t padded_k, std::int32_t units) {
    const int thread =
        static_cast<int>(blockIdx.x) * kActQuantThreads + static_cast<int>(threadIdx.x);
    const int part = thread & (kActQuantLanesPerGroup - 1);
    // Every octet stays converged for the shuffles; a unit past the end only skips its stores.
    const int unit     = min(thread / kActQuantLanesPerGroup, units - 1);
    const bool live    = thread / kActQuantLanesPerGroup < units;
    const int n_groups = padded_k / kInt8ActGroupK;
    const int major    = TokenOrder ? cols : n_groups;
    const int outer    = unit / major;
    const int inner    = unit - outer * major;
    const int group    = TokenOrder ? outer : inner;
    const int col      = TokenOrder ? inner : outer;
    const int k0       = group * kInt8ActGroupK + part * 8;

    float v[8];
    if ((k & 7) == 0 && k0 + 8 <= k) {
        const uint4 raw =
            *reinterpret_cast<const uint4*>(&x[static_cast<std::int64_t>(col) * k + k0]);
        const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i]     = __uint_as_float(words[i] << 16);
            v[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = k0 + i < k ? __bfloat162float(x[static_cast<std::int64_t>(col) * k + k0 + i])
                              : 0.0f;
        }
    }

    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { m = fmaxf(m, fabsf(v[i])); }
#pragma unroll
    for (int off = kActQuantLanesPerGroup / 2; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }

    const float scale = m > 0.0f ? m / kInt8ActMax : 0.0f;
    const float inv   = m > 0.0f ? kInt8ActMax / m : 0.0f;

    int c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { c[i] = int8_quantize_rn(v[i] * inv); }
    if (!live) { return; }

    auto* dst = reinterpret_cast<std::uint32_t*>(xq + static_cast<std::int64_t>(col) * padded_k +
                                                 group * kInt8ActGroupK);
    const int word = (part & 1) * 8 + (part >> 1);
    dst[word]      = pack_codes(c[0], c[2], c[4], c[6]);
    dst[word + 4]  = pack_codes(c[1], c[3], c[5], c[7]);
    if (part == 0) { xs[static_cast<std::int64_t>(group) * cols + col] = scale; }
}

} // namespace

void act_quant_g64_launch(const __nv_bfloat16* x, std::int8_t* xq, float* xs, std::int32_t k,
                          std::int32_t cols, std::int32_t padded_k, cudaStream_t stream) {
    const std::int32_t units = padded_k / kInt8ActGroupK * cols;
    const std::int64_t lanes = static_cast<std::int64_t>(units) * kActQuantLanesPerGroup;
    const int blocks         = static_cast<int>((lanes + kActQuantThreads - 1) / kActQuantThreads);
    const std::int64_t bytes = static_cast<std::int64_t>(k) * cols * sizeof(__nv_bfloat16);
    if (bytes <= kActQuantTokenOrderMaxBytes) {
        act_quant_g64_kernel<true>
            <<<blocks, kActQuantThreads, 0, stream>>>(x, xq, xs, k, cols, padded_k, units);
    } else {
        act_quant_g64_kernel<false>
            <<<blocks, kActQuantThreads, 0, stream>>>(x, xq, xs, k, cols, padded_k, units);
    }
}

} // namespace ninfer::ops::detail
