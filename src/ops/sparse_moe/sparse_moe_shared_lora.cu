#include "ops/sparse_moe/sparse_moe_shared_lora.h"

#include "core/device.h"
#include "ops/common/lora_expand.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kIntermediate = 512;
constexpr int kShrinkWarps  = 4;
// Each lane owns two runs of eight activation values: k = 256 h + 8 lane + i.
constexpr int kRuns = kIntermediate / (32 * 8);

__device__ __forceinline__ void load_eight(const float* source, float (&values)[8]) {
    const float4 low  = load_vec<float4>(source);
    const float4 high = load_vec<float4>(source + 4);
    values[0]         = low.x;
    values[1]         = low.y;
    values[2]         = low.z;
    values[3]         = low.w;
    values[4]         = high.x;
    values[5]         = high.y;
    values[6]         = high.z;
    values[7]         = high.w;
}

__device__ __forceinline__ void load_eight(const __nv_bfloat16* source, float (&values)[8]) {
    const uint4 packed  = load_vec<uint4>(source);
    const auto* pairs   = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 value  = __bfloat1622float2(pairs[pair]);
        values[2 * pair]     = value.x;
        values[2 * pair + 1] = value.y;
    }
}

// One CTA per launch column: warp w evaluates ranks w, w + 4, ... of A[a] h for the column's
// adapter a, with an FP32 dot over the 512 activation values.
template <class Activation, SparseMoeShrinkRoute Route>
__global__ __launch_bounds__(kShrinkWarps * 32) void sparse_moe_shared_down_shrink_kernel(
    LoraExpand p, const Activation* __restrict__ activation, std::int64_t token_stride,
    const __nv_bfloat16* __restrict__ a, std::int64_t a_stride, float* __restrict__ shrink,
    const int* __restrict__ route_job_count) {
    if constexpr (Route == SparseMoeShrinkRoute::AdaptiveSmallT) {
        if (*route_job_count >= 0) { return; }
    } else if constexpr (Route == SparseMoeShrinkRoute::AdaptiveGrouped) {
        if (*route_job_count < 0) { return; }
    }
    const int column  = static_cast<int>(blockIdx.x);
    const int adapter = lora_expand_adapter(p, column);
    if (adapter < 0) { return; }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    float h[kRuns][8];
    const Activation* row = activation + column * token_stride;
#pragma unroll
    for (int run = 0; run < kRuns; ++run) { load_eight(row + run * 256 + lane * 8, h[run]); }

    const __nv_bfloat16* plane = a + adapter * a_stride;
    float* out = shrink + static_cast<std::int64_t>(p.token_offset + column) * p.rank;
    for (int rank = warp; rank < p.rank; rank += kShrinkWarps) {
        float sum = 0.0f;
#pragma unroll
        for (int run = 0; run < kRuns; ++run) {
            float w[8];
            load_eight(plane + static_cast<std::int64_t>(rank) * kIntermediate + run * 256 +
                           lane * 8,
                       w);
#pragma unroll
            for (int i = 0; i < 8; ++i) { sum = fmaf(w[i], h[run][i], sum); }
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) { out[rank] = sum; }
    }
}

template <class Activation>
void launch_shrink(const SparseMoeSharedCorrection& lora, const Activation* activation,
                   std::int64_t token_stride, std::int32_t tokens, SparseMoeShrinkRoute route,
                   const int* route_job_count, cudaStream_t stream) {
    if (!lora.down_active || tokens <= 0) {
        throw std::logic_error("sparse_moe: down shrink without an active down site");
    }
    auto* shrink = const_cast<float*>(lora.down.shrink);
    auto launch  = [&]<SparseMoeShrinkRoute Route>() {
        sparse_moe_shared_down_shrink_kernel<Activation, Route>
            <<<tokens, kShrinkWarps * 32, 0, stream>>>(lora.down, activation, token_stride,
                                                       lora.down_a, lora.down_a_stride, shrink,
                                                       route_job_count);
    };
    switch (route) {
    case SparseMoeShrinkRoute::Always:
        launch.template operator()<SparseMoeShrinkRoute::Always>();
        break;
    case SparseMoeShrinkRoute::AdaptiveSmallT:
        launch.template operator()<SparseMoeShrinkRoute::AdaptiveSmallT>();
        break;
    case SparseMoeShrinkRoute::AdaptiveGrouped:
        launch.template operator()<SparseMoeShrinkRoute::AdaptiveGrouped>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void sparse_moe_shared_down_shrink_launch(const SparseMoeSharedCorrection& lora, const float* activation,
                                          std::int64_t token_stride, std::int32_t tokens,
                                          SparseMoeShrinkRoute route, const int* route_job_count,
                                          cudaStream_t stream) {
    launch_shrink(lora, activation, token_stride, tokens, route, route_job_count, stream);
}

void sparse_moe_shared_down_shrink_launch(const SparseMoeSharedCorrection& lora,
                                          const __nv_bfloat16* activation,
                                          std::int64_t token_stride, std::int32_t tokens,
                                          SparseMoeShrinkRoute route, const int* route_job_count,
                                          cudaStream_t stream) {
    launch_shrink(lora, activation, token_stride, tokens, route, route_job_count, stream);
}

} // namespace ninfer::ops::detail
