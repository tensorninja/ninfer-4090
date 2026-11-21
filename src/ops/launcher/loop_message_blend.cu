// Implements: include/ninfer/ops/loop_message_blend.h
// Launch policy: T*S > 512 is the fused grid (ceil(T/8), S) of 256-thread CTAs with
// loop_blend_smem_bytes(D) dynamic shared memory (opted in once per process); T*S <= 512 is the
// split route (down, gate, norm), faster up to that row count on RTX 4090 at D=2304. Both
// evaluate the kernel header's canonical arithmetic. Streams reach the kernels as per-stream
// base pointers in the argument block.
#include "ops/launcher/loop_message_blend.h"

#include "ops/common/math.h"
#include "ops/kernel/loop_message_blend.cuh"
#include "core/device.h" // CUDA_CHECK

namespace ninfer::ops::detail {

void loop_message_blend_launch(std::span<const LoopMessageBlendStream> streams, float pair_eps,
                               float norm_eps, cudaStream_t stream) {
    const int D                = streams[0].message.ne[0];
    const int T                = streams[0].message.ne[1];
    const int S                = static_cast<int>(streams.size());
    const std::size_t smem = loop_blend_smem_bytes(D);
    static const bool opted_in = [] {
        CUDA_CHECK(cudaFuncSetAttribute(loop_message_blend_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(loop_blend_smem_bytes(2304))));
        return true;
    }();
    (void)opted_in;

    static_assert(kLoopBlendMaxStreams == kLoopMessageBlendMaxStreams);
    LoopBlendArgs args{};
    for (int s = 0; s < S; ++s) {
        const LoopMessageBlendStream& in = streams[static_cast<std::size_t>(s)];
        args.dest[s]                     = static_cast<const float*>(in.dest.data);
        args.message[s]                  = static_cast<float*>(in.message.data);
        args.down[s]                     = static_cast<const __nv_bfloat16*>(in.down.data);
        args.gain[s]                     = static_cast<const __nv_bfloat16*>(in.gain.data);
        args.forget[s]                   = static_cast<const __nv_bfloat16*>(in.forget.data);
        args.norm_weight[s]              = static_cast<const __nv_bfloat16*>(in.norm_weight.data);
        args.out[s]                      = static_cast<__nv_bfloat16*>(in.out.data);
    }
    args.D        = D;
    args.T        = T;
    args.pair_eps = pair_eps;
    args.norm_eps = norm_eps;

    const auto tiles = static_cast<unsigned>(div_up(T, kLoopBlendTokens));
    if (T * S > kLoopBlendSplitMaxRows) {
        loop_message_blend_kernel<<<dim3(tiles, S), kLoopBlendThreads, smem, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    loop_message_blend_down_kernel<<<dim3(tiles, S, 2 * D / kLoopBlendKSlice),
                                     kLoopBlendDownThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    loop_message_blend_gate_kernel<<<dim3(D / kLoopBlendSliceRows, S, tiles), kLoopBlendThreads, 0,
                                     stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    loop_message_blend_norm_kernel<<<dim3(T, S), kLoopBlendThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
