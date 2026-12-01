#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"

#include "ops/linear_swiglu/q4/q4_linear_swiglu_gemm_mma.cuh"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// WN32 (4 warps) measured against the inherited WN16 on sm_89 with the
// variants bench: +1.3% at T=1024 and +3.4% at T=2048, tied at T=512. The
// sm_120a-tuned WN16 remains correct; this is an Ada occupancy preference.
using GateUpC128Cfg = GemmCfg<64, 128, 64, 64, 32, 2, 1, false, true, true>;

template <class Cfg, bool Full, bool Lora>
void launch_folded(const Tensor& x, const Weight& weight, Tensor& out, const LoraExpand& lora,
                   cudaStream_t stream) {
    constexpr int PM = Cfg::BM / 2;
    const int t      = x.ne[1];
    const dim3 grid(static_cast<unsigned>(div_up(out.ne[0], PM)),
                    static_cast<unsigned>(div_up(t, Cfg::BN)));
    q4_linear_swiglu_mma_split_half_pair_kernel<Cfg, Full, Lora><<<grid, Cfg::THREADS, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), static_cast<__nv_bfloat16*>(out.data),
        out.ne[0], x.ne[0], t, weight.padded_shape[1], lora);
    CUDA_CHECK(cudaGetLastError());
}

template <class Cfg>
void launch_route(const Tensor& x, const Weight& weight, Tensor& out, const LoraExpand* lora,
                  cudaStream_t stream) {
    const bool full = (x.ne[1] % Cfg::BN) == 0;
    for_each_token_slice(x.ne[1], Cfg::BN, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor out_slice     = out.slice(1, offset, count);
        if (lora != nullptr) {
            LoraExpand slice_lora   = *lora;
            slice_lora.token_offset = lora->token_offset + offset;
            if (full) {
                launch_folded<Cfg, true, true>(x_slice, weight, out_slice, slice_lora, stream);
            } else {
                launch_folded<Cfg, false, true>(x_slice, weight, out_slice, slice_lora, stream);
            }
        } else if (full) {
            launch_folded<Cfg, true, false>(x_slice, weight, out_slice, LoraExpand{}, stream);
        } else {
            launch_folded<Cfg, false, false>(x_slice, weight, out_slice, LoraExpand{}, stream);
        }
    });
}

} // namespace

void q4_linear_swiglu_mma_split_half_pair_r32_c128_launch(const Tensor& x, const Weight& weight,
                                                          Tensor& out, const LoraExpand* lora,
                                                          cudaStream_t stream) {
    launch_route<GateUpC128Cfg>(x, weight, out, lora, stream);
}

} // namespace ninfer::ops::detail
