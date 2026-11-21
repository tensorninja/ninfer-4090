// Implements: include/ninfer/ops/short_conv.h
// Launch policy: one thread per channel pair, a 2-D grid over (channel pairs, token runs) for the
// sequence forms and (channel pairs, rows) for the snapshot forms. A sequence call that needs more
// than one run writes the new state with a second launch so an aliased state is read first.
#include "ops/launcher/short_conv.h"

#include "ops/common/math.h"
#include "ops/kernel/short_conv.cuh"
#include "core/device.h" // CUDA_CHECK

namespace ninfer::ops::detail {
namespace {

const __nv_bfloat16* bf16_or_null(const Tensor* t) {
    return t == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(t->data);
}

ShortConvArgs make_args(const ShortConvLaunch& l, bool dynamic) {
    ShortConvArgs a{};
    a.x           = static_cast<const __nv_bfloat16*>(l.x->data);
    a.x_stride    = l.x->nb[1] / 2;
    a.weight      = static_cast<const __nv_bfloat16*>(l.weight->data);
    a.taps        = dynamic ? static_cast<const __nv_bfloat16*>(l.taps->data) : nullptr;
    a.taps_stride = dynamic ? l.taps->nb[1] / 2 : 0;
    a.head_dim    = l.head_dim;
    a.residual    = bf16_or_null(l.residual);
    a.addend      = bf16_or_null(l.addend);
    a.out         = static_cast<__nv_bfloat16*>(l.out->data);
    a.C           = l.x->ne[0];
    a.T           = l.tokens;
    return a;
}

template <bool Dynamic>
void sequence(const ShortConvArgs& a, cudaStream_t stream) {
    const unsigned pair_blocks = div_up(a.C / 2, kShortConvThreads);
    const dim3 grid(pair_blocks, static_cast<unsigned>(div_up(a.T, kShortConvRun)));
    if (a.addend != nullptr) {
        short_conv_sequence_kernel<Dynamic, true><<<grid, kShortConvThreads, 0, stream>>>(a);
    } else {
        short_conv_sequence_kernel<Dynamic, false><<<grid, kShortConvThreads, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    if (!a.write_state) {
        short_conv_state_kernel<<<pair_blocks, kShortConvThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool Dynamic>
void snapshot(const ShortConvArgs& a, int rows, cudaStream_t stream) {
    const dim3 grid(div_up(a.C / 2, kShortConvThreads), static_cast<unsigned>(rows));
    if (a.addend != nullptr) {
        short_conv_snapshot_kernel<Dynamic, true><<<grid, kShortConvThreads, 0, stream>>>(a);
    } else {
        short_conv_snapshot_kernel<Dynamic, false><<<grid, kShortConvThreads, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void short_conv_sequence_launch(const ShortConvLaunch& l, bool dynamic, cudaStream_t stream) {
    ShortConvArgs a = make_args(l, dynamic);
    a.state_in      = static_cast<const __nv_bfloat16*>(l.state_in->data);
    a.state_out     = static_cast<__nv_bfloat16*>(l.state_out->data);
    a.write_state   = a.T <= kShortConvRun;
    if (dynamic) {
        sequence<true>(a, stream);
    } else {
        sequence<false>(a, stream);
    }
}

void short_conv_snapshot_launch(const ShortConvLaunch& l, bool dynamic, cudaStream_t stream) {
    ShortConvArgs a  = make_args(l, dynamic);
    a.states         = static_cast<__nv_bfloat16*>(l.states->data);
    a.valid_columns  = l.valid_columns->data == nullptr
                           ? nullptr
                           : static_cast<const std::int32_t*>(l.valid_columns->data);
    a.initial_slots  = static_cast<const std::int32_t*>(l.initial_slots->data);
    a.base_slots     = static_cast<const std::int32_t*>(l.base_slots->data);
    if (dynamic) {
        snapshot<true>(a, l.rows, stream);
    } else {
        snapshot<false>(a, l.rows, stream);
    }
}

} // namespace ninfer::ops::detail
