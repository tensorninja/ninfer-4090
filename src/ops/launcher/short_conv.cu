// Implements: include/ninfer/ops/short_conv.h
// Launch policy: one thread per channel pair, a grid over (channel pairs, token runs) for the
// sequence forms and (channel pairs, rows, streams) for the snapshot forms. A sequence call that
// needs more than one run writes the new state with a second launch so an aliased state is read
// first.
#include "ops/launcher/short_conv.h"

#include "ops/common/math.h"
#include "ops/kernel/short_conv.cuh"
#include "core/device.h" // CUDA_CHECK

namespace ninfer::ops::detail {
namespace {

const __nv_bfloat16* bf16_or_null(const Tensor& t) {
    return static_cast<const __nv_bfloat16*>(t.data);
}

ShortConvStreamArgs stream_args(const Tensor& x, const Tensor& weight, const Tensor& taps,
                                const Tensor& residual, const Tensor& addend, const Tensor& out,
                                bool dynamic) {
    ShortConvStreamArgs a{};
    a.x           = static_cast<const __nv_bfloat16*>(x.data);
    a.x_stride    = x.nb[1] / 2;
    a.weight      = static_cast<const __nv_bfloat16*>(weight.data);
    a.taps        = dynamic ? static_cast<const __nv_bfloat16*>(taps.data) : nullptr;
    a.taps_stride = dynamic ? taps.nb[1] / 2 : 0;
    a.residual    = bf16_or_null(residual);
    a.addend      = bf16_or_null(addend);
    a.out         = static_cast<__nv_bfloat16*>(out.data);
    return a;
}

template <bool Dynamic>
void sequence(const ShortConvArgs& a, cudaStream_t stream) {
    const unsigned pair_blocks = div_up(a.C / 2, kShortConvThreads);
    const dim3 grid(pair_blocks, static_cast<unsigned>(div_up(a.T, kShortConvRun)));
    if (a.stream[0].addend != nullptr) {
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
void snapshot(const ShortConvArgs& a, int rows, int streams, cudaStream_t stream) {
    const dim3 grid(div_up(a.C / 2, kShortConvThreads), static_cast<unsigned>(rows),
                    static_cast<unsigned>(streams));
    if (a.stream[0].addend != nullptr) {
        short_conv_snapshot_kernel<Dynamic, true><<<grid, kShortConvThreads, 0, stream>>>(a);
    } else {
        short_conv_snapshot_kernel<Dynamic, false><<<grid, kShortConvThreads, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Dynamic>
void segmented(const ShortConvArgs& a, int streams, cudaStream_t stream) {
    const dim3 grid(div_up(a.C / 2, kShortConvThreads),
                    static_cast<unsigned>(div_up(a.T, kShortConvRun)),
                    static_cast<unsigned>(streams));
    if (a.stream[0].addend != nullptr) {
        short_conv_segmented_kernel<Dynamic, true><<<grid, kShortConvThreads, 0, stream>>>(a);
    } else {
        short_conv_segmented_kernel<Dynamic, false><<<grid, kShortConvThreads, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void short_conv_sequence_launch(const ShortConvLaunch& l, bool dynamic, cudaStream_t stream) {
    ShortConvArgs a{};
    a.stream[0] = stream_args(*l.x, *l.weight, dynamic ? *l.taps : Tensor(), *l.residual, *l.addend,
                              *l.out, dynamic);
    a.head_dim  = l.head_dim;
    a.C         = l.x->ne[0];
    a.T         = l.x->ne[1];
    a.state_in  = static_cast<const __nv_bfloat16*>(l.state_in->data);
    a.state_out = static_cast<__nv_bfloat16*>(l.state_out->data);
    a.write_state = a.T <= kShortConvRun;
    if (dynamic) {
        sequence<true>(a, stream);
    } else {
        sequence<false>(a, stream);
    }
}

void short_conv_snapshot_launch(std::span<const ShortConvSnapshotStream> streams,
                                std::int32_t head_dim, const Tensor& valid_columns,
                                const Tensor& initial_slots, const Tensor& base_slots, bool dynamic,
                                cudaStream_t stream) {
    static_assert(kShortConvMaxStreams == kShortConvSnapshotMaxStreams);
    ShortConvArgs a{};
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const ShortConvSnapshotStream& s = streams[i];
        a.stream[i] = stream_args(s.x, s.weight, s.taps, s.residual, s.addend, s.out, dynamic);
        a.stream[i].states = static_cast<__nv_bfloat16*>(s.states.data);
    }
    a.head_dim      = head_dim;
    a.C             = streams[0].x.ne[0];
    a.T             = streams[0].x.ne[1];
    a.valid_columns = static_cast<const std::int32_t*>(valid_columns.data);
    a.initial_slots = static_cast<const std::int32_t*>(initial_slots.data);
    a.base_slots    = static_cast<const std::int32_t*>(base_slots.data);
    const int rows  = streams[0].x.ne[2];
    const int count = static_cast<int>(streams.size());
    if (dynamic) {
        snapshot<true>(a, rows, count, stream);
    } else {
        snapshot<false>(a, rows, count, stream);
    }
}

void short_conv_segmented_launch(std::span<const ShortConvSnapshotStream> streams,
                                 std::int32_t head_dim, const Tensor& segments, bool dynamic,
                                 cudaStream_t stream) {
    ShortConvArgs a{};
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const ShortConvSnapshotStream& s = streams[i];
        a.stream[i] = stream_args(s.x, s.weight, s.taps, s.residual, s.addend, s.out, dynamic);
        a.stream[i].states = static_cast<__nv_bfloat16*>(s.states.data);
    }
    a.head_dim      = head_dim;
    a.C             = streams[0].x.ne[0];
    a.T             = streams[0].x.ne[1];
    a.segments      = static_cast<const std::int32_t*>(segments.data);
    a.segment_count = segments.ne[1];
    const int count = static_cast<int>(streams.size());
    if (dynamic) {
        segmented<true>(a, count, stream);
    } else {
        segmented<false>(a, count, stream);
    }
}

} // namespace ninfer::ops::detail
