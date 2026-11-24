#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops {

/**
 * Op family: width-4 depthwise causal short convolution with an input residual and output scale.
 *
 * Window and state:
 *   For one sequence and channel c, let u[c,-3..-1] be the three values of the input state
 *   (ordered oldest to newest) and u[c,t] = x[c,t] for t >= 0. A state is a BF16 [C,3] whose row
 *   j holds u[:,j-3] (row 2 is the newest). The new state after columns 0..k is
 *   (u[:,k-2], u[:,k-1], u[:,k]), the trailing width-3 window of concat(old_state, x[:,0..k]).
 *   A sequence starts from an all-zero state.
 *
 * Static convolution (`short_conv`):
 *   y[c,t] = (sum_{j=0..3} weight[j,c] * u[c,t-3+j] + x[c,t]) / sqrt(5),
 *   `weight` is BF16 ne = [4,C], the checkpoint-native torch [C,1,4] conv1d layout of
 *   attn_sconv/mlp_sconv and the local layers' k_sconv/v_sconv `.weight`: the 4 taps of channel
 *   c are contiguous at c*4+j, tap j=0 the oldest. 8-byte aligned.
 *   Epilogue: without `addend`, out = y. With `addend` (and optionally `residual`),
 *     out[c,t] = (residual[c,t] + addend[c,t]) + bf16(y[c,t]),
 *   so y is rounded to BF16 before the residual update (the declared BF16 boundary of the
 *   convolution output); `residual` without `addend` is rejected.
 *
 * Dynamic convolution (`dynamic_short_conv`):
 *   With H heads of size P = C/H and h(c) = floor(c/P),
 *   y[c,t] = (sum_{l=0..3} (static_taps[c,l] + taps[4*h(c)+l, t]) * u[c,t-l] + x[c,t]) / 3,
 *   where l is the backward distance (l=0 weights the current input). `static_taps` is BF16
 *   ne = [C,4], the checkpoint-native torch [4,C] `k_sconv.static_w`/`v_sconv.static_w` of the
 *   global layers (memory l*C+c); `taps` is BF16 [4H,T], row 4h+l the per-token delta of head h
 *   and lag l (the native weight_proj [4H,D] output order), out = y.
 *
 * Logical shapes and forms:
 *   C channels (even), T tokens (any positive value). Sequence forms: x [C,T], out (and residual,
 *   addend) [C,T], one state read from `state_in` and the new state after the last column written
 *   to `state_out`. state_in and state_out are disjoint or exactly the same storage.
 *   Snapshot forms (batched decode and speculative verify): x [C,W,B], out (and residual, addend)
 *   [C,W,B], `states` BF16 [C,3,Slots], `initial_state_slots` and `snapshot_base_slots` I32 [B],
 *   `valid_columns` I32 [B] with values in [1,W] or an empty Tensor (all W valid). Row b starts
 *   from slot initial_state_slots[b]; after valid column w its new state is written to slot
 *   snapshot_base_slots[b]+w. Invalid-tail output columns are exact BF16 zero and write no state.
 *   The caller reserves [base,base+W) for every row; reservations are disjoint and no row writes
 *   another row's initial slot (a row's own initial slot may lie in its reservation).
 *   1 <= B <= 8 and 1 <= W <= 16.
 *   A snapshot call convolves 1 to kShortConvSnapshotMaxStreams streams in one launch (the key and
 *   value convolutions of a visit). Each stream has its own x, weights, taps, states, epilogue and
 *   out; all share C, W, B and the slot metadata, are all static or all dynamic, and either all
 *   or none have an addend. Every stream writes exactly the bits of its own single-stream call.
 *
 * Supported domain:
 *   All tensors BF16 except the I32 slot metadata. x and taps may be column views of a wider
 *   matrix: their token stride nb[1] is arbitrary (x: a multiple of 4 bytes, 4-byte aligned data;
 *   taps: a multiple of 8 bytes, 8-byte aligned data); in the snapshot forms x columns are dense
 *   in (w,b) order (nb[2] = W*nb[1]). Every other tensor is contiguous. Dynamic: P even.
 *
 * Numeric:
 *   The oracle evaluates y in FP64 from the represented BF16 inputs (static_taps + taps is an
 *   exact sum); in the static epilogue it rounds y to BF16, then adds residual and addend in FP64.
 *   Final output storage rounding belongs to the numerical criterion. State values are exact
 *   copies of BF16 inputs and are compared bit-for-bit. Accumulation order and precision are
 *   private.
 *
 * Effects:
 *   Writes all of out and the documented state slots. Inputs are read-only; out does not overlap
 *   an input or a state; the state storage does not overlap x, taps, weights, metadata or out.
 *   Across the streams of a snapshot call, an out or a state storage overlaps no tensor of
 *   another stream.
 *
 * Workspace: none.
 * Execution: on `stream`; capturable.
 */
void short_conv(const Tensor& x, const Tensor& weight, const Tensor& state_in, Tensor& state_out,
                const Tensor& residual, const Tensor& addend, Tensor& out, cudaStream_t stream);

inline constexpr int kShortConvSnapshotMaxStreams = 2;

// One stream of a snapshot call. Static: `weight` is the [4,C] taps and `taps` is empty. Dynamic:
// `weight` is static_taps [C,4], `taps` is [4H,W,B], and residual and addend are empty.
struct ShortConvSnapshotStream {
    Tensor x;
    Tensor weight;
    Tensor taps;
    Tensor states;
    Tensor residual;
    Tensor addend;
    Tensor out;
};

void short_conv_snapshot(std::span<const ShortConvSnapshotStream> streams,
                         const Tensor& valid_columns, const Tensor& initial_state_slots,
                         const Tensor& snapshot_base_slots, cudaStream_t stream);

void dynamic_short_conv(const Tensor& x, const Tensor& taps, const Tensor& static_taps,
                        const Tensor& state_in, Tensor& state_out, Tensor& out,
                        cudaStream_t stream);

void dynamic_short_conv_snapshot(std::span<const ShortConvSnapshotStream> streams,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, cudaStream_t stream);

// Segmented forms (System One decision branches). x, out (and residual, addend, taps) are [C,N]
// pass columns; `segments` is a device I32 [2,S] of (c_s,T_s) pairs tiling [0,N) in order, a
// caller promise the host does not read. `states` is one committed BF16 [C,3] window, read-only:
// every segment starts from it (u[c,-3..-1] = states), so no column reads another segment and an
// output is bit-identical to the sequence form over its segment alone. No state is written.
// Streams follow the snapshot rules (1 to kShortConvSnapshotMaxStreams, shared C and N, all static
// or all dynamic, all or none with an addend); out overlaps no input, window or other stream.
void short_conv_segmented(std::span<const ShortConvSnapshotStream> streams, const Tensor& segments,
                          cudaStream_t stream);

void dynamic_short_conv_segmented(std::span<const ShortConvSnapshotStream> streams,
                                  const Tensor& segments, cudaStream_t stream);

} // namespace ninfer::ops
