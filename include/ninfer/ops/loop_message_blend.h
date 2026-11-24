#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops {

inline constexpr int kLoopMessageBlendMaxStreams = 4;
// I32 elements of the synchronization workspace: two counters for each of the at most 68
// (8-token tile, stream) pairs of a call with T*S <= 512.
inline constexpr int kLoopMessageBlendSyncInts = 136;

// One stream of a loop_message_blend call. Every member is a separate tensor; the weights are the
// checkpoint's per-controller tensors as stored (no stacking over streams).
struct LoopMessageBlendStream {
    Tensor dest;        // FP32 [D,T]; may be the same tensor as another stream's dest
    Tensor message;     // FP32 [D,T]; consumed
    Tensor down;        // BF16 [2D,R]: controllers.<c>.down_weight, torch [R,2D] row-major
    Tensor gain;        // BF16 [R,D]: controllers.<c>.gain_weight, torch [D,R] row-major
    Tensor forget;      // BF16 [R,D]: controllers.<c>.forget_weight, torch [D,R] row-major
    Tensor norm_weight; // BF16 [D]; may be the same tensor as another stream's norm_weight
    Tensor out;         // BF16 [D,T]
};

/**
 * Op: loop message controller (gated low-rank blend of a cross-pass message into a sublayer
 * input) followed by the sublayer's weighted RMSNorm.
 *
 * Math, for every stream s = streams[i] and token t (dest, message FP32 [D] vectors of s):
 *   a  = bf16(dest    / sqrt(mean_d(dest^2)    + pair_eps)),
 *   b  = bf16(message / sqrt(mean_d(message^2) + pair_eps)),
 *   h  = bf16(down . concat(a, b))                        (R = 64 rows, K = 2D),
 *   g  = gain . h,  f = forget . h                         (D rows, K = R, FP32 results),
 *   x  = (1 - tanh(f)) * dest + tanh(g) * message,
 *   out[:,t] = norm_weight * x / sqrt(mean_d(x^2) + norm_eps).
 *   The bf16() roundings of the normalized pair and of h are declared semantic boundaries (the
 *   reference casts the pair to BF16 before the BF16 down projection and that projection
 *   produces BF16). The model uses pair_eps = norm_eps = 1e-6.
 *
 * Logical shapes:
 *   D hidden size, T tokens (any positive value), S = streams.size() streams, R = 64 controller
 *   rank; per stream the shapes listed in LoopMessageBlendStream. In `down`, columns [0,D) weight
 *   a and [D,2D) weight b. Streams are independent; their order is the caller's.
 *
 * Supported domain:
 *   R == 64; D a multiple of 384 with 384 <= D <= 2304; 1 <= S <= 4; D and T equal across
 *   streams. Every tensor is contiguous; dest, message, down, gain, forget and out are 16-byte
 *   aligned and norm_weight 4-byte aligned.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the represented inputs, applying the two BF16
 *   boundaries above; the blend is unfused. Output storage rounding belongs to the numerical
 *   criterion. Accumulation precision and order of the projections and norms are private (the
 *   CUDA route uses BF16 tensor-core products with FP32 accumulation and an FP32 blend without
 *   FMA contraction). Both launch shapes below evaluate one canonical per-token association, so
 *   a token's output bits do not depend on T, on its column, on S or on its stream's position
 *   (prefix reuse and continuation restore replay a cached prefix through calls of different
 *   widths).
 *
 * Effects:
 *   Writes all of every out. Every message is consumed: its contents are unspecified on return
 *   (the split route stores the unnormalized blend there). The other inputs are read-only. A
 *   message or out overlaps no other tensor of the call; dests, weights and norm weights may be
 *   shared between streams.
 *
 * Workspace: `sync`, I32 [kLoopMessageBlendSyncInts], 4-byte aligned, all zero on entry and on
 *   return; the caller zeroes it once and dedicates it to one stream. The split route keeps its
 *   partial sums in out before the final write.
 * Execution: one launch for all streams on `stream`; capturable. T*S > 512 is the fused route
 *   (CTA = one stream x 8 tokens); T*S <= 512 is the weight-parallel route, whose gate CTAs wait
 *   on counters in `sync` for the down CTAs of the same launch.
 */
void loop_message_blend(std::span<const LoopMessageBlendStream> streams, float pair_eps,
                        float norm_eps, Tensor& sync, cudaStream_t stream);

} // namespace ninfer::ops
