#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: loop message controller (gated low-rank blend of a cross-pass message into a sublayer
 * input) followed by the sublayer's weighted RMSNorm.
 *
 * Math, for every stream s and token t (dest_s, message_s FP32 [D] vectors):
 *   a  = bf16(dest_s    / sqrt(mean_d(dest_s^2)    + pair_eps)),
 *   b  = bf16(message_s / sqrt(mean_d(message_s^2) + pair_eps)),
 *   h  = bf16(down_s . concat(a, b))                      (R = 64 rows, K = 2D),
 *   g  = gain_s . h,  f = forget_s . h                     (D rows, K = R, FP32 results),
 *   x  = (1 - tanh(f)) * dest_s + tanh(g) * message_s,
 *   out[:,t,s] = norm_weight_s * x / sqrt(mean_d(x^2) + norm_eps).
 *   The bf16() roundings of the normalized pair and of h are declared semantic boundaries (the
 *   reference casts the pair to BF16 before the BF16 down projection and that projection
 *   produces BF16).
 *
 * Logical shapes:
 *   D hidden size, T tokens (any positive value), S streams, R = 64 controller rank.
 *   dest FP32 [D,T,Sd] with Sd in {1,S} (Sd == 1 broadcasts one dest to every stream),
 *   message FP32 [D,T,S], down BF16 [2D,R,S] (stream s row-major [R][2D]: columns [0,D) weight a,
 *   [D,2D) weight b), gain and forget BF16 [R,D,S] (stream s row-major [D][R]),
 *   norm_weight BF16 [D,Sw] with Sw in {1,S}, out BF16 [D,T,S].
 *
 * Supported domain:
 *   R == 64; D a multiple of 384 with 384 <= D <= 2304; 1 <= S <= 4. Every tensor is contiguous
 *   and 16-byte aligned.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the represented inputs, applying the two BF16
 *   boundaries above; the blend is unfused. Output storage rounding belongs to the numerical
 *   criterion. Accumulation precision and order of the projections and norms are private (the
 *   CUDA route uses BF16 tensor-core products with FP32 accumulation and an FP32 blend without
 *   FMA contraction). Both launch shapes below evaluate one canonical per-token association, so
 *   a token's output bits do not depend on T or on its column (prefix reuse and continuation
 *   restore replay a cached prefix through calls of different widths).
 *
 * Effects:
 *   Writes all of out. `message` is consumed: its contents are unspecified on return (the
 *   decode route stores the unnormalized blend there). The other inputs are read-only; out,
 *   message and the other tensors do not overlap (dest may not alias message).
 *
 * Workspace: none (the decode route keeps its partial sums in out before the final write).
 * Execution: on `stream`; capturable. T*S > 512 is one fused launch (CTA = one stream x 8
 *   tokens); T*S <= 512 is three weight-parallel launches (down K-slices, gate row slices, norm).
 */
void loop_message_blend(const Tensor& dest, Tensor& message, const Tensor& down,
                        const Tensor& gain, const Tensor& forget, const Tensor& norm_weight,
                        float pair_eps, float norm_eps, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
