#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: per-head weightless query/key RMSNorm, query multiplier and optional split-half RoPE, in
 * place (the attention prologue of grouped-query layers with QK norm)
 *
 * Math / indexing:
 *   For every column t and head h of q (and likewise k, without the multiplier):
 *
 *     y      = x[:,h,t]                                   (BF16 values)
 *     n      = BF16(y * (mean_d(y^2) + eps)^(-1/2))
 *     m      = BF16(FP32(n) * q_multiplier)               (q only; k uses m = n)
 *     out    = rope_theta > 0 ? BF16(R(m, positions[t])) : m
 *
 *   R is split-half (rotate_half) RoPE over the whole head: for pair i in [0,64),
 *
 *     R[i]    = m[i] * cos(phi_i) - m[i+64] * sin(phi_i)
 *     R[i+64] = m[i+64] * cos(phi_i) + m[i] * sin(phi_i)
 *     f_i     = FP32(1 / FP32(rope_theta^(i/64)))
 *     phi_i   = FP32(FP32(positions[t]) * f_i)
 *
 *   The FP32 frequency and angle roundings follow the pinned Transformers rotary embedding.
 *
 * Logical shapes:
 *   q contiguous BF16 [128,32,N...] and k contiguous BF16 [128,2,N...]: ne[0] = 128, ne[1] = 32
 *   or 2, and the remaining axes hold the same N >= 1 columns (for example [128,32,W,B]).
 *   positions contiguous I32 with N elements in the same column order; ignored (may be empty)
 *   when rope_theta == 0.
 *
 * Supported domain:
 *   Head 128, 32 query heads and 2 key heads; eps > 0, finite q_multiplier, rope_theta == 0
 *   (NoPE) or positive and finite.
 *
 * Numeric:
 *   n and m are observable BF16 rounding seams of the reference. The oracle evaluates the norm
 *   and the rotation in FP64 from the represented values (n, m rounded to BF16 as stated) and
 *   compares the final BF16 output pointwise.
 *
 * Effects:
 *   Overwrites q and k in place; positions is unchanged. q, k and positions must not overlap.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   None.
 */
void qk_rmsnorm_rope(const Tensor& positions, float eps, float q_multiplier, float rope_theta,
                     Tensor& q, Tensor& k, cudaStream_t stream);

} // namespace ninfer::ops
