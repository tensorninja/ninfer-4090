#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * Op: block-local two-tap causal convolution with grouped dynamic coefficients.
 *
 * Math (DFlash 2 GroupedDynamicCausalConv, one of its two applications):
 *   conv[c,t] = sum_{o in {0,1}} (base[c,o] + coefficients[o*G + c/16, t]) * x[c,t-o]
 *   out[c,t]  = conv[c,t]                 (accumulate = false)
 *   out[c,t]  = out[c,t] + conv[c,t]      (accumulate = true)
 * where G = H/16 and x[c,t-1] is zero when t is the first column of its block. Columns are laid
 * out [block, B]: column t of batch row b is t + block*b, and no value crosses a block boundary.
 *
 * Logical shapes:
 *   x and out are contiguous BF16 [H, block*B] with H a positive multiple of 128. coefficients is
 *   a BF16 [2G, block*B] column view: each column is contiguous and the column stride nb[1] is
 *   no smaller than 4G bytes, so a caller can pass one half of a packed [4G, columns] projection.
 *   base is contiguous BF16 [H, 2] (tap o in row block o).
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the BF16-represented inputs (and, when
 *   accumulating, the BF16 prior out). The single BF16 store of out belongs to the criterion.
 *
 * Effects: overwrites (or updates) out completely. out must not alias x, coefficients, or base.
 * Workspace: none. One launch on `stream`; capturable.
 */
void block_dynamic_conv(const Tensor& x, const Tensor& coefficients, const Tensor& base,
                        std::int32_t block, bool accumulate, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
