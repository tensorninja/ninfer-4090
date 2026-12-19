#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kCausalSwaWindow = 2048;

/**
 * Op: causal sliding-window grouped-query attention over a committed cyclic ring and the call's
 * own query K/V segment
 *
 * Math / indexing:
 *   Row b has V_b valid columns (V_b = valid_columns[b], or W when valid_columns is empty) at
 *   positions p_i = positions[i,b] = L_b + i for i < V_b. Its committed keys and values at
 *   absolute positions x < L_b live in cyclic lane lanes[b] at physical slot x mod 2048; its own
 *   keys and values at positions L_b + j are the segment columns k/v[:, :, j, b]. For query head
 *   h, kvh = floor(h/16), and valid column i, the admitted key set is
 *
 *     X_i = { x : 0 <= x <= p_i and p_i - x < 2048 }
 *
 *   (the HF sliding mask: 2047 past positions plus self), and
 *
 *     K(x) = x < L_b ? ring_k[:, x mod 2048, kvh, lanes[b]] : k[:, kvh, x - L_b, b]
 *     score[x]      = scale * dot(q[:,h,i,b], K(x)),  x in X_i
 *     ideal[:,h,i,b] = sum_x softmax_x(score)[x] * V(x)        (V(x) likewise)
 *
 *   Segment columns j > i are invisible to column i (causal), as are columns j >= V_b.
 *
 * Logical shapes:
 *   q/out BF16 [128,32,W,B], k/v BF16 [128,2,W,B], positions I32 [W,B], valid_columns empty or
 *   I32 [B], lanes I32 [B]. All contiguous. B=1 accepts every positive W (prefill chunks);
 *   B=2..8 accepts W=1..16 (compact decode and speculative verify).
 *
 * Supported domain:
 *   D=128, 32 query heads, 2 KV heads (group 16), window 2048. The ring is a
 *   CyclicKVCacheLayerView with capacity = padded_capacity = 2048, 2 KV heads, D=128, BF16
 *   [128,2048,2,lanes]. scale is 1/sqrt(128). Q and K are taken at their BF16 storage boundary
 *   (any RoPE is already applied by the caller).
 *
 * Numeric:
 *   The oracle evaluates the formula above in FP64 from the BF16 inputs. Invalid columns of a
 *   masked row produce exact BF16 zero.
 *
 * Effects:
 *   out is the only mutation; q, k, v, the ring and metadata are unchanged. The Op never writes
 *   the ring: committing accepted K/V is kv_cache_append_prefix (cyclic form), issued by the
 *   caller after this call, so rejected speculative columns never enter the ring.
 *
 * Caller obligations:
 *   positions are sequential from L_b within each valid prefix (an invalid tail may hold any
 *   in-range value); the ring of lanes[b] holds every committed position in
 *   [max(0, L_b - 2047), L_b); all tensors are pairwise non-overlapping.
 *
 * Workspace:
 *   causal_swa_workspace_capacity_bytes(). Independent of history length.
 *
 * Execution:
 *   No execution envelope; launch shape depends on host B and W only, so the call is
 *   capturable and replayable for any device positions. Batch invariant: each row's output bits
 *   depend only on its own inputs, W and its ring, not on B or the other rows.
 */
void causal_swa(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                const Tensor& valid_columns, const Tensor& lanes, float scale,
                const CyclicKVCacheLayerView& ring, WorkspaceArena& workspace, Tensor& out,
                cudaStream_t stream);

/**
 * Transient arena capacity of causal_swa() for every W in [min_width, max_width] at batch size
 * batch_size. Invalid intervals throw.
 */
[[nodiscard]] std::size_t causal_swa_workspace_capacity_bytes(std::int32_t batch_size,
                                                              std::int32_t min_width,
                                                              std::int32_t max_width);

} // namespace ninfer::ops
