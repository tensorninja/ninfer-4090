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

/**
 * Op: segmented causal sliding-window attention (decision branches over one lane's ring)
 *
 * Math / indexing:
 *   N columns of one lane split into S segments; segments is I32 [2,S] of (c_s, T_s) pairs with
 *   c_0 = 0, T_s >= 1 and c_{s+1} = c_s + T_s, tiling [0,N) in order. Every segment continues the
 *   lane's L = prefix committed positions on its own: column i of segment s sits at position
 *   p_i = L + i - c_s. For query head h, kvh = floor(h/16) and
 *
 *     X_i  = { x : 0 <= x <= p_i and p_i - x < 2048 }
 *     K(x) = x < L ? ring_k[:, x mod 2048, kvh, lane[0]] : k[:, kvh, c_s + x - L]
 *     ideal[:,h,i] = sum_x softmax_x(scale * dot(q[:,h,i], K(x)))[x] * V(x),  x in X_i
 *
 *   (V likewise). Column i never sees another segment's columns.
 *
 * Logical shapes:
 *   q/out BF16 [128,32,N], k/v BF16 [128,2,N], segments I32 [2,S], lane I32 [1], all contiguous;
 *   1 <= S <= N. prefix is a host value >= 0.
 *
 * Supported domain:
 *   That of causal_swa. The ring of lane[0] holds every committed position in
 *   [max(0, L - 2047), L); the ring is read only, so a segment longer than the window is fine
 *   (its later columns slide over its own earlier columns).
 *
 * Numeric:
 *   The causal_swa kernel and compute profile over a per-column-group virtual key space (the ring
 *   window, then the group's own columns with other segments masked); the FP64 oracle above with
 *   causal_swa's criterion. With S = 1 the output is bit-identical to causal_swa of width N at
 *   positions L..L+N-1 on the same ring. The split partition follows N, so a packed segment
 *   matches its call alone to rounding, not bit for bit. A repeated call is bit-identical.
 *
 * Effects:
 *   out is the only mutation. The segment table and the ring population are caller promises the
 *   host does not read; it checks shapes and ranges only.
 *
 * Workspace:
 *   causal_swa_segmented_workspace_capacity_bytes(max_columns), independent of L and S.
 */
void causal_swa_segmented(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& segments,
                          const Tensor& lane, std::int32_t prefix, float scale,
                          const CyclicKVCacheLayerView& ring, WorkspaceArena& workspace,
                          Tensor& out, cudaStream_t stream);

/** Transient arena capacity of causal_swa_segmented() for every N in [1, max_columns]. */
[[nodiscard]] std::size_t causal_swa_segmented_workspace_capacity_bytes(std::int32_t max_columns);

} // namespace ninfer::ops
