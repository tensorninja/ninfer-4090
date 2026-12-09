#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Largest number of four-position groups one query may select.
inline constexpr std::int32_t kSparseGqaMaximumGroups = 512;
// Positions per selectable group.
inline constexpr std::int32_t kSparseGqaGroupPositions = 4;
// Exclusive upper bound of every attended position.
inline constexpr std::int32_t kSparseGqaMaximumPositions = 1048576;

/**
 * Returns the transient arena capacity required by sparse_gqa_attention() for every T in the
 * inclusive interval [min_width, max_width] at one exact batch size B in [1,8]. Neither the
 * cache codec nor any device value changes the requirement. Invalid intervals throw.
 */
[[nodiscard]] std::size_t sparse_gqa_attention_workspace_capacity_bytes(std::int32_t batch_size,
                                                                       std::int32_t min_width,
                                                                       std::int32_t max_width);

/**
 * Op: sparse grouped-query attention with a fused sigmoid output gate
 *
 * Math / indexing:
 *   Optional append. When k and v are present, every valid column (t,b) first writes
 *   k[:,:,t,b] and v[:,:,t,b] to logical position positions[t,b] of KV row kv_table_rows[b],
 *   with exactly the cache encoding of gqa_kv_append (BF16 copy, INT8-G64, or a rotated codec
 *   under the shared numerical contract of gqa_attention.h). The attention below sees them.
 *
 *   For a valid column (t,b) let p = positions[t,b], C = floor((p+1)/4),
 *   n = min(max(group_counts[t,b], 0), 512) and ids = group_ids[0:n,t,b]. The visible set is
 *
 *     G = { ids[i] : i < n, 0 <= ids[i] < C, i == 0 or ids[i] != ids[i-1] }
 *     J = { 4g + c : g in G, 0 <= c < 4 }  union  { 4C + c : 0 <= c < 3, 4C + c <= p }.
 *
 *   J is a set: a repeated group contributes its positions once, and negative padding, an
 *   incomplete group, or a future group contribute nothing. For query head h, kvh = floor(h/8),
 *   and the logical cache values K, V of row kv_table_rows[b]:
 *
 *     score[j]     = scale * dot(q[:,h,t,b], K[:,j,kvh]),  j in J
 *     attention[d] = sum_{j in J} softmax_J(score)[j] * V[d,j,kvh]
 *     out[d,h,t,b] = BF16(attention[d] * sigmoid(gate[d,h,t,b])).
 *
 *   Softmax is evaluated in FP32. An empty J (only possible when p+1 is a multiple of four and G
 *   is empty) and every invalid column produce exact BF16 +0.
 *
 * Logical shapes:
 *   q, gate, out: BF16 [256,16,T,B]; k, v: BF16 [256,2,T,B] or both empty Tensors;
 *   positions: I32 [T,B]; valid_columns: I32 [B] or an empty Tensor (every column valid);
 *   kv_table_rows: I32 [B]; group_ids: I32 [512,T,B] (entry i of column (t,b) at
 *   i + 512*(t + T*b)); group_counts: I32 [T,B]. Every tensor is contiguous. B is in [1,8] and
 *   T is positive. Column t of row b is valid when t < valid_columns[b] (masked form) or always
 *   (dense form).
 *
 * Supported domain:
 *   The registered geometry is 16 query heads over 2 KV heads of dimension 256 (group 8) with
 *   scale 1/16. The cache is a PagedKVBatchLayerView in BF16, INT8-G64, rk8v4, rk4v4 or rk2v4-e8
 *   storage, as defined by gqa_attention.h; kv_table_rows[b] selects one row of its block-table
 *   matrix. Caller promises, not read by the host: entries [0, n) of each column's group_ids are
 *   in non-decreasing order (entries at and beyond n are never read); 0 <= p and p is below both
 *   the row's mapped capacity and kSparseGqaMaximumPositions; every position of J is populated
 *   (by an earlier call or by this call's append).
 *
 * Numeric:
 *   The ideal oracle uses BF16 q, the logical cache values (BF16 values, or the FP32 decode of
 *   INT8-G64 and of the rotated codecs, rotated back), FP64 dot products, softmax and value
 *   reduction, and FP64 sigmoid gating of the BF16 gate. The BF16-cache compute profile uses
 *   BF16 operands; the quantized-cache profile evaluates the decoded K/V and q (rotated with the
 *   cache when the codec rotates) in FP16 operands. Both accumulate in FP32 and round once to BF16
 *   after gating. Each profile has its own named criterion in the conformance test.
 *
 * Effects:
 *   Writes out for every column. With k/v present, overwrites the codes and scales of every
 *   valid column's position and no other cache byte; without them, no cache plane is written.
 *   Inputs other than the cache are preserved. q/gate/k/v/positions/valid_columns/
 *   kv_table_rows/group_ids/group_counts/out, every cache plane and table, and live workspace
 *   suballocations are pairwise non-overlapping. Invalid columns read no q, gate, k, v,
 *   position, or selection value. The Op owns no frontier, allocation or commit authority.
 *
 * Workspace:
 *   Caller-owned arena, sized by sparse_gqa_attention_workspace_capacity_bytes().
 *
 * Execution:
 *   Every length, position, selection and table row is read from device memory, so one
 *   captured launch sequence is valid for every device value at fixed shapes, views and arena.
 *   The cost of a column is bounded by |J| <= 2051 regardless of p.
 */
void sparse_gqa_attention(const Tensor& q, const Tensor& gate, const Tensor& k, const Tensor& v,
                          const Tensor& positions, const Tensor& valid_columns,
                          const Tensor& kv_table_rows, const Tensor& group_ids,
                          const Tensor& group_counts, float scale, PagedKVBatchLayerView cache,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/** Segmented read-only form. segments is device I32[2,S] of positive (first,length)
 * pairs tiling N packed columns in order. Column i in (f,l) has position p=prefix+i-f.
 * Use the ordinary selected-group/causal-remainder set J and gated softmax above, but
 * resolve j<prefix through the shared mapped cache row and j>=prefix through BF16
 * k/v[:,:,f+j-prefix]. No append, no re-encoding of branch K/V, no cache mutations.
 * Same geometry, codecs, scale and disjointness rules. Contiguous q/gate/out[256,16,N],
 * k/v[256,2,N], row[1], ids[512,N], counts[N]; N positive. Host prefix >=0 within
 * row capacity; caller promises prefix+l <= kSparseGqaMaximumPositions. The oracle
 * uses decoded cache values, represented BF16 branch values and ordinary FP64 math.
 * Writes only out and call-scoped scratch; size using the cache dtype and packed N.
 */
std::size_t sparse_gqa_attention_segmented_workspace_capacity_bytes(DType cache_dtype,
                                                                    int min_columns,
                                                                    int max_columns);
void sparse_gqa_attention_segmented(const Tensor& q, const Tensor& gate, const Tensor& k,
                                    const Tensor& v, const Tensor& segments, const Tensor& row,
                                    int prefix, const Tensor& ids, const Tensor& counts,
                                    float scale, PagedKVBatchLayerView cache,
                                    WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
