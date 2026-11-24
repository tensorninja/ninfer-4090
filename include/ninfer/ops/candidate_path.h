#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/** Number of head candidates kept per proposal position. */
inline constexpr std::int32_t kCandidatePathTopK = 16;
/** Rank of the candidate selector's bilinear codebooks. */
inline constexpr std::int32_t kCandidatePathRank = 256;

/**
 * Op: per-column top-16 of a logit matrix.
 *
 * logits is a BF16 [R,C] column view (each column contiguous; nb[1] a multiple of 2 bytes no
 * smaller than 2R). For every column c, values[:,c] and indices[:,c] hold the 16 largest
 * logits[i,c] over rows i in [0,domain) in descending value order; equal values order by ascending
 * row. values is contiguous FP32 [16,C] (the exact BF16 values), indices contiguous I32 [16,C].
 * 512 <= domain <= R. The result is exact; it does not depend on C or on the column position.
 *
 * Workspace: caller-owned transient storage of top_k_logits_workspace_capacity_bytes(C).
 * Two launches on `stream`; capturable.
 */
[[nodiscard]] std::size_t top_k_logits_workspace_capacity_bytes(std::int32_t columns);
void top_k_logits(const Tensor& logits, std::int32_t domain, Tensor& values, Tensor& indices,
                  WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: DFlash 2 sequential candidate-path selection (greedy).
 *
 * For batch row b with anchor a_b and P proposal positions (column j = p + P*b):
 *   h_j        = W_h hidden[:,j]                                      (rank 256)
 *   prev_0     = a_b
 *   score_j(k) = values[k,j] + sum_r P[prev_p, r] * h_j[r] * S[indices[k,j], r]
 *   path[p,b]  = indices[argmax_k score_j(k), j];  prev_(p+1) = path[p,b]
 * argmax takes the first maximal k. hidden is contiguous BF16 [H,P*B] with H a multiple of 256;
 * weight is contiguous BF16 [256,H] (row r is the projection row); values/indices are the
 * top_k_logits outputs [16,P*B]; anchors is I32 [B]; predecessor and successor are contiguous BF16
 * [V,256] codebooks with every candidate and anchor id in [0,V); path is contiguous I32 [P,B].
 *
 * Numeric: the oracle evaluates h and every score in FP64 from the represented inputs. Production
 * accumulates in FP32; a selected candidate must be maximal within that criterion.
 *
 * Workspace: caller-owned transient storage of candidate_path_select_workspace_capacity_bytes.
 * Two launches on `stream`; capturable.
 */
[[nodiscard]] std::size_t candidate_path_select_workspace_capacity_bytes(std::int32_t columns);
void candidate_path_select(const Tensor& hidden, const Tensor& weight, const Tensor& values,
                           const Tensor& indices, const Tensor& anchors, const Tensor& predecessor,
                           const Tensor& successor, Tensor& path, WorkspaceArena& workspace,
                           cudaStream_t stream);

} // namespace ninfer::ops
