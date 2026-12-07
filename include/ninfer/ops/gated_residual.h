#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Op family: gated residual (four-stream hyper-connection) read, combine and expand
 *
 * Geometry:
 *   S = 4 streams of H = 2048, a residual of HS = S*H = 8192 rows per token, low rank R = 256.
 *   Row i of the residual belongs to stream s(i) = floor(i / H) at feature d(i) = i mod H.
 *   T is the token extent (every positive value).
 *
 * Read (every entry below that produces x):
 *   Let r[i,t] be the BF16 residual the read consumes (defined per entry), g the BF16 norm offset,
 *   eps > 0 finite, and Wd [R,HS], Wu [HS,R], Wi [S,HS] the represented weights.
 *     rho[s,t] = 1 / sqrt((1/H) * sum_d r[s*H+d,t]^2 + eps)
 *     n[i,t]   = r[i,t] * rho[s(i),t] * (1 + g[i])
 *     a[j,t]   = sum_i Wd[j,i] * n[i,t]                      j in [0,R)
 *     b[i,t]   = sum_j Wu[i,j] * silu(a[j,t] / S)
 *     x[d,t]   = (1/S) * sum_s sigmoid(b[s*H+d,t]) * n[s*H+d,t]
 *   With an inject matrix (the sublayer form), additionally
 *     w[k,t]   = 2 * sigmoid((sum_i Wi[k,i] * n[i,t]) / S)      k in [0,S)
 *   Without it (the final mixer form) no w is produced. The two 1/S scalings are part of the
 *   formula; they are not folded into any stored weight.
 *
 * Combine:
 *   r[i,t] = BF16(h[i,t] + w_prev[s(i),t] * y[d(i),t]): every stream gains the block output y
 *   scaled by that stream's coefficient. BF16() is a round-to-nearest-even of the value evaluated
 *   in FP32 (one FMA), so it equals the correctly rounded BF16 of the exact sum except for rare
 *   double-rounding ties, which may land one BF16 ulp away.
 *
 * Logical shapes and layouts (dimension zero fastest, every tensor contiguous, 16-byte aligned):
 *   h, residual_out  BF16 [HS,T]    stream s occupies rows [s*H, (s+1)*H) of each column
 *   y, e, x          BF16 [H,T]
 *   w_prev, w        FP32 [S,T]
 *   weights.norm     BF16 [HS]
 *   weights.down     W8G32_F16S row-split-k128-v1 [R,HS]
 *   weights.up       W8G32_F16S row-split-k128-v1 [HS,R]
 *   weights.inject   BF16 [HS,S] (inject row k is the contiguous column k), or empty for the mixer
 *
 * Supported domain:
 *   Exactly the geometry above; any positive T. Down and up use the W8 format of
 *   docs/maintainer/tensor-formats.md (signed codes in [-127,127], one binary16 multiplier per
 *   32 input columns). The activation profile is A16: no activation is quantized below BF16.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the represented inputs (BF16 words, decoded
 *   weights, FP32 coefficients) after applying the one semantic BF16 rounding of the combined
 *   residual. residual_out is that rounded value; x is BF16, w is FP32. Every other intermediate
 *   (n, a, silu(a/S), b, the gates) is private: implementations may round them to BF16 operands,
 *   use FP32 accumulation in any association, and evaluate sigmoid/SiLU with expf. The weight
 *   decode q*scale may be rounded to a BF16 operand. Results are deterministic: a call repeated on
 *   the same inputs and T reproduces every output bit. Different T may select different private
 *   routes whose bits differ within the Op's criterion.
 *
 * Effects:
 *   Every output is written completely. residual_out may exactly alias h; no other output may
 *   overlap any input, weight, workspace, or another output. Inputs are preserved (except h when
 *   aliased by residual_out).
 *
 * Workspace:
 *   `workspace`: caller-owned, call-scoped, disjoint from every operand, at least
 *   gated_residual_workspace_capacity_bytes(T, T) bytes from a 256-byte-aligned cursor.
 *   `sync`: I32 [kGatedResidualSyncInts], 4-byte aligned, all zero on entry and on return; the
 *   caller zeroes it once and dedicates it to one stream. It may be shared by every read on that
 *   stream.
 *
 * Execution:
 *   Enqueued on `stream`; no host synchronization; capturable in a CUDA Graph with the bound
 *   addresses. T <= 32 is one weight-parallel launch whose up CTAs wait on counters in `sync`
 *   for the down CTAs of the same launch. Larger T runs down, then up; while T is too small for
 *   32-token down blocks to fill the GPU (T <= 2048), down is K-split and adds a reduce launch.
 */
inline constexpr std::int32_t kGatedResidualStreams = 4;
inline constexpr std::int32_t kGatedResidualHidden  = 2048;
inline constexpr std::int32_t kGatedResidualRank    = 256;
inline constexpr std::int32_t kGatedResidualSyncInts = 20;

struct GatedResidualWeights {
    Tensor norm;   ///< BF16 [HS] offset gain g (the norm multiplies by 1 + g).
    Weight down;   ///< W8G32_F16S RowSplit [R,HS].
    Weight up;     ///< W8G32_F16S RowSplit [HS,R].
    Tensor inject; ///< BF16 [HS,S], or empty (data == nullptr) for the final mixer.
};

/**
 * Minimum workspace for every T in the inclusive [min_tokens,max_tokens] interval; shared by
 * every read entry (sublayer or mixer form). Invalid intervals throw.
 */
[[nodiscard]] std::size_t gated_residual_workspace_capacity_bytes(std::int32_t min_tokens,
                                                                  std::int32_t max_tokens);

/**
 * Read from a residual: r = h. Produces x and, with an inject matrix, w. `w` must be empty
 * (data == nullptr) exactly when weights.inject is empty.
 */
void gated_residual_read(const Tensor& h, const GatedResidualWeights& weights, float eps,
                         Tensor& x, Tensor& w, WorkspaceArena& workspace, Tensor& sync,
                         cudaStream_t stream);

/**
 * Combine then read: residual_out = r = BF16(h + w_prev (x) y), then the read of r. This is the
 * boundary between sublayers (sublayer form) and, with the mixer's weights, the final mixer whose
 * x is the sample hidden while residual_out keeps the four-stream residual.
 */
void gated_residual_combine_read(const Tensor& h, const Tensor& y, const Tensor& w_prev,
                                 const GatedResidualWeights& weights, float eps,
                                 Tensor& residual_out, Tensor& x, Tensor& w,
                                 WorkspaceArena& workspace, Tensor& sync, cudaStream_t stream);

/**
 * Expand then read: residual_out[s*H+d,t] = e[d,t] for every stream (the embedding repeated S
 * times, an exact word copy), then the read of that residual.
 */
void gated_residual_expand_read(const Tensor& e, const GatedResidualWeights& weights, float eps,
                                Tensor& residual_out, Tensor& x, Tensor& w,
                                WorkspaceArena& workspace, Tensor& sync, cudaStream_t stream);

/**
 * Combine only: residual_out = BF16(h + w_prev (x) y), as defined above, with no read. Used where
 * another Op consumes the combined residual before the next read (the PLE layer). No workspace.
 */
void gated_residual_combine(const Tensor& h, const Tensor& y, const Tensor& w_prev,
                            Tensor& residual_out, cudaStream_t stream);

} // namespace ninfer::ops
