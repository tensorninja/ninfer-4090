#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"

#include <variant>

namespace ninfer::ops {

// Largest visible-key envelope (absolute positions) either route admits.
inline constexpr int kRelativeAttentionMaxContext = 262144;

// Sliding history: absolute p lives at p % 1032, never p % padded_capacity. For W>8 the
// caller also supplies two transient BF16 [1024,W,B] tensors. For each valid column c that
// evicts a row needed by this call, displaced_{k,v}[:,c,b] receives that row (at p-1032).
// Other displaced rows are unspecified. This permits prefill wider than the entire ring;
// verified W<=8 never overwrites the preceding 1024 rows, even if no draft is accepted.
struct RelativeSlidingCache {
    CyclicKVCacheLayerView ring;
    Tensor displaced_k, displaced_v;
};

using RelativeAttentionCache = std::variant<RelativeSlidingCache, PagedKVBatchLayerView>;

// Device I32 positions [W,B] and lane/table selectors [B]. Optional I32 valid [B] gives the
// live prefix per row. Positions are sequential, nonnegative, with populated history. Selectors
// are distinct; addressed pages must be mapped and writable rows must not alias. B=1 admits
// W up to kRelativeAttentionMaxContext; B=2..8 admits W=1..8. All views contiguous, dim 0 fast.
struct RelativeAttentionBatch {
    Tensor positions, selectors, valid;
};

// In-place q [3072,W,B], r [384,W,B]; read-only k/v [1024,W,B], all BF16. Scales are
// BF16 or FP32 [128,24], [16,24]. Per head, form x=q*q_scale, r*r_scale, or k, then store
// BF16(x*min(1,L/(norm(x)+1e-6))), L=sqrt(512),8,sqrt(512) respectively. For paged KV,
// q/r get a SECOND BF16 boundary: BF16(clipped_bf16*(1+0.1*log(max(1,(p+1)/8192)))).
// Cache input V is BF16(v/sqrt(mean(v^2)+1e-6)). No learned V scale. K/V are written after
// these storage boundaries; page-major 64-token planes use the gqa_attention.h codecs with
// 128 dimensions, eight KV heads and two G64 scales. Invalid q/r are zero, invalid cache
// writes are suppressed. Sinks do not participate in normalization. No hidden workspace.
// Only q,r, addressed cache rows and specified displaced rows may change; no other aliases.
void relative_attention_prologue(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                                 const Tensor& q_scale, const Tensor& r_scale,
                                 const RelativeAttentionBatch& batch,
                                 const RelativeAttentionCache& cache, cudaStream_t stream);

// q/r are the prologue results. For query i, head h and KV head h/3, scores are dot(q,K)/sqrt(128)
// + dot(r,P[:,i-j]) for 0<=i-j<1024, without that bias beyond. P is BF16 [1024,16] (distance
// contiguous); sinks [24,W,B], gate/out [3072,W,B] are BF16. Causal j<=i; sliding excludes
// i-j>=1024. The extra sink participates in softmax with zero V. out = BF16(sigmoid(gate)*
// sum_j(prob_j*logical_V_j)). Invalid outputs are zero. All inputs incl. cache and displaced
// rows are read-only and pairwise disjoint from out and workspace. Envelope bounds max(p+1),
// not the logical mask. The caller chooses per-visit storage and commits or rewinds frontiers.
void relative_attention(const Tensor& q, const Tensor& r, const Tensor& proj, const Tensor& sinks,
                        const Tensor& gate, const RelativeAttentionBatch& batch,
                        const RelativeAttentionCache& cache, int max_visible,
                        WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

// Arena capacity at an aligned origin, covering smaller envelopes and widths as well.
[[nodiscard]] std::size_t relative_attention_workspace_bytes(bool sliding, int max_visible,
                                                             int width, int batch_size);

// Segmented forms (System One decision branches). N packed columns hold S branches that each
// continue one lane's committed state of F positions. `segments` is a device I32 [2,S] of
// (c_s,T_s) pairs tiling [0,N) in order; column c of segment s has position F+c-c_s. `selector`
// is a device I32 [1] naming the state's ring lane or block-table row; F >= 1, F+N <=
// kRelativeAttentionMaxContext, and a paged state maps every page below F. The table and the
// population of [0,F) are caller promises; the host checks shapes and ranges only.
struct RelativeSegmentedPass {
    Tensor segments, selector;
    int frontier = 0;
};

// The state is read-only: ring rows by position % 1032 (the window needs only [F-1023,F)), pages
// through their codec. It is never written, so no displaced rows exist.
using RelativeSegmentedState = std::variant<CyclicKVCacheLayerView, PagedKVBatchLayerView>;

// Private K/V of the N pass columns after the prologue's storage boundaries. Ring state: BF16 k,v
// [1024,N]. Paged state: ceil(N/64) private pages in the state's codec, column c at page c/64,
// slot c%64 (k [128|64|32,64,8,P], v [128|64,64,8,P], FP16 scales [2,64,8,P] when quantized).
// Branch keys therefore carry exactly the codec values an ordinary continuation prefill stores.
struct RelativeSegmentedKV {
    Tensor k, v, k_scale, v_scale;
};

template <class Arena>
[[nodiscard]] RelativeSegmentedKV
allocate_relative_segmented_kv(Arena& arena, const RelativeSegmentedState& state, int columns) {
    if (std::holds_alternative<CyclicKVCacheLayerView>(state))
        return {arena.alloc(DType::BF16, {1024, columns}),
                arena.alloc(DType::BF16, {1024, columns}), Tensor(), Tensor()};
    const auto& c    = std::get<PagedKVBatchLayerView>(state);
    const int pages  = (columns + 63) / 64;
    const bool quant = c.dtype != DType::BF16;
    RelativeSegmentedKV out;
    out.k = arena.alloc((c.packed_k || c.e8_root) ? DType::U8 : c.dtype, {c.e8_root    ? 32
                                                                          : c.packed_k ? 64
                                                                                       : 128,
                                                                          64, 8, pages});
    out.v = arena.alloc(c.packed_v ? DType::U8 : c.dtype, {c.packed_v ? 64 : 128, 64, 8, pages});
    if (quant) {
        out.k_scale = arena.alloc(DType::FP16, {2, 64, 8, pages});
        out.v_scale = arena.alloc(DType::FP16, {2, 64, 8, pages});
    }
    return out;
}

// relative_attention_prologue for one pass: q [3072,N] and r [384,N] in place with the same clip,
// tau (from each column's position, paged state only) and BF16 boundaries; k/v [1024,N] go through
// the same storage boundaries into `own` only. The state and k/v are read-only.
void relative_attention_segmented_prologue(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                                           const Tensor& q_scale, const Tensor& r_scale,
                                           const RelativeSegmentedPass& pass,
                                           const RelativeSegmentedState& state,
                                           const RelativeSegmentedKV& own, cudaStream_t stream);

// relative_attention for one pass. Query column i of segment s at position p sees state keys
// j < F and its own columns c_s..i (positions F..p), with the formula, sink, bias, gate and mask of
// relative_attention (sliding: p-j < 1024). Own keys are `own` as written by the segmented
// prologue. q,r,gate,out [3072|384|3072|3072,N] and sinks [24,N] BF16; everything but out and
// workspace is read-only. Profile: keys are partitioned into the absolute splits of the ordinary
// route, cut once at F, and every row's tiles, masks and merge order depend only on F and its own
// branch: a branch is bit-identical alone or packed with any others, in any column, and when F is a
// split start (32-aligned below 4096, 4096+256k above; any multiple of 32 for rings) bit-identical
// to the ordinary prologue and attention continuing the same state over that branch alone.
void relative_attention_segmented(const Tensor& q, const Tensor& r, const Tensor& proj,
                                  const Tensor& sinks, const Tensor& gate,
                                  const RelativeSegmentedPass& pass,
                                  const RelativeSegmentedState& state,
                                  const RelativeSegmentedKV& own, WorkspaceArena& workspace,
                                  Tensor& out, cudaStream_t stream);

// Arena capacity for every pass of at most max_columns columns behind a frontier of at most
// max_frontier positions.
[[nodiscard]] std::size_t
relative_attention_segmented_workspace_bytes(bool sliding, int max_frontier, int max_columns);

} // namespace ninfer::ops
