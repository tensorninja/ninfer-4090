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

} // namespace ninfer::ops
