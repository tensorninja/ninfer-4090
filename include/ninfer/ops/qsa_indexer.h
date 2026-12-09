#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"

namespace ninfer::ops {

inline constexpr PagedKVPlaneSpec kQsaIndexPlane{DType::BF16, 32, 1, 256, 4};
inline constexpr int kQsaTailWords = 3 * 128 + 2 * 32;

// Device views, ne[0] fastest. keys is the pool plane reshaped to [128,16,M].
// tables is the owning KV pool's [L,R] block table; rows and starts are I32[B].
// Lane b's T consecutive tokens have sequence positions starts[b]+t, independent
// of the rotary coordinates. rows[b] selects the logical table row. Caller proves
// all visible groups are mapped and writes are exclusively owned and disjoint.
struct QsaIndexBatch {
    Tensor keys, tables, rows, starts;
};

/** Op: qsa_index_prepare. Split BF16 projection [640,T,B] into four adjacent
 * 128-wide q heads and a raw key. For q and each completed group key compute
 * BF16(x * rsqrt(mean(x*x)+1e-6) * (1+w)), FP32 math, separate FP32[128]
 * offset weights. For keys x is BF16(mean of four raw BF16 keys in FP32).
 * Rotate dimensions i and i+32 for i<32 by the query's or group's first
 * token's coordinates: angle=positions[t+b*T, i%3]*(1.f/FP32(1e7^(i/32))), BF16 cos/sin,
 * BF16 products and sum. positions is contiguous I32[T*B,3] (T/H/W planes).
 * Write q [512,T,B] BF16, and only newly completed keys to logical group g at
 * keys[:,g%16,tables[g/16,rows[b]]]. No workspace. All tensors contiguous.
 * tails is BF16[448,S]: 3 raw keys then 32 cos and 32 sin words. Read slot
 * slots[0,b] (starts[b]%4 valid keys), write slot slots[1,b] ((starts[b]+T)%4
 * valid keys, unused words zero); slots is I32[2,B]. Same input/output slot
 * within a lane is allowed; outputs may not alias another lane's slots or
 * any other operand. Starts at a group boundary need no initialized tail.
 * B in [1,8], T in [1,8192], 0 <= starts[b] <= 262144-T. Finite model inputs.
 */
void qsa_index_prepare(const Tensor& projection, const Tensor& positions, const Tensor& q_weight,
                       const Tensor& k_weight, const QsaIndexBatch& batch, const Tensor& slots,
                       Tensor& tails, Tensor& q, cudaStream_t stream);

/** Op: qsa_index_carry. The tail rule of qsa_index_prepare after only a prefix
 * of a call's T columns: slot slots[1,b] receives the raw keys of positions
 * [4*floor(e/4), e), e=ends[b], and their group start's BF16 cos/sin (unused
 * words zero). Keys before starts[b] are read from slot slots[0,b], later ones
 * from projection [640,T,B]; positions [T*B,3] as for prepare. ends is device
 * I32[B] in [starts[b], starts[b]+T]; e == starts[b] leaves the row's slots
 * untouched. Same in/out slot within a lane is allowed. A speculative span
 * prepares its T columns into a scratch slot and later carries its accepted
 * prefix into the lane's slot with this Op. Exact copies, no workspace.
 */
void qsa_index_carry(const Tensor& projection, const Tensor& positions, const Tensor& starts,
                     const Tensor& slots, const Tensor& ends, Tensor& tails,
                     cudaStream_t stream);

/** Op: qsa_index_select. For token p, score only g < floor((p+1)/4):
 * sum_h relu(dot(q[h],keys[g])) / sqrt(128), BF16 operands and FP32 score.
 * Emit exactly the stable descending top min(512,visible) set for these scores,
 * in ascending logical group order; lower id wins a cutoff tie (NInfer policy;
 * the upstream module uses non-stable topk). Masked groups never participate.
 * ids I32[512,T,B], padded with -1; counts I32[T,B]. A consumer expands each g
 * to 4*g+[0,4) and adds [4*visible,p]. Selection is exact given scores, not a
 * claim of bitwise dot-product agreement with arbitrary FP32 GEMM association.
 * Same geometry as prepare; q and keys must be 16-byte aligned; contiguous,
 * mutually disjoint outputs and scratch, no input mutation. max_context is a
 * host upper bound on starts[b]+T, not the causal frontier. Device-resident
 * metadata and stream-ordered scratch permit graph replay without host reads.
 */
void qsa_index_select(const Tensor& q, const QsaIndexBatch& batch, int max_context, Tensor& ids,
                      Tensor& counts, WorkspaceArena& workspace, cudaStream_t stream);

std::size_t qsa_index_select_workspace_capacity_bytes(int lanes, int max_context, int min_tokens,
                                                      int max_tokens);

/** Segmented prepare/select. Device I32 segments[2,S] gives (first,length) pairs
 * tiling packed [0,N) in order, all lengths positive. For column i in (f,l),
 * p = prefix+i-f; prefix >= 0 and prefix+l <= 262144. N in [1,8192].
 * Projection [640,N], positions [N,3], weights and q [512,N] follow prepare.
 * Each segment independently continues the same read-only BF16 tail[448].
 * On completion of group g, write its ordinary pooled/normalized/rotated key
 * at local_keys[:,i], BF16[128,N]; other columns remain untouched. No tail
 * is advanced, and an incomplete final group is not pooled. No workspace.
 *
 * Select uses the ordinary score, cutoff tie, padding and ascending group-ID
 * contract, reading g < prefix/4 from keys[128,16,M] through tables[L,R]
 * and row[1], and later complete groups from local_keys[:,f+4*g+3-prefix].
 * Outputs ids[512,N], counts[N]. max_context bounds prefix+max(l), NOT N.
 * Only complete shared groups need mapped pages. All views contiguous, q and
 * both key tensors 16-byte aligned, outputs and workspace disjoint from each
 * other and all inputs. Neither form writes any shared state. Stream ordered.
 */
void qsa_index_prepare_segmented(const Tensor& projection, const Tensor& positions,
                                 const Tensor& q_weight, const Tensor& k_weight,
                                 const Tensor& segments, int prefix, const Tensor& tail,
                                 Tensor& local_keys, Tensor& q, cudaStream_t stream);
void qsa_index_select_segmented(const Tensor& q, const Tensor& keys, const Tensor& tables,
                                const Tensor& row, const Tensor& segments, int prefix,
                                const Tensor& local_keys, int max_context, Tensor& ids,
                                Tensor& counts, WorkspaceArena& workspace, cudaStream_t stream);
std::size_t qsa_index_select_segmented_workspace_capacity_bytes(int max_context, int min_columns,
                                                                int max_columns);

} // namespace ninfer::ops
