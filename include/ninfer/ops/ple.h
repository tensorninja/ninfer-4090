#pragma once

#include "core/arena.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// Device tensors below are contiguous, dimension zero fastest. A segment table is I32 [2,B]
// of (first column, length) pairs tiling [0,N) in lane order, with N>0, 1<=B<=8. Empty lanes
// are allowed. The caller guarantees device index ranges; no Op reads indices back to the host.
// Storage is non-overlapping except for documented in-place writes. All launches are stream-
// ordered and capturable; borrowed storage must outlive the stream/graph consumers.
struct NgramHashParameters {
    std::int64_t multipliers[3], sizes[16], offsets[16];
    int vocabulary, eos;
};

// Derive the three odd splitmix64 multipliers and the layer's consecutive prime sizes (the
// first prime is >= base), with exclusive prefix offsets local to this embedding table.
NgramHashParameters make_ngram_parameters(int vocabulary, int eos, int base, int layer_index,
                                          std::uint64_t seed);

/** Hash I32 ids[N] to I32 rows[16,N]. Given current id x and two predecessors p,o, head h
 * selects offsets[h] + ((x*m0 XOR p*m1 [XOR o*m2 for h>=8]) mod sizes[h]). History is I32
 * [2,B], oldest first, initialized to [eos,eos]. Read missing predecessors from history and
 * replace o with eos if p==eos: EOS itself belongs to the preceding segment. Afterward each
 * lane's history is the raw trailing pair of concat(history, lane ids). No extra reset flag.
 * All IDs including EOS are in [0,vocabulary); positive multipliers must keep products in I64,
 * sizes are positive and global row IDs fit I32. Parameters captured by value. No workspace.
 */
void ngram_hash(const Tensor& ids, const Tensor& segments, Tensor& history,
                const NgramHashParameters& params, Tensor& rows, cudaStream_t stream);

/** Read-only shared-history form of ngram_hash. Same exact hash, EOS rule, shapes and
 * domain, except history is I32[2] and all S positive-length segments restart at that
 * same pair. segments[2,S] tiles [0,N); S is not bounded by the mutable lane count.
 * Only rows are written. No workspace. */
void ngram_hash_segmented(const Tensor& ids, const Tensor& segments, const Tensor& history,
                          const NgramHashParameters& params, Tensor& rows, cudaStream_t stream);

// Device address (including a mapped host address) of a row-record-k128-v1 payload.
struct PleRowTable {
    const void* records;
    std::size_t bytes;
    int rows;
    QType format;
};

/** Exact gather from Q4G64_F16S or W8G32_F16S records (storage-layouts.md §3.8).
 * I32 ids[16,N] are valid global rows. BF16 E[128*h+d,t] is RNE(code[id,d]*scale[id,group(d)]).
 * E is [2048,N]; no intermediate host transfer, state or workspace. Base is 4-byte aligned.
 */
void ple_lookup(const PleRowTable& table, const Tensor& ids, Tensor& embedding,
                cudaStream_t stream);

struct PleMixWeights {
    Tensor norm_key, norm_query, norm_conv; // BF16 [8192], offset gains
    Tensor conv;                            // BF16 [8192,4], tap zero oldest
    float epsilon;
};

/** Mix BF16 residual h[8192,N], key[8192,N] and shared value[2048,N] in place. Independently
 * per column and per contiguous 2048-channel stream, norm(x,w)=x*(1+w)/sqrt(mean(x²)+eps).
 * g=dot(norm(key,wk),norm(h,wq))/sqrt(2048), a=sigmoid(sign(g)*sqrt(max(abs(g),1e-6))),
 * u=a*value, z=norm(u,wc). At lane position t, v=sum(j=0..3, conv[:,j]*z[t-9+3*j]);
 * h += u + SiLU(v). Positions -9..-1 read incoming BF16 history[8192,9,B], oldest first.
 * A fresh history is zero. Positive finite epsilon. Every lane uses only its own columns.
 * ple_mix replaces history with tail_9(concat(history,z)); ple_mix_window leaves history
 * untouched and publishes z as BF16 [8192,N]. Any accepted prefix then has that same tail rule.
 * With a single shared history [8192,9], ple_mix_window also admits S positive-length
 * segments tiling N without the eight-lane bound: each starts from the same read-only
 * nine columns and returns only its own residual and normalized columns.
 * Neither entry owns a cursor. Workspace capacity is queried over inclusive packed N bounds.
 */
enum class PleMixForm { UpdateHistory, RecordWindow };
std::size_t ple_mix_workspace_bytes(PleMixForm form, int min_columns, int max_columns);
void ple_mix(Tensor& h, const Tensor& key, const Tensor& value, const PleMixWeights& weights,
             const Tensor& segments, Tensor& history, WorkspaceArena& workspace,
             cudaStream_t stream);
void ple_mix_window(Tensor& h, const Tensor& key, const Tensor& value, const PleMixWeights& weights,
                    const Tensor& segments, const Tensor& history, Tensor& normalized,
                    WorkspaceArena& workspace, cudaStream_t stream);

/** Commit an accepted prefix of a ple_mix_window record. With (first, length) = commits[:,b],
 * lane b's history becomes tail_9(concat(history, normalized[:, first .. first+length))): the
 * history ple_mix would have left after only those columns. length 0 leaves the lane unchanged.
 * normalized is BF16 [8192,N], commits I32 [2,B] with 0<=length<=9 and first+length<=N (the
 * pairs need not tile N), history BF16 [8192,9,B] updated in place. Exact copies, no workspace.
 */
void ple_mix_commit(const Tensor& normalized, const Tensor& commits, Tensor& history,
                    cudaStream_t stream);

} // namespace ninfer::ops
