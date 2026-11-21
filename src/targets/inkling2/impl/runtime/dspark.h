#pragma once

// Inkling2 DSpark drafter schedule (`mtp.safetensors`): the context K/V every committed position
// appends from its target taps, the Markov head's per-lane feature, and one block proposal per
// round. docs/maintainer/inkling-2-mini-model.md owns the mathematics and
// tools/reference/inkling2_mini/dspark.py is its oracle.

#include <ninfer/targets/inkling2/model_view.h>

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/bidirectional_gqa_attention.h"
#include "ninfer/ops/embedding_rmsnorm.h"
#include "ninfer/ops/kv_cache_append_prefix.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/recurrent_readout.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/silu_mul.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ninfer::targets::inkling2::detail {

// The drafter's persistent state, bound from the Program's persistent region. Draft layers 0 and 2
// are sliding: their rings are two extra layers of the target's ring cache, so they share its
// capacity, its rollback slack and its lane-state transfers. Draft layer 1 keeps its context in
// two BF16 planes of the global pool, so its pages follow the lane's target pages.
struct DSparkState {
    std::array<CyclicKVCacheLayerView, 2> rings; // draft layers 0 and 2
    PagedKVBatchLayerView global;                // draft layer 1
    Tensor features;      // BF16 [hidden, lanes]: f_rnn of each lane's last committed position
    Tensor folded_weight; // BF16 [markov_rank, vocab_rows]: unembed @ hidden_out.weight
    Tensor folded_bias;   // BF16 [vocab_rows]: unembed @ hidden_out.bias
    Tensor block;         // BF16 [hidden, block * lanes]: every column is mask_embed
    Tensor roots;         // I32 [lanes]: row b's anchor column b * block
    // I32: for every batch B in 1..lanes, at offset (block - 1) * B * (B - 1) / 2, the block
    // columns b * block + 1 + i of the proposals, step-major (entry i * B + b).
    Tensor steps;

    [[nodiscard]] Tensor step_columns(std::int32_t drafts, std::int32_t batch) const {
        const std::int32_t per_row = static_cast<std::int32_t>(block.ne[1] / roots.ne[0]) - 1;
        return steps.slice(0, per_row * batch * (batch - 1) / 2, drafts * batch);
    }
};

// Draft context append of T = W * B span columns, after the span's own buffers.
struct DSparkContextBuffers {
    Tensor mix;    // BF16 [hidden, T]
    Tensor key;    // BF16 [kv, T]
    Tensor value;  // BF16 [kv, T]
    Tensor normed; // BF16 [kv, T]
    Tensor rows;   // BF16 [hidden, B]: the feature each row keeps
};

template <class Variant>
struct DSpark {
    using Text    = typename Variant::TextConfig;
    using Config  = typename Variant::DSparkConfig;
    using Model   = typename Variant::ModelView;
    using Weights = typename Model::DSpark;

    static constexpr float kEps           = Text::rms_epsilon;
    static constexpr std::int32_t kBlock  = Config::block_size;
    static constexpr std::int32_t kHidden = Config::hidden;
    static constexpr std::int32_t kKv     = Config::kv_heads * Config::head_dim;
    static constexpr std::int32_t kQuery  = Config::query_heads * Config::head_dim;
    static constexpr std::int32_t kRank   = Config::markov_rank;
    // Feature row of `fuse` the Markov head's f_rnn reads (rows 0..2 belong to the layers).
    static constexpr std::int32_t kMarkovFeature = Config::layers;

    static_assert(Config::layers == 3 && Config::local_layer_ids[0] == 0 &&
                      Config::local_layer_ids[1] == 2,
                  "the drafter schedule is two sliding layers around one global layer");

    using ContextBuffers = DSparkContextBuffers;

    template <class Arena>
    [[nodiscard]] static ContextBuffers allocate_context(Arena& arena, std::int32_t width,
                                                         std::int32_t batch) {
        const std::int32_t t = width * batch;
        ContextBuffers out;
        out.mix    = arena.alloc(DType::BF16, {kHidden, t});
        out.key    = arena.alloc(DType::BF16, {kKv, t});
        out.value  = arena.alloc(DType::BF16, {kKv, t});
        out.normed = arena.alloc(DType::BF16, {kKv, t});
        out.rows   = arena.alloc(DType::BF16, {kHidden, batch});
        return out;
    }

    // One proposal round for B rows and K proposals.
    struct ProposeBuffers {
        Tensor feature, root;             // BF16 [hidden, B]
        Tensor x, y, residual;            // BF16 [hidden, block * B]
        Tensor q, q_normed, attention;    // BF16 [query, block * B]
        Tensor k, k_normed, v;            // BF16 [kv, block * B]
        Tensor gate, up, mid;             // BF16 [intermediate, block * B]
        Tensor hidden;                    // BF16 [hidden, K, B]
        Tensor gathered, step_hidden;     // BF16 [hidden, B, K]
        Tensor context;                   // FP32 [3 * rank, B, K]
        Tensor base;                      // BF16 [vocab_rows, B, K]
        Tensor state, next_state, latent; // BF16 [rank, B]
    };

    template <class Arena>
    [[nodiscard]] static ProposeBuffers allocate_propose(Arena& arena, std::int32_t drafts,
                                                         std::int32_t batch) {
        const std::int32_t t = kBlock * batch;
        ProposeBuffers out;
        out.feature     = arena.alloc(DType::BF16, {kHidden, batch});
        out.root        = arena.alloc(DType::BF16, {kHidden, batch});
        out.x           = arena.alloc(DType::BF16, {kHidden, t});
        out.y           = arena.alloc(DType::BF16, {kHidden, t});
        out.residual    = arena.alloc(DType::BF16, {kHidden, t});
        out.q           = arena.alloc(DType::BF16, {kQuery, t});
        out.q_normed    = arena.alloc(DType::BF16, {kQuery, t});
        out.attention   = arena.alloc(DType::BF16, {kQuery, t});
        out.k           = arena.alloc(DType::BF16, {kKv, t});
        out.k_normed    = arena.alloc(DType::BF16, {kKv, t});
        out.v           = arena.alloc(DType::BF16, {kKv, t});
        out.gate        = arena.alloc(DType::BF16, {Config::intermediate, t});
        out.up          = arena.alloc(DType::BF16, {Config::intermediate, t});
        out.mid         = arena.alloc(DType::BF16, {Config::intermediate, t});
        out.hidden      = arena.alloc(DType::BF16, {kHidden, drafts, batch});
        out.gathered    = arena.alloc(DType::BF16, {kHidden, batch, drafts});
        out.step_hidden = arena.alloc(DType::BF16, {kHidden, batch, drafts});
        out.context     = arena.alloc(DType::FP32, {3 * kRank, batch, drafts});
        out.base        = arena.alloc(DType::BF16, {Text::vocab_rows, batch, drafts});
        out.state       = arena.alloc(DType::BF16, {kRank, batch});
        out.next_state  = arena.alloc(DType::BF16, {kRank, batch});
        out.latent      = arena.alloc(DType::BF16, {kRank, batch});
        return out;
    }

    // Op workspace a proposal round of B rows needs after its buffers, for every context length up
    // to `max_context`.
    [[nodiscard]] static std::size_t propose_op_bytes(std::int32_t max_context,
                                                      std::int32_t batch) {
        return std::max({ops::block_context_workspace_bytes(true, max_context, kBlock, batch),
                         ops::block_context_workspace_bytes(false, max_context, kBlock, batch),
                         ops::sampling_workspace_capacity_bytes(Text::token_domain, batch, batch)});
    }

    // Startup composition of the Markov head's readout with the target's output head, once.
    static void fold(const Model& model, const DSparkState& state, cudaStream_t stream) {
        const Weights& w  = *model.dspark;
        Tensor weight     = state.folded_weight;
        Tensor bias       = state.folded_bias;
        const Tensor head = matrix(model.unembed);
        const Tensor hout = matrix(w.hidden_out);
        ops::fold_affine_readout(head, hout, w.hidden_out_bias, weight, bias, stream);
        Tensor block = state.block;
        for (std::int32_t column = 0; column < block.ne[1]; ++column) {
            CUDA_CHECK(cudaMemcpyAsync(block.slice(1, column, 1).data, w.mask_embed.data,
                                       w.mask_embed.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
    }

    // The draft context K/V of span columns: for every row b and column j < counts[b], draft layer
    // l stores K/V at absolute position positions[j,b] of lane lanes[b], computed from the four
    // target taps of that column. A span wider than the window (one row, prefill) stores only its
    // last `ring_counts` columns, from `ring_first` on, in the sliding layers.
    static void append_context(const Model& model, const std::array<Tensor, 4>& taps,
                               const Tensor& positions, const Tensor& counts,
                               const Tensor& ring_counts, std::int32_t ring_first,
                               const Tensor& lanes, std::int32_t width, std::int32_t batch,
                               const DSparkState& state, ContextBuffers& b, cudaStream_t stream) {
        const Weights& w      = *model.dspark;
        const std::int32_t t  = width * batch;
        const Tensor flat     = positions.view({t});
        Tensor normed         = b.normed.view({Config::head_dim, Config::kv_heads, t});
        const Tensor key      = normed.view({Config::head_dim, Config::kv_heads, width, batch});
        const Tensor value    = b.value.view({Config::head_dim, Config::kv_heads, width, batch});
        const Tensor position = positions.view({width, batch});
        for (int layer = 0; layer < Config::layers; ++layer) {
            const DSparkLayerWeights& l = w.layers[static_cast<std::size_t>(layer)];
            ops::weighted_mix_rmsnorm(taps, fuse_row(w, layer), l.context_norm, kEps, b.mix,
                                      stream);
            ops::linear(b.mix, l.context_key, b.key, stream);
            ops::linear(b.mix, l.context_value, b.value, stream);
            ops::rmsnorm(b.key.view({Config::head_dim, Config::kv_heads, t}), l.context_key_norm,
                         kEps, false, normed, stream);
            ops::rope(flat, Config::head_dim, Config::rope_theta, normed, stream);
            if (layer == 1) {
                const ops::KVCacheAppendPrefixExecutionEnvelope envelope{
                    0, static_cast<std::uint32_t>(width)};
                ops::kv_cache_append_prefix(key, value, position, counts, lanes, envelope,
                                            state.global, stream, PagedKVPlaneOrder::PageMajor);
                continue;
            }
            const std::int32_t tail = width - ring_first;
            const ops::KVCacheAppendPrefixExecutionEnvelope envelope{
                0, static_cast<std::uint32_t>(tail)};
            const CyclicKVCacheLayerView& ring = state.rings[layer == 0 ? 0 : 1];
            if (ring_first == 0) {
                ops::kv_cache_append_prefix(key, value, position, ring_counts, lanes, envelope,
                                            ring, stream);
            } else {
                ops::kv_cache_append_prefix(key.slice(2, ring_first, tail),
                                            value.slice(2, ring_first, tail),
                                            position.slice(0, ring_first, tail), ring_counts, lanes,
                                            envelope, ring, stream);
            }
        }
    }

    // f_rnn of every span column into b.mix: the Markov head's mix of the column's taps.
    static void features(const Model& model, const std::array<Tensor, 4>& taps, ContextBuffers& b,
                         cudaStream_t stream) {
        const Weights& w = *model.dspark;
        ops::weighted_mix_rmsnorm(taps, fuse_row(w, kMarkovFeature), w.markov_norm, kEps, b.mix,
                                  stream);
    }

    struct ProposeInputs {
        Tensor anchors;        // I32 [B]: the uncommitted token at each row's position L
        Tensor lengths;        // I32 [B]: L, the committed context of each row
        Tensor lanes;          // I32 [B]
        Tensor positions;      // I32 [block, B]: L + j
        Tensor step_positions; // I32 [B, K] step-major: L + 1 + i, proposal i's position
        // Device SamplingConfig[B]: each row's parameters without penalty counts.
        const ops::SamplingConfig* sampling = nullptr;
        std::int32_t max_context            = 0; // envelope of lengths
    };

    // Proposes K tokens per row: drafts I32 [B,K] and their logits BF16 [vocab_rows,B,K], both
    // step-major. The block is the anchor's normed embedding then `block - 1` mask columns; every
    // draft layer attends the whole block and the row's committed context. Proposal i is drawn
    // from its logits under the row's sampling parameters with the SpeculativeDraft purpose at
    // position L + 1 + i, and feeds the Markov recurrence of proposal i + 1.
    static void propose(const Model& model, const DSparkState& state, const ProposeInputs& in,
                        std::int32_t drafts_per_row, std::int32_t batch, WorkspaceArena& workspace,
                        Tensor& drafts, Tensor& logits, cudaStream_t stream) {
        const Weights& w     = *model.dspark;
        const std::int32_t k = drafts_per_row;
        const std::int32_t t = kBlock * batch;
        auto scope           = workspace.scope();
        ProposeBuffers b     = allocate_propose(workspace, k, batch);

        ops::gather_bf16_columns(state.features, in.lanes, b.feature, stream);
        ops::embedding_rmsnorm(in.anchors, model.embedding, model.embedding_norm, kEps, b.root,
                               stream);
        CUDA_CHECK(cudaMemcpyAsync(b.x.data, state.block.data, b.x.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        ops::scatter(b.root, state.roots.slice(0, 0, batch), b.x, stream);

        const Tensor flat = in.positions.view({t});
        for (int layer = 0; layer < Config::layers; ++layer) {
            const DSparkLayerWeights& l = w.layers[static_cast<std::size_t>(layer)];
            ops::rmsnorm(b.x, l.input_norm, kEps, false, b.y, stream);
            ops::linear(b.y, l.query, b.q, stream);
            ops::linear(b.y, l.key, b.k, stream);
            ops::linear(b.y, l.value, b.v, stream);
            Tensor qn = b.q_normed.view({Config::head_dim, Config::query_heads, t});
            Tensor kn = b.k_normed.view({Config::head_dim, Config::kv_heads, t});
            ops::rmsnorm(b.q.view({Config::head_dim, Config::query_heads, t}), l.query_norm, kEps,
                         false, qn, stream);
            ops::rmsnorm(b.k.view({Config::head_dim, Config::kv_heads, t}), l.key_norm, kEps, false,
                         kn, stream);
            ops::rope(flat, Config::head_dim, Config::rope_theta, qn, kn, stream);
            const ops::BlockContextCache cache =
                layer == 1 ? ops::BlockContextCache(state.global)
                           : ops::BlockContextCache(state.rings[layer == 0 ? 0 : 1]);
            Tensor attention =
                b.attention.view({Config::head_dim, Config::query_heads, kBlock, batch});
            ops::bidirectional_gqa_attention(
                qn.view({Config::head_dim, Config::query_heads, kBlock, batch}),
                kn.view({Config::head_dim, Config::kv_heads, kBlock, batch}),
                b.v.view({Config::head_dim, Config::kv_heads, kBlock, batch}), in.lengths, in.lanes,
                cache, in.max_context, workspace, attention, stream);
            ops::linear(b.attention, l.output, b.residual, stream);
            ops::residual_add(b.residual, b.x, stream);
            ops::rmsnorm(b.x, l.post_attention_norm, kEps, false, b.y, stream);
            ops::linear(b.y, l.gate, b.gate, stream);
            ops::linear(b.y, l.up, b.up, stream);
            ops::silu_mul(b.gate, b.up, b.mid, stream);
            ops::linear(b.mid, l.down, b.residual, stream);
            ops::residual_add(b.residual, b.x, stream);
        }

        // The proposal columns 1..K of every row, normed: row-major for the Markov context and
        // step-major for the base logits, so every step reads one contiguous [vocab_rows, B].
        for (std::int32_t row = 0; row < batch; ++row) {
            Tensor hidden = b.hidden.slice(2, row, 1).view({kHidden, k});
            ops::rmsnorm(b.x.slice(1, row * kBlock + 1, k), w.norm, kEps, false, hidden, stream);
        }
        Tensor gathered = b.gathered.view({kHidden, k * batch});
        ops::gather_bf16_columns(b.x, state.step_columns(k, batch), gathered, stream);
        Tensor step_hidden = b.step_hidden.view({kHidden, k * batch});
        ops::rmsnorm(gathered, w.norm, kEps, false, step_hidden, stream);
        Tensor base = b.base.view({Text::vocab_rows, k * batch});
        ops::linear(step_hidden, model.unembed, base, stream);

        const Tensor rnn = matrix(w.rnn_projection);
        ops::recurrent_context(b.hidden, b.feature, rnn, w.rnn_bias, b.context, stream);
        CUDA_CHECK(cudaMemsetAsync(b.state.data, 0, b.state.bytes(), stream));
        const Tensor table = matrix(w.markov_embedding);
        Tensor previous    = in.anchors;
        for (std::int32_t step = 0; step < k; ++step) {
            ops::recurrent_gate(b.context.slice(2, step, 1).view({3 * kRank, batch}), rnn, b.state,
                                table, previous, b.next_state, b.latent, stream);
            std::swap(b.state, b.next_state);
            const Tensor step_base = b.base.slice(2, step, 1).view({Text::vocab_rows, batch});
            Tensor out             = logits.slice(2, step, 1).view({Text::vocab_rows, batch});
            ops::projected_softcap(step_base, b.latent, state.folded_weight, state.folded_bias,
                                   Config::logit_softcap, out, stream);
            Tensor proposal = drafts.slice(1, step, 1).view({batch});
            ops::sample(out, proposal, Text::token_domain, in.sampling,
                        in.step_positions.slice(1, step, 1).view({batch}),
                        ops::kSamplePurposeSpeculativeDraft, workspace, stream);
            previous = proposal;
        }
    }

private:
    [[nodiscard]] static Tensor matrix(const Weight& w) {
        return Tensor(const_cast<void*>(w.payload), DType::BF16, {w.k, w.n});
    }

    [[nodiscard]] static Tensor fuse_row(const Weights& w, int row) {
        return w.fuse.slice(1, row, 1).view({4});
    }
};

} // namespace ninfer::targets::inkling2::detail
