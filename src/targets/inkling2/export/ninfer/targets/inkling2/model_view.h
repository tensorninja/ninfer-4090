#pragma once

#include <functional>

#include "core/arena.h"
#include "core/tensor.h"
#include "runtime/lora/bank_view.h"
#include <ninfer/targets/inkling2/schedule.h>
#include <ninfer/targets/inkling2/startup_features.h>

#include <array>
#include <cstddef>
#include <optional>

namespace ninfer::targets::inkling2 {

// Semantic weight-view schema of the Inkling2 family. An exact package populates it from its
// artifact; the family schedules read it and pass the leaf payloads of its three leaf families
// (attention projection in a sliding and a global form, loop controller, post-mixer) back to the
// package's leaves. Every view is immutable after load.
//
// Shapes are given as Tensor `ne` (fastest axis first). A checkpoint matrix [N,K] is a Weight with
// n=N, k=K; a checkpoint depthwise conv weight [C,1,4] is a Tensor [4,C] (tap fastest, oldest
// tap first).

// Relative-position and clip parameters every attention visit reads.
struct AttentionGeometryWeights {
    Tensor query_clip_scale;    // BF16 [head_dim, query_heads]
    Tensor relative_clip_scale; // BF16 [relative_dim, query_heads]
    Tensor relative_profile;    // BF16 [relative_extent, relative_dim], distance fastest
};

// Sublayer weights every stored layer has besides attention and post-mixer leaves.
struct SublayerWeights {
    Tensor attention_conv; // BF16 [4, hidden]; convolves the attention output
    Tensor mlp_norm;       // BF16 [hidden]
    Tensor mlp_conv;       // BF16 [4, hidden]; convolves the MoE output
};

template <class AttentionProjection, class PostMixer>
struct SlidingLayerWeights {
    Tensor attention_norm; // BF16 [hidden]
    AttentionProjection projection;
    AttentionGeometryWeights geometry;
    Tensor key_conv;   // BF16 [4, kv_size], static
    Tensor value_conv; // BF16 [4, kv_size], static
    SublayerWeights sublayers;
    PostMixer post_mixer;
};

template <class AttentionProjection, class PostMixer>
struct GlobalLayerWeights {
    Tensor query_input_norm; // BF16 [hidden]
    Tensor key_input_norm;   // BF16 [hidden]
    Tensor value_input_norm; // BF16 [hidden]
    AttentionProjection projection;
    AttentionGeometryWeights geometry;
    Tensor key_conv_static_taps;   // BF16 [kv_size, 4]: row l is lag l, row 0 the current input
    Tensor value_conv_static_taps; // BF16 [kv_size, 4]
    SublayerWeights sublayers;
    PostMixer post_mixer;
};

// Attention-residual read queries, all FP32 and raw (the read applies 1/sqrt(hidden)).
template <std::size_t Layers, std::size_t CoreLayers>
struct ResidualQueryWeights {
    // attention[i] precedes layer i + 1: [hidden], or [hidden, 3] (q, k, v) before a global layer.
    std::array<Tensor, Layers - 1> attention;
    std::array<Tensor, Layers> mlp; // [hidden]
    Tensor output;                  // [hidden], the final read before `norm`
    Tensor cross_pass;              // [hidden, 2 * CoreLayers]: (attn, mlp) per core layer
    Tensor cross_pass_kv;           // [hidden, 2 * CoreLayers]: (k, v) per core layer
};

struct DSparkLayerWeights {
    Tensor input_norm;          // BF16 [hidden]
    Tensor context_norm;        // BF16 [hidden] (dflare_norm)
    Tensor post_attention_norm; // BF16 [hidden]
    Tensor query_norm;          // BF16 [head_dim]
    Tensor key_norm;            // BF16 [head_dim]
    Tensor context_key_norm;    // BF16 [head_dim]
    Weight query;               // [query_size, hidden]
    Weight key;                 // [kv_size, hidden]
    Weight value;               // [kv_size, hidden]
    Weight context_key;         // [kv_size, hidden]
    Weight context_value;       // [kv_size, hidden]
    Weight output;              // [hidden, query_size]
    Weight gate;                // [intermediate, hidden]
    Weight up;                  // [intermediate, hidden]
    Weight down;                // [hidden, intermediate]
};

template <std::size_t Layers>
struct DSparkWeights {
    Tensor fuse;       // BF16 [4, 4] (fuse_weight)
    Tensor mask_embed; // BF16 [hidden]
    Tensor norm;       // BF16 [hidden]
    std::array<DSparkLayerWeights, Layers> layers;
    // rnn_hidden Markov head.
    Tensor markov_norm;      // BF16 [hidden] (dflare_norm)
    Weight markov_embedding; // [vocab_rows, markov_rank] (markov_w1)
    Weight rnn_projection;   // [3 * markov_rank, rnn_input] (rnn_proj)
    Tensor rnn_bias;         // BF16 [3 * markov_rank]
    Weight hidden_out;       // [hidden, markov_rank]
    Tensor hidden_out_bias;  // BF16 [hidden]
};

struct VisionLayerWeights {
    Tensor norm1_weight, norm1_bias; // BF16 [width]
    Tensor norm2_weight, norm2_bias; // BF16 [width]
    Tensor scale1, scale2;           // BF16 [width] (layer scale)
    Weight query, key, value, out;   // [width, width]
    Tensor query_bias, key_bias, value_bias, out_bias;
    Weight fc1;      // [mlp, width]
    Tensor fc1_bias; // BF16 [mlp]
    Weight fc2;      // [width, mlp]
    Tensor fc2_bias; // BF16 [width]
};

template <std::size_t Layers>
struct VisionWeights {
    Tensor class_embedding;    // BF16 [width]
    Tensor class_position;     // BF16 [width]
    Weight patch_embedding;    // [width, 3 * patch * patch]
    Tensor position_embedding; // BF16 [width, grid * grid]
    Tensor pre_norm_weight;    // BF16 [width]
    Tensor pre_norm_bias;      // BF16 [width]
    std::array<VisionLayerWeights, Layers> layers;
    Weight projection_in;  // [4 * width, 4 * width]
    Weight projection_out; // [hidden, 4 * width]
};

// The banked LoRA sites of one stored layer (docs/maintainer/inkling-2-mini-lora-adapters.md). A
// core layer applies the same sites on each of its three visits. The expert sites are per-expert:
// `gate_up` reads the BF16 expert input, its rows interleaving gate and up like the base bank, and
// `down` reads the weighted SiTU row.
struct LoraLayerWeights {
    runtime::lora::SiteWeights query;    // wq_du: query input to [query_size]
    runtime::lora::SiteWeights relative; // wr_du: query input to [relative_size]
    runtime::lora::SiteWeights gate;     // gate_attn: query input to [query_size]
    runtime::lora::SiteWeights sink;     // attn_sink_proj: query input to [query_heads]
    runtime::lora::SiteWeights key;      // wk_dv: key input to [kv_size]
    runtime::lora::SiteWeights value;    // wv_dv: value input to [kv_size]
    runtime::lora::SiteWeights output;   // wo_ud: gated attention output to [hidden]
    runtime::lora::SiteWeights gate_up;  // experts w13: [E] x ([2304] -> [2304])
    runtime::lora::SiteWeights down;     // experts w2: [E] x ([1152] -> [2304])
};

template <std::size_t Layers>
struct LoraWeights : runtime::lora::BankView {
    std::array<LoraLayerWeights, Layers> layers;
};

template <class Variant>
struct ModelView {
    using Text              = typename Variant::TextConfig;
    using SlidingProjection = typename Variant::SlidingAttentionProjectionWeights;
    using GlobalProjection  = typename Variant::GlobalAttentionProjectionWeights;
    using LoopController    = typename Variant::LoopControllerWeights;
    using PostMixer         = typename Variant::PostMixerWeights;
    using SlidingLayer      = SlidingLayerWeights<SlidingProjection, PostMixer>;
    using GlobalLayer       = GlobalLayerWeights<GlobalProjection, PostMixer>;
    using DSpark            = DSparkWeights<Variant::DSparkConfig::layers>;
    using Vision            = VisionWeights<Variant::VisionConfig::layers>;
    using Lora              = LoraWeights<Text::layers>;

    static constexpr std::size_t global_layers  = Text::global_layers;
    static constexpr std::size_t sliding_layers = Text::layers - Text::global_layers;
    static constexpr std::size_t core_layers    = Text::core_end - Text::core_begin;

    const PinnedHostBuffer* pinned_vision = nullptr;
    DeviceArena* weights_arena = nullptr;
    StartupFeatures features;

    Tensor embedding;      // BF16 [hidden, vocab_rows]
    Tensor embedding_norm; // BF16 [hidden]
    // Indexed by the stored layer's rank among sliding or global layers.
    std::array<SlidingLayer, sliding_layers> sliding;
    std::array<GlobalLayer, global_layers> global;
    // Indexed by core layer (layer - core_begin); read by passes 1.. only.
    std::array<LoopController, core_layers> controllers;
    ResidualQueryWeights<Text::layers, core_layers> queries;
    Tensor final_norm; // BF16 [hidden]
    Weight unembed;    // [vocab_rows, hidden]

    std::optional<DSpark> dspark;
    std::optional<Vision> vision;
    // The resident adapter bank, present when the Engine was started with a LoRA pool.
    std::optional<Lora> lora;
};

} // namespace ninfer::targets::inkling2
