#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "runtime/lora/bank_view.h"
#include <ninfer/targets/muse_glimmer/startup_features.h>

#include <array>
#include <cstddef>
#include <optional>

namespace ninfer::targets::muse_glimmer {

// Semantic weight-view schema of the Muse Glimmer family. An exact package populates it from its
// artifact; the family schedules read it and pass the leaf payloads of its three leaf families
// (attention projection, dense feed-forward, assistant projection) back to the package's leaves.
// Every view is immutable after load.
//
// A Tensor gives `ne` (fastest axis first). A checkpoint matrix [N,K] is a Weight with n=N, k=K,
// whatever its package format. Query and key projection rows keep the checkpoint's half-split
// (rotate_half) order within each head.

// One decoder layer. The four norms are centered RMSNorm weights, applied as (1 + w):
// input and pre-feed-forward with the text epsilon, post-attention and post-feed-forward with
// the post-norm epsilon. A sliding layer and a global layer store the same objects; only the
// attention they feed differs (RoPE sliding window, or NoPE full causal attention).
template <class AttentionProjection, class FeedForward>
struct TextLayerWeights {
    Tensor input_norm; // BF16 [hidden]
    AttentionProjection attention;
    Tensor post_attention_norm;  // BF16 [hidden]
    Tensor pre_feedforward_norm; // BF16 [hidden]
    FeedForward feed_forward;
    Tensor post_feedforward_norm; // BF16 [hidden]
};

// One DFlash-2 assistant layer. Norms are plain RMSNorm weights (w, not 1 + w). Each sublayer has
// two short convolutions over the block (before and after the mixer): the BF16 projection maps
// the normed input to per-token coefficients [site(2), tap(2), group(hidden/16)] that add to the
// base kernel of each tap and channel.
template <class AssistantProjection>
struct AssistantLayerWeights {
    Tensor input_norm;                       // BF16 [hidden]
    Weight attention_convolution_projection; // [2 * 2 * hidden / 16, hidden], BF16
    Tensor attention_convolution_base;       // BF16 [hidden, tap, site] (checkpoint [2,2,hidden])
    Tensor query_norm;                       // BF16 [head_dim]
    Tensor key_norm;                         // BF16 [head_dim]
    Tensor post_attention_norm;              // BF16 [hidden]
    Weight mlp_convolution_projection;       // [2 * 2 * hidden / 16, hidden], BF16
    Tensor mlp_convolution_base;             // BF16 [hidden, tap, site]
    AssistantProjection projection;          // q, k, v, o and gate, up, down
};

template <class AssistantProjection, std::size_t Layers>
struct AssistantWeights {
    // Concatenated taps of the target layers [taps * hidden] to [hidden].
    Weight feature_projection;
    Tensor context_norm; // BF16 [hidden] (hidden_norm), applied after the feature projection
    std::array<AssistantLayerWeights<AssistantProjection>, Layers> layers;
    Tensor final_norm;                    // BF16 [hidden]
    Weight selector_hidden_projection;    // [rank, hidden], BF16
    Tensor selector_predecessor_codebook; // BF16 [rank, vocab_rows]
    Tensor selector_successor_codebook;   // BF16 [rank, vocab_rows]
};

// One Vision tower block: pre-norm LayerNorm attention and GELU MLP, every projection with bias.
struct VisionLayerWeights {
    Tensor norm1_weight, norm1_bias;                      // BF16 [width]
    Weight query, key, value, output;                     // [width, width]
    Tensor query_bias, key_bias, value_bias, output_bias; // BF16 [width]
    Tensor norm2_weight, norm2_bias;                      // BF16 [width]
    Weight fc1;                                           // [mlp, width]
    Tensor fc1_bias;                                      // BF16 [mlp]
    Weight fc2;                                           // [width, mlp]
    Tensor fc2_bias;                                      // BF16 [width]
};

template <std::size_t Layers>
struct VisionWeights {
    Weight patch_embedding;                // [width, 3 * temporal * patch * patch], BF16
    Tensor position_embedding;             // BF16 [width, grid * grid]
    Tensor pre_norm_weight, pre_norm_bias; // BF16 [width] (ln_pre)
    std::array<VisionLayerWeights, Layers> layers;
    Tensor post_norm_weight, post_norm_bias; // BF16 [width] (ln_post)
    Weight adapter_fc1;                      // [adapter, merge^2 * width], BF16, GELU follows
    Weight adapter_fc2;                      // [adapter, adapter], BF16
    Weight projection; // [hidden, adapter], BF16, into the Text embedding space
};

// The registered adapter sites of one decoder layer, banked over every resident slot. Each reads
// its projection's BF16 input before the per-token INT8 codec: query, key, value and the attention
// gate the attention-input-normed hidden state, output the sigmoid-gated attention, mlp_gate and
// mlp_up the pre-feed-forward-normed hidden state, mlp_down the SwiGLU product.
struct LoraLayerWeights {
    runtime::lora::SiteWeights query;
    runtime::lora::SiteWeights key;
    runtime::lora::SiteWeights value;
    runtime::lora::SiteWeights gate;
    runtime::lora::SiteWeights output;
    runtime::lora::SiteWeights mlp_gate;
    runtime::lora::SiteWeights mlp_up;
    runtime::lora::SiteWeights mlp_down;
};

// The bank view with every decoder layer's sites, indexed by decoder layer.
template <std::size_t Layers>
struct LoraWeights : runtime::lora::BankView {
    std::array<LoraLayerWeights, Layers> layers;
};

template <class Variant>
struct ModelView {
    using Text                = typename Variant::TextConfig;
    using AttentionProjection = typename Variant::AttentionProjectionWeights;
    using FeedForward         = typename Variant::FeedForwardWeights;
    using AssistantProjection = typename Variant::AssistantProjectionWeights;
    using Layer               = TextLayerWeights<AttentionProjection, FeedForward>;
    using Assistant = AssistantWeights<AssistantProjection, Variant::AssistantConfig::layers>;
    using Vision    = VisionWeights<Variant::VisionConfig::layers>;
    using Lora      = LoraWeights<Text::layers>;

    static constexpr std::size_t global_layers  = Text::global_layers;
    static constexpr std::size_t sliding_layers = Text::layers - Text::global_layers;

    const PinnedHostBuffer* pinned_vision = nullptr; // dynamic Vision's staged weights
    DeviceArena* weights_arena            = nullptr;
    StartupFeatures features;

    // Q4 token table in mapped host memory: the gather reads each requested row over PCIe. The
    // Text input is its row after weightless RMSNorm; the assistant reads the raw row.
    Weight embedding; // [vocab_rows, hidden]
    // Indexed by the layer's rank among sliding or global layers (TextConfig).
    std::array<Layer, sliding_layers> sliding;
    std::array<Layer, global_layers> global;
    Tensor final_norm;  // BF16 [hidden], plain RMSNorm weight
    Weight output_head; // [vocab_rows, hidden]

    std::optional<Assistant> assistant;
    std::optional<Vision> vision;
    // The adapter bank, bound at startup; absent without a pool. The DFlash-2 assistant and Vision
    // carry no site.
    std::optional<Lora> lora;
};

} // namespace ninfer::targets::muse_glimmer
