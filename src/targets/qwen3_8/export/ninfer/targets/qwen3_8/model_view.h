#pragma once

#include <functional>

#include <ninfer/targets/qwen3_8/startup_features.h>
#include "targets/qwen_vl/vision_weights.h"

#include "core/tensor.h"
#include "runtime/lora/bank_view.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer {

class DeviceArena;
class PinnedHostBuffer;
struct DeviceSpan;

namespace targets::qwen3_8 {

template <class ProjectionPayload, class PostMixerPayload>
struct FullAttentionWeights {
    Tensor input_norm;
    ProjectionPayload projection;
    Tensor query_norm;
    Tensor key_norm;
    Weight output;
    Tensor post_attention_norm;
    PostMixerPayload post_mixer;
};

template <class ProjectionPayload, class PostMixerPayload>
struct GdnWeights {
    Tensor input_norm;
    ProjectionPayload projection;
    Tensor convolution;
    Tensor norm;
    Weight output;
    Tensor post_attention_norm;
    PostMixerPayload post_mixer;
};

template <class AttentionPayload, class PostMixerPayload>
struct MtpWeights {
    Weight input_projection;
    Tensor embedding_norm;
    Tensor hidden_norm;
    Tensor input_norm;
    AttentionPayload attention;
    Tensor query_norm;
    Tensor key_norm;
    Weight output;
    Tensor post_attention_norm;
    PostMixerPayload post_mixer;
    Tensor final_norm;
};

struct OptimizedProposalWeights {
    Weight head;
    Tensor token_ids;
};

// The registered MLP sites of one layer. `gate` and `up` correct the two halves of the fused
// gate/up projection before SiLU(gate) * up; `down` corrects the down projection's output.
struct LoraMlpWeights {
    runtime::lora::SiteWeights gate;
    runtime::lora::SiteWeights up;
    runtime::lora::SiteWeights down;
};

// The registered sites of one full-attention layer. `query` and `gate` are two row selections of
// the same source module, so they share one `a` plane and differ only in `b`.
struct LoraFullLayerWeights {
    runtime::lora::SiteWeights query;
    runtime::lora::SiteWeights gate;
    runtime::lora::SiteWeights key;
    runtime::lora::SiteWeights value;
    runtime::lora::SiteWeights output;
    LoraMlpWeights mlp;
};

// The registered sites of one Gated DeltaNet layer. `query_key_value` corrects the concatenated
// q/k/value convolution channels and `z` the output gate, both before the convolution reads them.
// `a` and `b` correct the 48-row control projections before softplus and sigmoid.
struct LoraGdnLayerWeights {
    runtime::lora::SiteWeights query_key_value;
    runtime::lora::SiteWeights z;
    runtime::lora::SiteWeights a;
    runtime::lora::SiteWeights b;
    runtime::lora::SiteWeights output;
    LoraMlpWeights mlp;
};

// The shared bank view plus this family's per-layer site planes and its two vocabulary sites.
// `output_head` corrects the output projection's logits: a [rank, hidden] A and a [vocab, rank] B,
// which a draft head reading a vocabulary shortlist addresses through its token ids.
// `token_embedding` corrects every gathered embedding row: a [rank, vocab] A, whose column is the
// token's shrink, and a [hidden, rank] B.
template <std::size_t FullAttentionLayers, std::size_t GdnLayers>
struct LoraWeights : runtime::lora::BankView {
    std::array<LoraFullLayerWeights, FullAttentionLayers> full_layers;
    std::array<LoraGdnLayerWeights, GdnLayers> gdn_layers;
    runtime::lora::SiteWeights output_head;
    runtime::lora::SiteWeights token_embedding;
};

// A DFlash 2 block convolution: `projection` maps the normalized input to the packed
// [pre taps, post taps] grouped coefficients; `base` is BF16 [H, 2 taps, pre/post].
struct DFlashConvolutionWeights {
    Weight projection;
    Tensor base;
};

// `query`, `key` and `value` are row views of `query_key_value`; `context_key` and
// `context_value` project the target features with the same key/value rows.
struct DFlashLayerWeights {
    Tensor input_norm;
    Weight query_key_value;
    Weight query;
    Weight key;
    Weight value;
    Weight context_key;
    Weight context_value;
    Tensor query_norm;
    Tensor key_norm;
    Weight attention_output;
    Tensor post_attention_norm;
    Weight gate_up;
    Weight down;
    DFlashConvolutionWeights attention_convolution;
    DFlashConvolutionWeights mlp_convolution;
};

// The DFlash 2 candidate-path selector: projection BF16 [H, rank] (row r contiguous) and the
// predecessor/successor codebooks BF16 [rank, vocabulary] (one contiguous row per token).
struct DFlashSelectorWeights {
    Tensor projection;
    Tensor predecessor;
    Tensor successor;
};

template <std::size_t Layers>
struct DFlashWeights {
    Weight feature_projection;
    Tensor context_norm;
    std::array<DFlashLayerWeights, Layers> layers;
    Tensor final_norm;
    DFlashSelectorWeights selector;
};

template <class FullProjectionPayload, class GdnProjectionPayload, class MainPostMixerPayload,
          class MtpAttentionPayload, class MtpPostMixerPayload, class DFlashPayload,
          std::size_t FullAttentionLayers, std::size_t GdnLayers>
struct ModelView {
    using FullLayer = FullAttentionWeights<FullProjectionPayload, MainPostMixerPayload>;
    using GdnLayer  = GdnWeights<GdnProjectionPayload, MainPostMixerPayload>;
    using MtpLayer  = MtpWeights<MtpAttentionPayload, MtpPostMixerPayload>;
    using DFlash    = DFlashPayload;
    using Lora      = LoraWeights<FullAttentionLayers, GdnLayers>;

    const PinnedHostBuffer* pinned_vision = nullptr;
    DeviceArena* weights_arena = nullptr;
    Weight token_embedding;
    std::array<FullLayer, FullAttentionLayers> full_layers;
    std::array<GdnLayer, GdnLayers> gdn_layers;
    Tensor final_norm;
    Weight output_head;
    StartupFeatures features;
    std::optional<OptimizedProposalWeights> optimized_proposal;
    std::optional<MtpLayer> mtp;
    std::optional<DFlashPayload> dflash;
    std::optional<qwen_vl::VisionWeights> vision;
    std::optional<Lora> lora;
};

} // namespace targets::qwen3_8
} // namespace ninfer
