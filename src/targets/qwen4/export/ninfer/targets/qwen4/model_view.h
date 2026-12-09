#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/ple.h"
#include "ninfer/types.h"
#include "runtime/lora/bank_view.h"
#include "targets/qwen_vl/vision_weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace ninfer::targets::qwen4 {

// The deepest MTP draft chain a Qwen4 Program runs per round.
inline constexpr std::uint32_t kMaximumMtpDrafts = 3;

// Startup features of the Qwen4 family. Speculative decoding is MTP with a fixed draft depth.
// Vision is resident (`on`) or leased into the KV pool's tail while an image encodes (`dynamic`).
struct StartupFeatures {
    bool vision                     = false;
    bool dynamic_vision             = false;
    std::uint32_t vision_max_tokens = 8192; // merged tokens of the largest encodable item
    std::uint32_t mtp_drafts        = 0;    // K drafts per round, 0 without MTP

    bool operator==(const StartupFeatures&) const = default;
};

// Reads options whose Vision mode the Engine has already resolved.
[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    if (options.vision_mode == VisionMode::Auto) {
        throw std::logic_error("Qwen4 startup features need a resolved Vision mode");
    }
    StartupFeatures out;
    out.vision            = options.vision_mode != VisionMode::Off;
    out.dynamic_vision    = options.vision_mode == VisionMode::Dynamic;
    out.vision_max_tokens = options.vision_max_tokens > 0 ? options.vision_max_tokens : 8192;
    const SpeculativeOptions& speculative = options.speculative;
    switch (speculative.backend) {
    case SpeculativeBackend::None:
        if (speculative.draft_tokens != 0 || speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("Qwen4 draft options require --spec mtp");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (speculative.draft_tokens == 0 || speculative.draft_tokens > kMaximumMtpDrafts) {
            throw std::invalid_argument("Qwen4 MTP accepts --draft-tokens 1..3");
        }
        if (speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "Qwen4 MTP drafts with the full output head; the artifact has no optimized head");
        }
        out.mtp_drafts = speculative.draft_tokens;
        break;
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DSpark:
        throw std::invalid_argument("Qwen4 speculative decoding supports MTP only");
    }
    return out;
}

// The registered shared-expert sites of one MoE. `gate` and `up` correct the FP32 gate and up
// before SwiGLU; `down` corrects the shared expert's FP32 output before its sigmoid gate and the
// combine. Routed experts carry no site.
struct LoraSharedExpertWeights {
    runtime::lora::SiteWeights gate;
    runtime::lora::SiteWeights up;
    runtime::lora::SiteWeights down;
};

// The registered sites of one QSA layer. `query` and `gate` are two row selections of the same
// source module, so they share one `a` plane and differ only in `b`. The indexer projection
// carries no site.
struct LoraQsaLayerWeights {
    runtime::lora::SiteWeights query;
    runtime::lora::SiteWeights gate;
    runtime::lora::SiteWeights key;
    runtime::lora::SiteWeights value;
    runtime::lora::SiteWeights output;
    LoraSharedExpertWeights shared_expert;
};

// The registered sites of one Gated DeltaNet layer. `query_key_value` corrects the 8192 raw
// convolution channels and `z` the output gate, both before the convolution and the gated RMSNorm
// read them; `a` and `b` correct the 32-row FP32 control projections before softplus and sigmoid.
struct LoraGdnLayerWeights {
    runtime::lora::SiteWeights query_key_value;
    runtime::lora::SiteWeights z;
    runtime::lora::SiteWeights a;
    runtime::lora::SiteWeights b;
    runtime::lora::SiteWeights output;
    LoraSharedExpertWeights shared_expert;
};

// The shared bank view plus every Text layer's site planes. The MTP draft layer, PLE, the
// hyper-connections and the vocabulary endpoints carry no site.
template <std::size_t kQsaLayers, std::size_t kGdnLayers>
struct LoraWeights : runtime::lora::BankView {
    std::array<LoraQsaLayerWeights, kQsaLayers> qsa_layers;
    std::array<LoraGdnLayerWeights, kGdnLayers> gdn_layers;
};

// The immutable populated model view of one Qwen4 package. Every attention and GDN mixer and
// every MoE has its own four-stream hyper-connection; leaf payloads are package-private types the
// package's three leaf families consume (attention projection with the indexer's projection, GDN
// projection/control, post-mixer).
template <class AttentionProjection, class GdnProjection, class PostMixer, std::size_t kQsaLayers,
          std::size_t kGdnLayers>
struct ModelView {
    using Lora = LoraWeights<kQsaLayers, kGdnLayers>;

    struct QsaLayer {
        ops::GatedResidualWeights attention_hc;
        AttentionProjection projection;
        Tensor query_norm;       // BF16 [256], offset gain
        Tensor key_norm;         // BF16 [256], offset gain
        Tensor index_query_norm; // FP32 [128], offset gain
        Tensor index_key_norm;   // FP32 [128], offset gain
        Weight output;           // [2048,4096]
        ops::GatedResidualWeights moe_hc;
        PostMixer post_mixer;
    };

    struct GdnLayer {
        ops::GatedResidualWeights attention_hc;
        GdnProjection projection;
        Tensor convolution; // BF16 [8192,4]
        Tensor norm;        // BF16 [128], plain gain
        Weight output;      // [2048,4096]
        ops::GatedResidualWeights moe_hc;
        PostMixer post_mixer;
    };

    struct Ple {
        Weight key_projection;   // [8192,2048]
        Weight value_projection; // [2048,2048]
        ops::PleMixWeights mix;
        ops::PleRowTable table; // mapped host
    };

    // The next-token draft layer: a stem over the target's pre-mixer residual and the next
    // token's embedding, one QSA + MoE layer with its own indexer and KV, and a read-only final
    // mixer. It shares the target's token embedding and output head.
    struct Mtp {
        Tensor embedding_norm;       // BF16 [2048], offset gain
        Tensor hidden_norm;          // BF16 [8192], offset gain, one RMS over all four streams
        Weight embedding_projection; // [2048,2048]
        Weight hidden_projection;    // [2048,2048], shared by the four streams
        QsaLayer layer;
        ops::GatedResidualWeights final_mixer;
    };

    DeviceArena* weights_arena = nullptr;
    // `dynamic`: the encoder weights pinned in host RAM, copied into each lease.
    const PinnedHostBuffer* pinned_vision = nullptr;
    StartupFeatures features;
    Weight token_embedding;
    std::array<QsaLayer, kQsaLayers> qsa_layers;
    std::array<GdnLayer, kGdnLayers> gdn_layers;
    Ple ple;
    ops::GatedResidualWeights final_mixer;
    Weight output_head;
    Mtp mtp; // populated when features.mtp_drafts != 0
    std::optional<qwen_vl::VisionWeights> vision; // resident encoder (`on`)
    // The adapter bank's view, present when the pool holds at least one adapter.
    std::optional<Lora> lora;
};

} // namespace ninfer::targets::qwen4
