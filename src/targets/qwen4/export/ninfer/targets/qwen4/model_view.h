#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/ple.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::qwen4 {

// The deepest MTP draft chain a Qwen4 Program runs per round.
inline constexpr std::uint32_t kMaximumMtpDrafts = 3;

// Startup features of the Qwen4 family. Speculative decoding is MTP with a fixed draft depth;
// Vision arrives with its own unit and is refused here until then.
struct StartupFeatures {
    bool vision                = false;
    std::uint32_t mtp_drafts   = 0; // K drafts per round, 0 without MTP

    bool operator==(const StartupFeatures&) const = default;
};

[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    StartupFeatures out;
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
    if (options.vision_mode == VisionMode::On || options.vision_mode == VisionMode::Dynamic) {
        throw std::invalid_argument("Qwen4 Vision is not available yet");
    }
    return out;
}

// The immutable populated model view of one Qwen4 package. Every attention and GDN mixer and
// every MoE has its own four-stream hyper-connection; leaf payloads are package-private types the
// package's three leaf families consume (attention projection with the indexer's projection, GDN
// projection/control, post-mixer).
template <class AttentionProjection, class GdnProjection, class PostMixer, std::size_t kQsaLayers,
          std::size_t kGdnLayers>
struct ModelView {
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
    StartupFeatures features;
    Weight token_embedding;
    std::array<QsaLayer, kQsaLayers> qsa_layers;
    std::array<GdnLayer, kGdnLayers> gdn_layers;
    Ple ple;
    ops::GatedResidualWeights final_mixer;
    Weight output_head;
    Mtp mtp; // populated when features.mtp_drafts != 0
};

} // namespace ninfer::targets::qwen4
