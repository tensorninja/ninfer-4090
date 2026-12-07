#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/ple.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace ninfer::targets::qwen4 {

// Startup features of the Qwen4 family. The Text Program runs without Vision and without
// speculative decoding; those arrive with their own units and are refused here until then.
struct StartupFeatures {
    bool vision = false;

    bool operator==(const StartupFeatures&) const = default;
};

[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::None) {
        throw std::invalid_argument("Qwen4 speculative decoding is not available yet");
    }
    if (options.vision_mode == VisionMode::On || options.vision_mode == VisionMode::Dynamic) {
        throw std::invalid_argument("Qwen4 Vision is not available yet");
    }
    return StartupFeatures{};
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

    DeviceArena* weights_arena = nullptr;
    StartupFeatures features;
    Weight token_embedding;
    std::array<QsaLayer, kQsaLayers> qsa_layers;
    std::array<GdnLayer, kGdnLayers> gdn_layers;
    Ple ple;
    ops::GatedResidualWeights final_mixer;
    Weight output_head;
};

} // namespace ninfer::targets::qwen4
