#pragma once

#include <ninfer/targets/qwen3_8/frontend.h>
#include <ninfer/targets/qwen3_8/hybrid_topology.h>
#include "targets/qwen_vl/vision_weights.h"

#include "core/tensor.h"

#include <array>
#include <cstdint>

namespace ninfer::targets::qwen3_8_27b::detail {

struct TextConfig {
    static constexpr int hidden       = 5120;
    static constexpr int layers       = 64;
    static constexpr int intermediate = 17408;

    // The output matrix is padded for the selected kernels. Only token IDs in
    // [0, token_domain) are tokenizer-addressable and valid sampling results.
    static constexpr int output_rows  = 248320;
    static constexpr int token_domain = static_cast<int>(qwen3_8::kTokenDomain);

    static constexpr int gdn_conv_kernel      = 4;
    static constexpr int gdn_conv_state_width = gdn_conv_kernel - 1;
    static constexpr int gdn_key_heads        = 16;
    static constexpr int gdn_key_head_dim     = 128;
    static constexpr int gdn_value_heads      = 48;
    static constexpr int gdn_value_head_dim   = 128;

    static constexpr int query_heads = 24;
    static constexpr int kv_heads    = 4;
    static constexpr int head_dim    = 256;
    static constexpr int rotary_dim  = 64;

    static constexpr int full_attention_interval = qwen3_8::kHybridAttentionInterval;
    static constexpr float rms_epsilon           = 1.0e-6F;
    static constexpr float rope_theta            = 1.0e7F;

    static constexpr int key_dim               = gdn_key_heads * gdn_key_head_dim;
    static constexpr int value_dim             = gdn_value_heads * gdn_value_head_dim;
    static constexpr int convolution_dim       = 2 * key_dim + value_dim;
    static constexpr int query_size            = query_heads * head_dim;
    static constexpr int kv_size               = kv_heads * head_dim;
    static constexpr int query_projection_rows = 2 * query_size;

    static constexpr int mtp_layers               = 1;
    static constexpr int mtp_input_rows           = 2 * hidden;
    static constexpr int mtp_attention_input_rows = 2 * query_size + 2 * kv_size;
    static constexpr int mtp_mlp_gate_up_rows     = 2 * intermediate;

    [[nodiscard]] static constexpr bool is_full_attention(int layer) {
        return qwen3_8::is_full_attention_layer(layer);
    }

    [[nodiscard]] static constexpr int full_attention_layers() {
        return qwen3_8::full_attention_layers(layers);
    }

    [[nodiscard]] static constexpr int gdn_layers() { return qwen3_8::gdn_layers(layers); }

    [[nodiscard]] static constexpr int full_attention_index(int layer) {
        return qwen3_8::full_attention_index(layer);
    }

    [[nodiscard]] static constexpr int gdn_index(int layer) { return qwen3_8::gdn_index(layer); }
};

static_assert(TextConfig::full_attention_layers() == 16);
static_assert(TextConfig::gdn_layers() == 48);

struct VisionConfig : qwen_vl::VisionBackboneConfig {
    static constexpr int output_hidden = TextConfig::hidden;
};

// The z-lab DFlash 2 drafter (docs/maintainer/qwen3.8-27b-model.md): five sliding-window layers
// with block-local dynamic convolutions around attention and MLP, and a candidate-path selector
// over the target head's top-16 candidates. It has no full-context layer.
struct DFlashConfig {
    static constexpr bool supported          = true;
    static constexpr int layers              = 5;
    static constexpr int local_layers        = 5;
    static constexpr int full_layers         = layers - local_layers;
    static constexpr int feature_layers      = 5;
    static constexpr int feature_rows        = feature_layers * TextConfig::hidden;
    static constexpr int hidden              = TextConfig::hidden;
    static constexpr int intermediate        = 17408;
    static constexpr int query_heads         = 32;
    static constexpr int kv_heads            = 8;
    static constexpr int head_dim            = 128;
    static constexpr int query_size          = query_heads * head_dim;
    static constexpr int kv_size             = kv_heads * head_dim;
    static constexpr int local_capacity      = 2048;
    static constexpr int mask_token          = 248070;
    static constexpr float rms_epsilon       = 1.0e-6F;
    static constexpr float rope_theta        = 1.0e7F;
    static constexpr float attention_scale   = 0.08838834764831845F;
    static constexpr QType weight_qtype      = QType::Q4G64_F16S;
    static constexpr bool fused_projections  = false;
    static constexpr bool block_convolution  = true;
    static constexpr int convolution_groups  = hidden / 16;
    static constexpr int convolution_rows    = 2 * 2 * convolution_groups;
    static constexpr bool candidate_selector = true;
    static constexpr int selector_top_k      = 16;
    static constexpr std::array<int, feature_layers> target_feature_layers{5, 19, 33, 47, 61};
};

// System One decisions (docs/maintainer/qwen3.8-27b-model.md). A decision adapter's pointer head
// projects final-norm readouts to `pointer_dim` and scores each option key against its question's
// decide query. The head rides in the adapter's LoRA slot, so decisions need the LoRA pool.
struct DecisionConfig {
    static constexpr bool supported    = true;
    static constexpr int pointer_dim   = 256;
    static constexpr int hidden        = TextConfig::hidden;
};

// Embeddings: an embedding adapter's head projects the pooling token's final-norm readout of width
// `hidden` to its D, at most `max_dim`. It rides in the adapter's LoRA slot.
struct EmbeddingConfig {
    static constexpr int hidden  = TextConfig::hidden;
    static constexpr int max_dim = TextConfig::hidden;
};

inline constexpr float kAttentionScale                   = 0.0625F;
inline constexpr float kGdnScale                         = 0.08838834764831845F;
inline constexpr std::uint32_t kPrefillChunkAlignment    = 128;
inline constexpr std::uint32_t kMaximumMtpDraftTokens    = 5;
inline constexpr std::uint32_t kMaximumDFlashDraftTokens = 7;
inline constexpr std::uint32_t kNativeContext            = 1048576;

} // namespace ninfer::targets::qwen3_8_27b::detail
