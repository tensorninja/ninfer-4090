#pragma once

#include <array>
#include <cstdint>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

// Dimensions of meta-models/Muse-Glimmer-1.5-30B-INT4 @ a40eef96 (config.json `text_config`).
struct TextConfig {
    static constexpr int hidden        = 6656;
    static constexpr int intermediate  = 19968;
    static constexpr int layers        = 52;
    static constexpr int query_heads   = 32;
    static constexpr int kv_heads      = 2;
    static constexpr int head_dim      = 128;
    static constexpr int query_size    = query_heads * head_dim; // 4096, also the gate width
    static constexpr int kv_size       = kv_heads * head_dim;    // 256
    static constexpr int vocab_rows    = 202048;
    static constexpr int max_positions = 1048576; // max_position_embeddings

    // Layer i is global (full causal attention, NoPE) when i % 4 == 3, else sliding (RoPE).
    static constexpr int global_period  = 4;
    static constexpr int global_layers  = layers / global_period; // 13
    static constexpr int sliding_layers = layers - global_layers; // 39
    static constexpr int sliding_window = 2048;                   // keys with q - k < 2048
    static constexpr float rope_theta   = 500000.0F;

    static constexpr float rms_epsilon       = 1.0e-5F; // input, pre-FFN, final, q/k, embedding
    static constexpr float post_norm_epsilon = 1.0e-8F; // post-attention, post-FFN
    static constexpr float query_scale       = 3.87F;   // qk_scale_factor, after the query norm
    static constexpr float output_multiplier = 0.19611613513818404F;
    static constexpr float logit_softcap     = 20.0F;

    static constexpr int bos_token   = 200000;
    static constexpr int eos_token   = 200001; // <|end_of_text|>
    static constexpr int eom_token   = 200007;
    static constexpr int eot_token   = 200008; // <|eot|>
    static constexpr int pad_token   = 200018;
    static constexpr int video_token = 200091;
    static constexpr int image_token = 200092;

    // Q4G256_F16SO groups along K.
    static constexpr int weight_group = 256;

    [[nodiscard]] static constexpr bool is_global(int layer) {
        return layer % global_period == global_period - 1;
    }

    [[nodiscard]] static constexpr int global_index(int layer) { return layer / global_period; }

    [[nodiscard]] static constexpr int sliding_index(int layer) {
        return layer - layer / global_period;
    }
};

// The DFlash-2 assistant meta-models/Muse-Glimmer-1.5-30B-INT4-assistant @ 1966a87a.
struct AssistantConfig {
    static constexpr int layers         = 5;
    static constexpr int hidden         = TextConfig::hidden;
    static constexpr int intermediate   = TextConfig::intermediate;
    static constexpr int query_heads    = 32;
    static constexpr int kv_heads       = 8;
    static constexpr int head_dim       = 128;
    static constexpr int query_size     = query_heads * head_dim;
    static constexpr int kv_size        = kv_heads * head_dim; // 1024
    static constexpr int sliding_window = 2048;
    static constexpr float rope_theta   = 500000.0F;
    static constexpr float rms_epsilon  = 1.0e-5F;

    static constexpr int block_size = 16; // the anchor plus fifteen mask positions
    static constexpr int mask_token = 201818;
    // target_layer_ids as the config states them; the tap convention is the family's to apply.
    static constexpr std::array<int, 5> target_layer_ids{1, 13, 25, 37, 49};
    static constexpr int taps            = static_cast<int>(target_layer_ids.size());
    static constexpr int conv_kernel     = 2;
    static constexpr int conv_group      = 16;
    static constexpr int conv_groups     = hidden / conv_group;           // 416
    static constexpr int conv_projection = 2 * conv_kernel * conv_groups; // 1664
    static constexpr int selector_rank   = 256;
    static constexpr int selector_top_k  = 16;
};

// Decisions: a decision adapter's pointer head projects the final-norm hidden state of width
// `hidden` to `pointer_dim` query and key rows. It rides in the adapter's LoRA slot.
struct DecisionConfig {
    static constexpr int pointer_dim = 256;
    static constexpr int hidden      = TextConfig::hidden;
};

// Embeddings: an embedding adapter's head projects the same final-norm hidden state to D <= max_dim
// rows plus a bias. It rides in the adapter's LoRA slot.
struct EmbeddingConfig {
    static constexpr int hidden  = TextConfig::hidden;
    static constexpr int max_dim = TextConfig::hidden;
};

// The Vision tower, adapter and projection (config.json `vision_config`).
struct VisionConfig {
    static constexpr int layers            = 50;
    static constexpr int width             = 1536;
    static constexpr int heads             = 16;
    static constexpr int head_dim          = width / heads; // 96
    static constexpr int mlp               = 8960;
    static constexpr int patch             = 14;
    static constexpr int temporal          = 2;
    static constexpr int merge             = 2;
    static constexpr int patch_input       = 3 * temporal * patch * patch; // 1176
    static constexpr int position_grid     = 32; // learned 32x32 table, ij encoding
    static constexpr float rope_theta      = 10000.0F;
    static constexpr float norm_epsilon    = 1.0e-5F;
    static constexpr int adapter_input     = merge * merge * width; // 6144
    static constexpr int adapter_width     = 4096;
    static constexpr int video_compression = 4;
    static constexpr int max_image_tokens  = 4096;
    // Staged artifact planes, including alignment, for sizing the physical KV pool ceiling.
    static constexpr int staged_bytes = 1'655'198'720;
    // Full-attention layers; every other layer uses windowed attention.
    static constexpr std::array<int, 13> full_layers{3,  7,  11, 15, 19, 23, 27,
                                                     31, 35, 39, 43, 47, 49};
};

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
