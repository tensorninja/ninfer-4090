#pragma once

#include <ninfer/targets/inkling2/decision.h>
#include <ninfer/targets/inkling2/lane_state.h>
#include <ninfer/targets/inkling2/schedule.h>

#include <array>
#include <cstdint>

namespace ninfer::targets::inkling2_mini::detail {

// Dimensions of thinkingmachines/Inkling-2-Mini @ ed40e7da (config.json `text_config`).
struct TextConfig {
    static constexpr int hidden       = 2304;
    static constexpr int layers       = 24;
    static constexpr int block_layers = 6; // n_layers_per_attn_res_block
    static constexpr int core_begin   = 6; // loop_config.core_start
    static constexpr int core_end     = 18;
    static constexpr int passes       = 3;
    static constexpr int gate_rank    = 64;
    static constexpr int loop_streams = 4; // attn, k, v, mlp

    static constexpr int query_heads     = 24;
    static constexpr int kv_heads        = 8;
    static constexpr int head_dim        = 128;
    static constexpr int query_size      = query_heads * head_dim;
    static constexpr int kv_size         = kv_heads * head_dim;
    static constexpr int relative_dim    = 16;   // d_rel
    static constexpr int relative_extent = 1024; // rel_extent
    static constexpr int relative_size   = query_heads * relative_dim;
    static constexpr int sliding_window  = 1024;
    static constexpr int conv_kernel     = 4;
    // Per-head dynamic conv taps of a global layer's k and v (kv_heads * conv_kernel rows).
    static constexpr int dynamic_taps = kv_heads * conv_kernel;

    static constexpr int experts             = 128;
    static constexpr int experts_per_token   = 8;
    static constexpr int expert_intermediate = 1152;
    static constexpr int nvfp4_expert_layers = 20; // layers [0,20) are NVFP4, the rest MXFP8

    static constexpr int vocab_rows   = 201024;
    static constexpr int token_domain = 200058;
    static constexpr int eos_token    = 200006;
    static constexpr int max_positions = 1048576; // max_position_embeddings

    static constexpr float rms_epsilon       = 1.0e-6F;
    static constexpr float logit_softcap     = 30.0F;
    static constexpr float mlp_gate_softcap  = 4.0F;
    static constexpr float mlp_up_softcap    = 25.0F;
    static constexpr float route_scale       = 8.0F;
    static constexpr float query_clip        = 22.627416997969522F;
    static constexpr float relative_clip     = 8.0F;
    static constexpr int log_scaling_floor   = 8192;
    static constexpr float log_scaling_alpha = 0.1F;

    // The registered draft block is 8 tokens: one verify round is at most 8 columns.
    static constexpr int verify_columns = 8;

    static constexpr std::array<int, 4> global_layer_ids{5, 11, 17, 23};
    static constexpr int global_layers = static_cast<int>(global_layer_ids.size());

    [[nodiscard]] static constexpr bool is_global(int layer) {
        for (const int id : global_layer_ids) {
            if (id == layer) { return true; }
        }
        return false;
    }

    [[nodiscard]] static constexpr int global_index(int layer) {
        int index = 0;
        for (const int id : global_layer_ids) {
            if (id == layer) { return index; }
            ++index;
        }
        return -1;
    }

    [[nodiscard]] static constexpr int sliding_index(int layer) {
        int index = 0;
        for (int candidate = 0; candidate < layer; ++candidate) {
            index += is_global(candidate) ? 0 : 1;
        }
        return is_global(layer) ? -1 : index;
    }

    [[nodiscard]] static constexpr bool nvfp4_experts(int layer) {
        return layer < nvfp4_expert_layers;
    }
};

// config.json `mtp_config`.
struct DSparkConfig {
    static constexpr int layers       = 3;
    static constexpr int hidden       = TextConfig::hidden;
    static constexpr int intermediate = 9216;
    static constexpr int query_heads  = 24;
    static constexpr int kv_heads     = 8;
    static constexpr int head_dim     = 128;
    static constexpr int block_size   = 8;
    static constexpr int markov_rank  = 256;
    static constexpr int rnn_input    = 5120;
    static constexpr float rope_theta = 1.0e6F;
    // The proposal logits' tanh softcap (the Markov head's, equal to the target's).
    static constexpr float logit_softcap = 30.0F;
    static constexpr std::array<int, 2> local_layer_ids{0, 2};
    // Visits whose input hidden state the drafter reads, plus the final output (48).
    static constexpr std::array<int, 4> target_visits{5, 23, 41, 48};
};

// System One decisions (docs/maintainer/inkling-2-mini-lora-adapters.md): the decision adapter's
// pointer head projects final-norm readouts of width `hidden` to `pointer_dim`. It rides in the
// adapter's LoRA slot, so decisions need the LoRA pool.
struct DecisionConfig {
    static constexpr int pointer_dim = inkling2::kDecisionPointerDim;
    static constexpr int hidden      = TextConfig::hidden;
};

// Embeddings: an embedding adapter's head projects the pooling token's final-norm readout of width
// `hidden` to its D, at most `max_dim`. It rides in the adapter's LoRA slot.
struct EmbeddingConfig {
    static constexpr int hidden  = TextConfig::hidden;
    static constexpr int max_dim = TextConfig::hidden;
};

// config.json `vision_config`.
struct VisionConfig {
    static constexpr int layers         = 23;
    static constexpr int width          = 1024;
    static constexpr int heads          = 16;
    static constexpr int mlp            = 4096;
    static constexpr int patch          = 20;
    static constexpr int patch_values   = 3 * patch * patch;
    static constexpr int position_grid  = 32;
    static constexpr int merge          = 2;
    static constexpr int projection     = 4096;
    static constexpr float norm_epsilon = 1.0e-5F;
};

static_assert(inkling2::kVisits<TextConfig> == 48);
static_assert(inkling2::kGlobalVisits<TextConfig> == 8);
static_assert(inkling2::kSlidingVisits<TextConfig> == 40);
static_assert(inkling2::maximum_blocks<TextConfig>() == 4);
static_assert(inkling2::LaneStateGeometry<TextConfig>::ring_rows == 1032);
static_assert(inkling2::LaneStateGeometry<TextConfig>::ring_padded_rows == 1152);
static_assert(inkling2::LaneStateGeometry<TextConfig>::ring_bytes == 188743680);
static_assert(inkling2::LaneStateGeometry<TextConfig>::conv_bytes == 17252352);

} // namespace ninfer::targets::inkling2_mini::detail
