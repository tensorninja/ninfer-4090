#pragma once

#include <cstdint>

namespace ninfer::targets::qwen4_35b_a3b::detail {

// Qwen4-35B-A3B Text dimensions (docs/maintainer/qwen4-35b-a3b-model.md §2-§7).
struct TextConfig {
    static constexpr int hidden       = 2048;
    static constexpr int layers       = 40;
    static constexpr int qsa_layers   = 10;
    static constexpr int gdn_layers   = 30;
    static constexpr int vocab_rows   = 248320;
    static constexpr int token_domain = 248077;
    static constexpr float rms_epsilon = 1.0e-6F;

    // Four-stream hyper-connections.
    static constexpr int hc_streams = 4;
    static constexpr int hc_rank    = 256;
    static constexpr int residual   = hc_streams * hidden;

    // QSA main attention.
    static constexpr int q_heads    = 16;
    static constexpr int kv_heads   = 2;
    static constexpr int head_dim   = 256;
    static constexpr int query_size = q_heads * head_dim; // 4096 (also the gate)
    static constexpr int kv_size    = kv_heads * head_dim; // 512
    static constexpr int rotary_dim = 64;
    static constexpr float rope_theta = 1.0e7F;
    static constexpr int qkgv_rows    = 2 * query_size + 2 * kv_size; // 9216
    // QSA indexer: four 128-wide query heads and one raw key.
    static constexpr int index_q_heads = 4;
    static constexpr int index_dim     = 128;
    static constexpr int index_rows    = (index_q_heads + 1) * index_dim; // 640
    static constexpr int index_budget  = 2048;
    static constexpr int index_ratio   = 4;

    // Gated DeltaNet.
    static constexpr int gdn_qk_heads   = 16;
    static constexpr int gdn_v_heads    = 32;
    static constexpr int gdn_head_dim   = 128;
    static constexpr int key_dim        = gdn_qk_heads * gdn_head_dim; // 2048
    static constexpr int value_dim      = gdn_v_heads * gdn_head_dim;  // 4096
    static constexpr int conv_dim       = 2 * key_dim + value_dim;     // 8192
    static constexpr int conv_kernel    = 4;
    static constexpr int conv_state     = conv_kernel - 1;
    static constexpr int qkvz_rows      = conv_dim + value_dim;        // 12288

    // Sparse MoE.
    static constexpr int experts           = 256;
    static constexpr int experts_per_token = 8;
    static constexpr int expert_width      = 512;

    // PLE before layer 1's attention read.
    static constexpr int ple_layer      = 1;
    static constexpr int ple_heads      = 16;
    static constexpr int ple_dim        = 128;
    static constexpr int ple_history    = 9;
    static constexpr int ple_base       = 10000000;
    static constexpr std::uint64_t ple_seed = 1234;
    static constexpr int ple_table_rows = 160003584;

    static constexpr int eos_token     = 248044;
    static constexpr int end_of_turn   = 248046;
    static constexpr int max_positions = 1048576;
};

// System One decisions: a decision adapter's pointer head projects the final mixer's output
// gated_residual_read(residual, final_mixer) of width `hidden` (Qwen4 has no final RMSNorm) to
// `pointer_dim` query and key rows. It rides in the adapter's LoRA slot.
struct DecisionConfig {
    static constexpr int pointer_dim = 256;
    static constexpr int hidden      = TextConfig::hidden;
};

// Embeddings: an embedding adapter's head projects the same final-mixer output to D <= max_dim
// rows plus a bias. It rides in the adapter's LoRA slot.
struct EmbeddingConfig {
    static constexpr int hidden  = TextConfig::hidden;
    static constexpr int max_dim = TextConfig::hidden;
};

// QSA layers are zero-based 3, 7, ..., 39.
[[nodiscard]] constexpr bool is_qsa_layer(int layer) noexcept { return layer % 4 == 3; }

inline constexpr float kAttentionScale = 0.0625F;
inline constexpr float kGdnScale       = 0.08838834764831845F;
// NInfer's qualification limit; the checkpoint's native 1,048,576 is not qualified.
inline constexpr std::uint32_t kQualifiedContext = 262144;

} // namespace ninfer::targets::qwen4_35b_a3b::detail
