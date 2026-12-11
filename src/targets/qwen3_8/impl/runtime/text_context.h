#pragma once
#include "targets/qwen3_8/impl/runtime/instance.h"
// Qwen3.8 family runtime implementation; instantiated only by exact variants.


#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/lora.h"
#include "runtime/decision/plan.h"
#include <ninfer/targets/qwen3_8/decoder_state.h>
#include <ninfer/targets/qwen3_8/prepared_prompt.h>
#include <ninfer/targets/qwen3_8/round_state.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime::lora {
struct PoolEntry;
}

namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS::schedule {

// Scores the token a prefill samples (ops::token_logprobs over the logits it was sampled from)
// into the device `record`, right after the sample and before anything reuses those logits. A
// request that does not score its tokens leaves `rows.enabled` zero, and nothing runs.
struct SampledTokenLogprobs {
    ops::TokenLogprobRows rows;
    ops::LogprobRecord* record = nullptr;

    [[nodiscard]] bool enabled() const noexcept { return rows.enabled != 0; }
};

// Target-private compatibility vocabulary for the mechanically preserved fixed schedule. It is
// data-only: TextContext is constructed on the stack for one schedule recording/execution and owns
// neither weights nor device state.
struct ModelConfig {
    static constexpr int hidden              = TextConfig::hidden;
    static constexpr int n_layers            = TextConfig::layers;
    static constexpr int intermediate        = TextConfig::intermediate;
    static constexpr int vocab               = TextConfig::output_rows;
    static constexpr int token_domain        = TextConfig::token_domain;
    static constexpr int gdn_k_heads         = TextConfig::gdn_key_heads;
    static constexpr int gdn_k_dim           = TextConfig::gdn_key_head_dim;
    static constexpr int gdn_v_heads         = TextConfig::gdn_value_heads;
    static constexpr int gdn_v_dim           = TextConfig::gdn_value_head_dim;
    static constexpr int n_q                 = TextConfig::query_heads;
    static constexpr int n_kv                = TextConfig::kv_heads;
    static constexpr int head_dim            = TextConfig::head_dim;
    static constexpr int rotary_dim          = TextConfig::rotary_dim;
    static constexpr int key_dim             = TextConfig::key_dim;
    static constexpr int value_dim           = TextConfig::value_dim;
    static constexpr int conv_dim            = TextConfig::convolution_dim;
    static constexpr int q_size              = TextConfig::query_size;
    static constexpr int kv_size             = TextConfig::kv_size;
    static constexpr int mtp_fc_in           = TextConfig::mtp_input_rows;
    static constexpr int mtp_attn_in         = TextConfig::mtp_attention_input_rows;
    static constexpr int mtp_mlp_gateup_rows = TextConfig::mtp_mlp_gate_up_rows;
    static constexpr float rms_eps           = TextConfig::rms_epsilon;
    static constexpr float rope_theta        = TextConfig::rope_theta;
    static constexpr int mtp_layers          = TextConfig::mtp_layers;

    [[nodiscard]] static constexpr bool is_full(int layer) {
        return TextConfig::is_full_attention(layer);
    }

    [[nodiscard]] static constexpr int n_full() { return TextConfig::full_attention_layers(); }

    [[nodiscard]] static constexpr int n_gdn() { return TextConfig::gdn_layers(); }

    [[nodiscard]] static constexpr int full_idx(int layer) {
        return TextConfig::full_attention_index(layer);
    }

    [[nodiscard]] static constexpr int gdn_idx(int layer) { return TextConfig::gdn_index(layer); }
};

inline constexpr ModelConfig kCfg{};
inline constexpr float kAttnScale                     = kAttentionScale;
inline constexpr std::uint32_t kPrefillChunkAlignment = 128;

// The question-image rows one decision unit scatters over its token embeddings: `store` (BF16
// [hidden, rows]) holds every distinct question image's Vision rows, item k from store column
// `item_rows[k]`, and `runs` address the unit's columns.
struct DecisionImages {
    const Tensor* store = nullptr;
    std::span<const std::uint32_t> item_rows;
    std::span<const runtime::decision::ImageRun> runs;
};

// The LoRA selection of a call that carries one sequence: the bank slot it reads (-1 for the base
// weights) and the pool entry resident there, which the Program resolves from its slot residency.
struct AdapterSelection {
    std::int32_t slot                        = -1;
    const runtime::lora::PoolEntry* occupant = nullptr;
};

struct MlpW {
    const MlpWeights* payload = nullptr;
    // Registered gate, up and down sites. Their deltas act inside the fused gate/up SwiGLU and on
    // its activation, both private to the package post-mixer leaf, so the leaf consumes them.
    const qwen3_8::LoraMlpWeights* lora = nullptr;
};

struct FullLayerW {
    const Tensor* input_norm                         = nullptr;
    const FullAttentionProjectionWeights* projection = nullptr;
    const Weight* o_proj                             = nullptr;
    const Tensor* q_norm                             = nullptr;
    const Tensor* k_norm                             = nullptr;
    const Tensor* post_attn_norm                     = nullptr;
    const qwen3_8::LoraFullLayerWeights* lora        = nullptr;
    MlpW mlp;
};

struct GdnLayerW {
    const Tensor* input_norm               = nullptr;
    const GdnProjectionWeights* projection = nullptr;
    const Tensor* conv1d                   = nullptr;
    const Tensor* gdn_norm                 = nullptr;
    const Weight* out_proj                 = nullptr;
    const Tensor* post_attn_norm           = nullptr;
    const qwen3_8::LoraGdnLayerWeights* lora = nullptr;
    MlpW mlp;
};

struct MtpW {
    const MtpWeights* payload           = nullptr;
    const Weight* fc                    = nullptr;
    const Tensor* pre_fc_norm_embedding = nullptr;
    const Tensor* pre_fc_norm_hidden    = nullptr;
    const Tensor* input_norm            = nullptr;
    const Tensor* q_norm                = nullptr;
    const Tensor* k_norm                = nullptr;
    const Weight* o_proj                = nullptr;
    const Tensor* post_attn_norm        = nullptr;
    const Tensor* norm                  = nullptr;
};

using Phase = qwen3_8::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

struct NullTap {
    static constexpr bool enabled = false;
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const int> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    void consume_prefill_chunk(std::int32_t tokens, bool turn_checkpoint);
};

class TextContext {
public:
    TextContext(DeviceContext& ctx, const LoadedModelData& weights, WorkspaceArena& work,
                LayeredPagedKVCacheView kv, LinearAttentionStatePool& state,
                qwen3_8::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                LayeredPagedKVCacheView mtp_kv           = LayeredPagedKVCacheView(),
                const LayeredPagedKVCache* batch_text_kv = nullptr,
                const LayeredPagedKVCache* batch_mtp_kv  = nullptr);
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const Weight* weight, const std::int32_t* ids, int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    void set_sampled_logprobs(const SampledTokenLogprobs& logprobs) noexcept {
        sampled_logprobs_ = logprobs;
    }

    // Routed-expert counters ([phase][row][expert] U32, prefill first), or null to count nothing.
    // Verify-phase layers and every MTP draft count as decode; all other phases as prefill.
    void set_route_counts(std::uint32_t* counts) noexcept { route_counts_ = counts; }

    void set_prefill_turn_checkpoint_frontier(std::int64_t position) noexcept {
        prefill_turn_checkpoint_frontier_ = position;
    }

    void set_turn_checkpoint_hidden_output(Tensor* output) noexcept {
        turn_checkpoint_hidden_output_ = output;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_rope_delta(std::int32_t delta) noexcept { rope_delta_ = delta; }

    // The phase prefill-shaped calls (prefill chunks and decision passes) run their leaves in:
    // Prefill, DecisionState for a decision's state chunks, Decision for its question passes and
    // long-branch chunks, or Embedding for every unit of an embedding.
    void set_prefill_phase(Phase phase) {
        if (phase == Phase::Verify) {
            throw std::invalid_argument("a prefill-shaped call cannot run in the Verify phase");
        }
        prefill_phase_ = phase;
    }

    // LoRA bank selection for the calls that follow. `set_adapter` records a uniform choice for
    // routes that carry one sequence (prefill and the single-sequence schedules); -1 keeps the
    // base weights and suppresses every LoRA launch. `set_active_adapters` binds a device-resident
    // per-sequence selector produced by a batched round's ingress.
    void set_adapter(AdapterSelection selection) noexcept { uniform_adapter_ = selection; }

    void set_active_adapters(const Tensor* adapters) noexcept {
        active_adapters_  = adapters;
        uniform_occupant_ = nullptr;
    }

    void set_linear_state_slots(std::int32_t current_slot, std::int32_t turn_checkpoint_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);

    [[nodiscard]] const Weight* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] const std::int32_t* proposal_head_ids() const noexcept {
        return proposal_head_ids_;
    }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_8::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession* vision, bool finalize_at_end);
    // One System One branch pass: `ids` holds `segments` back to back, and each segment continues
    // the resident prefix [0, prefix) on its own at RoPE positions prefix, prefix + 1, ... Its
    // attention sees the cached prefix and its own causal past, whose K/V it reads from the pass
    // at BF16; its GDN convolution and recurrence start from the current state slot, which the
    // segmented mixers only read. The pass writes no KV page. The final-norm hidden of every
    // column lands in prefill_hidden; no lm_head runs and nothing is sampled. A pass showing
    // question images supplies every column's axis-major [3, T] MRoPE positions in
    // `rope_positions` and the image rows that replace their placeholder embeddings.
    void decision_pass(std::span<const int> ids,
                       std::span<const runtime::branch_pack::Segment> segments,
                       std::uint32_t prefix, std::span<const std::int32_t> rope_positions = {},
                       const DecisionImages* images = nullptr);
    // One chunk [begin, begin + nominal_length) of a decision row whose question images are
    // already encoded: `positions` are the row's axis-major [3, row] MRoPE positions and the
    // runs of `images` address the chunk's columns. Nothing is sampled.
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(std::span<const int> row, std::span<const std::int32_t> positions,
                  std::uint32_t begin, std::uint32_t nominal_length, std::int32_t rope_delta,
                  const DecisionImages& images);
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_slots, ops::GqaExecutionEnvelope envelope,
                               Tensor& hidden, Tensor& logits);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                             ops::GqaExecutionEnvelope envelope, Tensor& hidden, Tensor& logits,
                             Tensor& target_tokens);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                             ops::GqaExecutionEnvelope envelope, Tensor& hidden, Tensor& logits,
                             Tensor& target_tokens, DFlashFeatureSink& sink);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::GqaExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::GqaExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::GqaExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
    // Materializes the uniform adapter choice into workspace-backed device storage and binds it
    // for the calls that follow, until the workspace is reset. A no-op when no bank is resident
    // or the base weights are selected. Prefill chunks and decision passes bind it themselves; a
    // schedule that drives single-sequence MTP or output calls directly binds it first.
    void bind_uniform_adapter(cudaStream_t stream);
    // The output head's logits of a final-norm `hidden`, with the bound adapter's output_head
    // correction.
    void project_output(const Tensor& hidden, Tensor& logits);
private:
    void bind();

    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    [[nodiscard]] const MtpW& mtp_weights() const;
    // Whether the call in flight corrects `site`, and the leading rank it evaluates. A call
    // routed to one resident slot evaluates only the sites its occupant trained, at the
    // occupant's own rank; any other call evaluates the bank profile at the bank rank.
    [[nodiscard]] bool lora_corrects(const runtime::lora::SiteWeights* site) const;
    [[nodiscard]] std::int32_t lora_rank() const;
    // The group of `sites` the call corrects, in order, with inactive entries for the others;
    // empty (site_count zero) when it corrects none of them.
    [[nodiscard]] ops::LoraGroup
    lora_group(std::initializer_list<const runtime::lora::SiteWeights*> sites,
               std::initializer_list<std::int32_t> rows, std::int32_t columns) const;
    // The two vocabulary endpoints, each with the token_embedding or output_head correction when
    // the call corrects that site. `head` is the output head or the draft head, whose output row n
    // is vocabulary row `vocabulary_rows[n]`; the output head passes no row map.
    void embed_tokens(const Tensor& ids, Tensor& out, cudaStream_t stream);
    void project_vocabulary(const Tensor& hidden, const Weight& head,
                            const std::int32_t* vocabulary_rows, Tensor& logits,
                            cudaStream_t stream);
    void attn_mix(const FullLayerW& weights, Tensor& x, int index, Phase phase);
    void gdn_mix(const GdnLayerW& weights, Tensor& x, int index, Phase phase);
    void mlp_tail(const Tensor* post_norm, const MlpW& weights, Tensor& x, Phase phase, int layer);
    [[nodiscard]] std::uint32_t* route_row(int row, bool decode) const noexcept;
    void run_layers(Tensor& x, Phase phase);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                                  ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                  Tensor& logits, Tensor& target_tokens, Tap& tap);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions, ops::GqaExecutionEnvelope envelope,
                          Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions, ops::GqaExecutionEnvelope envelope,
                          Tensor& mtp_hidden, const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::GqaExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
        // Encoded question images, which a decision row takes instead of a Vision session.
        const DecisionImages* images = nullptr;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const LoadedModelData& weights_;
    WorkspaceArena& work_;
    LayeredPagedKVCacheView kv_;
    LayeredPagedKVCacheView mtp_kv_;
    const LayeredPagedKVCache* batch_text_kv_ = nullptr;
    const LayeredPagedKVCache* batch_mtp_kv_  = nullptr;
    LinearAttentionStatePool& state_;
    qwen3_8::RoundState& io_;
    Tensor& prefill_hidden_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                 = nullptr;
    const Tensor* active_rope_positions_                  = nullptr;
    const Tensor* active_kv_table_rows_                   = nullptr;
    // Device-resident LoRA bank selector for the call in flight. One entry routes the whole
    // call; B entries route per sequence. Null whenever the bank is unused.
    const Tensor* active_adapters_                        = nullptr;
    Tensor uniform_adapter_storage_;
    AdapterSelection uniform_adapter_;
    // The uniform selection's occupant, bound with the selector; null for a batched or base call.
    const runtime::lora::PoolEntry* uniform_occupant_     = nullptr;
    const Tensor* active_linear_state_slots_              = nullptr;
    const Tensor* active_valid_columns_                   = nullptr;
    const Tensor* active_backend_kv_table_rows_           = nullptr;
    const ops::GqaExecutionEnvelope* active_gqa_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                   = 0;
    std::int32_t active_sequence_width_                   = 0;
    std::int32_t rope_delta_                              = 0;
    std::int32_t linear_state_current_slot_               = 0;
    std::int32_t linear_state_turn_checkpoint_slot_       = 0;
    GdnStateAction gdn_state_action_                      = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_               = nullptr;
    std::int64_t prefill_turn_checkpoint_frontier_        = -1;
    Tensor* turn_checkpoint_hidden_output_                = nullptr;
    std::uint32_t mtp_proposal_extent_                    = 0;
    Phase prefill_phase_                                  = Phase::Prefill;
    // The device segment table of the decision pass in flight and the prefix its segments
    // continue; null for every other call.
    const Tensor* active_segment_table_ = nullptr;
    std::uint32_t segment_prefix_       = 0;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const Weight* lm_head_                      = nullptr;
    const Weight* proposal_head_                = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    SampledTokenLogprobs sampled_logprobs_;
    std::uint32_t* route_counts_                = nullptr;
    MtpW mtp_;
    std::array<FullLayerW, TextConfig::full_attention_layers()> full_{};
    std::array<GdnLayerW, TextConfig::gdn_layers()> gdn_{};
    std::array<Weight, TextConfig::gdn_layers()> gdn_in_a_{};
    std::array<Weight, TextConfig::gdn_layers()> gdn_in_b_{};
    std::array<Tensor, TextConfig::gdn_layers()> gdn_conv1d_views_{};
};

} // namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS::schedule
