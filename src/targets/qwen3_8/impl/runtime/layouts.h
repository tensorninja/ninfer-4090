#pragma once
#include "targets/qwen3_8/impl/runtime/instance.h"
// Qwen3.8 family runtime implementation; instantiated only by exact variants.

#include "core/cyclic_kv_cache.h"
#include "core/dtype.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "runtime/contract/vision_lease.h"
#include <ninfer/targets/qwen3_8/decoder_state.h>
#include <ninfer/targets/qwen3_8/round_state.h>
#include <ninfer/targets/qwen3_8/startup_features.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS {

using TensorLayout = TensorRegion;

struct DFlashPersistentLayout {
    CyclicKVCacheLayout local;
    CyclicKVCacheLayout turn_checkpoint_local;
    std::optional<LayeredPagedKVCacheLayout> full;
    TensorLayout prefill_features;
    TensorLayout prefill_positions;
    TensorLayout pending_features;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept {
        return local.payload_bytes() + turn_checkpoint_local.payload_bytes() +
               (full ? full->payload_bytes() : 0);
    }
};

struct PersistentLayout {
    qwen3_8::DecoderStateLayout decoder;
    std::optional<GdnReplayRecordLayout> replay_records;
    std::optional<DFlashPersistentLayout> dflash;
    qwen3_8::RoundStateLayout round;
    TensorLayout prefill_hidden;
    TensorLayout token_counts;
    TensorLayout sampling_config;
    TensorLayout tail_hidden;
    TensorLayout turn_checkpoint_hidden;
    // FP32 [pointer_dim, kMaximumDecisionOptions, lanes]: the option keys of each lane's long
    // decision branch in flight. Present when the target serves decisions and LoRA is enabled.
    std::optional<TensorLayout> decision_keys;
    // U32 [experts, kRouteRows, 2]: tokens routed per expert, row and phase since startup. Present
    // only for a Variant with routed experts.
    std::optional<TensorLayout> route_counts;
    std::size_t bytes            = 0;
    std::size_t kv_payload_bytes = 0;
};

struct WorkspacePlan {
    std::size_t text_prefill   = 0;
    std::size_t ordinary_round = 0;
    std::size_t mtp_prefill    = 0;
    std::size_t mtp_round      = 0;
    std::size_t dflash_context = 0;
    std::size_t dflash_round   = 0;
    std::size_t vision_encode  = 0;
    // One decision or embedding unit's model body (state chunk, packed branch pass or long-branch
    // chunk) in the largest of its phases, and the decision pointer head: gathered readouts,
    // their projections, the question table and the probabilities. The pass is zero unless the
    // pool holds a decision or an embedding adapter, the head unless it holds a decision adapter.
    std::size_t decision_pass  = 0;
    std::size_t decision_head  = 0;
    // One embedding pass's head: gathered readout columns and their projections at the pool's
    // largest D. Zero unless the pool holds an embedding adapter.
    std::size_t embedding_head = 0;
    // token_logprobs over one decode round's persistent logits, from the start of the arena once
    // the round body has completed in stream order: at most kTokenLogprobsMaxColumns columns per
    // call. A prefill scores its sampled token inline, inside its own stage.
    std::size_t logprobs       = 0;
    std::size_t capacity       = 0;
};

struct SequencePlanningInputs {
    WeightsProfile weights_profile;
    std::uint32_t capacity                 = 0;
    std::uint32_t max_concurrency          = 1;
    std::uint32_t prefill_chunk            = 0;
    std::uint32_t draft_window             = 0;
    std::uint32_t turn_checkpoint_ring     = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    DType kv_dtype                         = DType::BF16;
    std::int32_t kv_quant_group            = 0;
    bool kv_packed_v                       = false;
    bool kv_rotate_k                       = false;
    bool kv_rotate_v                       = false;
    bool kv_packed_k                       = false;
    bool kv_e8_root                        = false;
    ProposalHead proposal_head             = ProposalHead::Full;
    StartupFeatures features;
    runtime::lora::StartupSlots lora;
    bool use_cuda_graph = true;
    int device          = 0;
};

} // namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS

namespace ninfer::targets::qwen3_8::detail {

template <>
struct SequencePlanImpl<NINFER_QWEN38_VARIANT> {
    typename NINFER_QWEN38_VARIANT::WeightsProfile weights_profile;
    std::uint32_t capacity                 = 0;
    std::uint32_t kv_capacity              = 0;
    std::uint32_t main_page_groups         = 0;
    std::uint32_t max_concurrency          = 1;
    std::uint32_t prefill_chunk            = 0;
    std::uint32_t draft_window             = 0;
    std::uint32_t turn_checkpoint_ring     = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    DType kv_dtype                         = DType::BF16;
    std::int32_t kv_quant_group            = 0;
    bool kv_packed_v                       = false;
    bool kv_rotate_k                       = false;
    bool kv_rotate_v                       = false;
    bool kv_packed_k                       = false;
    bool kv_e8_root                        = false;
    ProposalHead proposal_head             = ProposalHead::Full;
    StartupFeatures features;
    runtime::lora::StartupSlots lora;
    bool use_cuda_graph = true;
    int device          = 0;
    NINFER_QWEN38_RUNTIME_NS::PersistentLayout persistent;
    NINFER_QWEN38_RUNTIME_NS::WorkspacePlan workspace;
    std::size_t request_transient_capacity_bytes = 0;
    std::size_t graph_allowance_bytes            = 0;
    std::size_t device_reservation_bytes         = 0;
};

template <>
struct SequencePlannerImpl<NINFER_QWEN38_VARIANT> {
    NINFER_QWEN38_RUNTIME_NS::SequencePlanningInputs inputs;
    runtime::SequenceCapacityCurve curve;
    std::unique_ptr<SequencePlanImpl<NINFER_QWEN38_VARIANT>> minimum;
};

} // namespace ninfer::targets::qwen3_8::detail

namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS {

using SequencePlanImpl = qwen3_8::detail::SequencePlanImpl<Variant>;

[[nodiscard]] std::unique_ptr<qwen3_8::detail::SequencePlannerImpl<Variant>>
make_sequence_planner_impl(DeviceContext& device, const EngineOptions& options,
                           WeightsProfile weights_profile, runtime::lora::StartupSlots lora);
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_8::detail::SequencePlannerImpl<Variant>> planner,
                            std::uint32_t main_page_groups);

// A small native-profile image and its chat framing can span two 64-token pages below the lease.
inline constexpr std::uint32_t kVisionLeasePromptPages = 2;

// The device bytes a dynamic Vision lease of `pinned_vision_bytes` encoder weights takes.
[[nodiscard]] runtime::VisionLeaseLayout vision_lease_layout(const SequencePlanImpl& plan,
                                                             std::size_t pinned_vision_bytes);

// Whether the plan at `main_page_groups` can host the dynamic Vision lease and an image prompt.
[[nodiscard]] bool
dynamic_vision_fits_impl(const qwen3_8::detail::SequencePlannerImpl<Variant>& planner,
                         std::uint32_t main_page_groups, std::size_t pinned_vision_bytes);

} // namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS
