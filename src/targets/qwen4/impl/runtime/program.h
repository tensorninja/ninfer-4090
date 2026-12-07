#pragma once

// The Qwen4 family Program: eager Text execution over a package Variant. Each span is one lane's
// W consecutive columns; decode rounds run their rows one lane at a time. Every Op below is the
// mathematical contract of docs/maintainer/qwen4-35b-a3b-model.md:
//
//   e = embed(ids); r = [e,e,e,e]; for each layer: (r += PLE at layer 1)
//   x,a = HC read(r); y = GDN|QSA(x); r += a (x) y; x,a = HC read(r); y = MoE(x); r += a (x) y
//   x = final mixer read(r); logits = head(x)
//
// No state is retained across requests (prefix reuse and the continuation tiers arrive later).

#include <ninfer/targets/qwen4/model_view.h>
#include <ninfer/targets/qwen4/runtime.h>

#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_layers.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sparse_gqa_attention.h"
#include "ninfer/types.h"
#include "runtime/contract/kv_codec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen4 {

// No continuation image is decoded for this family yet.
struct DecodedContinuation {};

namespace detail {

inline constexpr std::uint32_t kMaximumConcurrency = 8;
// Output tokens reserved at admission; the rest of max_tokens is acquired per round.
inline constexpr std::uint32_t kDecodeReservationWindow = 4096;
inline constexpr std::uint32_t kDecodeGrowthChunkTokens = 512;
// Columns of one readout block of the qualification hook (every-position logits).
inline constexpr std::int32_t kReadoutBlock = 32;

using runtime::KvCodec;
using runtime::kv_codec;

[[nodiscard]] inline std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    const auto page = static_cast<std::uint32_t>(kPagedKVPageSize);
    return tokens == 0 ? 0U : 1U + (tokens - 1U) / page;
}

// Everything a sequence layout depends on, fixed at startup.
struct PlanInputs {
    std::uint32_t capacity        = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t prefill_chunk   = 0;
    KvCodec codec;
    StartupFeatures features;
};

// The startup-fixed device I/O of a span: I32 tokens [C], positions [C], rotary positions
// [3,C] (plane-major at the span width), then the lane controls.
struct IoLayout {
    std::int32_t chunk = 0;

    [[nodiscard]] std::int32_t tokens() const noexcept { return 0; }
    [[nodiscard]] std::int32_t positions() const noexcept { return chunk; }
    [[nodiscard]] std::int32_t rope() const noexcept { return 2 * chunk; }
    // start, table row, tail slots (in, out), segment (first, length), logical position
    [[nodiscard]] std::int32_t controls() const noexcept { return 5 * chunk; }
    [[nodiscard]] std::int32_t ints() const noexcept { return 5 * chunk + 8; }
};

template <class Variant>
struct PersistentLayout {
    using Text = typename Variant::TextConfig;

    LayeredPagedKVCacheLayout kv;
    TensorRegion conv;         // BF16 [conv_dim * 3, gdn_layers, lanes]
    TensorRegion recurrent;    // FP32 [128 * 128, v_heads, gdn_layers, lanes]
    TensorRegion tails;        // BF16 [kQsaTailWords, lanes, qsa_layers]
    TensorRegion ngram;        // I32 [2, lanes]
    TensorRegion ple_history;  // BF16 [residual, 9, lanes]
    TensorRegion token_counts; // I32 [token_domain, lanes]
    TensorRegion route_counts; // I32 (U32) [experts, layers, 2]: prefill, then decode
    TensorRegion hc_sync;      // I32 [kGatedResidualSyncInts]
    TensorRegion io;           // I32 [IoLayout::ints]
    TensorRegion egress;       // I32 [lanes]
    LayoutRegion sampling;     // ops::SamplingConfig [lanes]
    std::size_t bytes = 0;
};

template <class Variant>
[[nodiscard]] PersistentLayout<Variant> plan_persistent(const PlanInputs& inputs,
                                                        std::uint32_t page_groups) {
    using Text = typename Variant::TextConfig;
    const auto lanes = static_cast<std::int32_t>(inputs.max_concurrency);
    LayoutBuilder builder;
    PersistentLayout<Variant> out;
    out.kv = plan_layered_paged_kv_cache(
        builder, LayeredPagedKVCacheSpec{
                     .layers               = static_cast<std::uint32_t>(Text::qsa_layers),
                     .capacity             = inputs.capacity,
                     .kv_heads             = Text::kv_heads,
                     .head_dim             = Text::head_dim,
                     .dtype                = inputs.codec.dtype,
                     .quant_group          = inputs.codec.quant_group,
                     .table_rows           = lanes,
                     .physical_page_groups = page_groups,
                     .packed_v             = inputs.codec.packed_v,
                     .rotate_k             = inputs.codec.rotate_k,
                     .rotate_v             = inputs.codec.rotate_v,
                     .packed_k             = inputs.codec.packed_k,
                     .e8_root              = inputs.codec.e8_root,
                     .aux_planes           = {ops::kQsaIndexPlane},
                 });
    out.conv      = builder.add_tensor(DType::BF16,
                                       {Text::conv_dim * Text::conv_state, Text::gdn_layers, lanes},
                                       256, "qwen4.gdn_conv");
    out.recurrent = builder.add_tensor(
        DType::FP32,
        {Text::gdn_head_dim * Text::gdn_head_dim, Text::gdn_v_heads, Text::gdn_layers, lanes}, 256,
        "qwen4.gdn_recurrent");
    out.tails = builder.add_tensor(DType::BF16, {ops::kQsaTailWords, lanes, Text::qsa_layers}, 256,
                                   "qwen4.qsa_tails");
    out.ngram = builder.add_tensor(DType::I32, {2, lanes}, 256, "qwen4.ngram_history");
    out.ple_history = builder.add_tensor(DType::BF16, {Text::residual, Text::ple_history, lanes},
                                         256, "qwen4.ple_history");
    out.token_counts =
        builder.add_tensor(DType::I32, {Text::token_domain, lanes}, 256, "qwen4.token_counts");
    out.route_counts = builder.add_tensor(DType::I32, {Text::experts, Text::layers, 2}, 256,
                                          "qwen4.route_counts");
    out.hc_sync =
        builder.add_tensor(DType::I32, {ops::kGatedResidualSyncInts}, 256, "qwen4.hc_sync");
    const IoLayout io{.chunk = static_cast<std::int32_t>(inputs.prefill_chunk)};
    out.io       = builder.add_tensor(DType::I32, {io.ints()}, 256, "qwen4.io");
    out.egress   = builder.add_tensor(DType::I32, {lanes}, 256, "qwen4.egress");
    out.sampling = builder.add(sizeof(ops::SamplingConfig) * inputs.max_concurrency, 256,
                               "qwen4.sampling");
    out.bytes    = builder.finish(256, "qwen4.persistent");
    return out;
}

// The span-lifetime buffers, then one scoped region per stage. One function per region serves the
// workspace plan (WorkspaceLayoutBuilder) and the Program (WorkspaceArena).
template <class Text>
struct SpanBuffers {
    Tensor residual; // BF16 [residual, W]
    Tensor x;        // BF16 [hidden, W]
    Tensor y;        // BF16 [hidden, W] (also the embedding)
    Tensor w0, w1;   // FP32 [streams, W]

    template <class Arena>
    static SpanBuffers alloc(Arena& arena, std::int32_t width) {
        SpanBuffers out;
        out.residual = arena.alloc(DType::BF16, {Text::residual, width});
        out.x        = arena.alloc(DType::BF16, {Text::hidden, width});
        out.y        = arena.alloc(DType::BF16, {Text::hidden, width});
        out.w0       = arena.alloc(DType::FP32, {Text::hc_streams, width});
        out.w1       = arena.alloc(DType::FP32, {Text::hc_streams, width});
        return out;
    }
};

template <class Text>
struct QsaBuffers {
    Tensor query, gate, key, value, index, query_normed, key_normed, index_query, ids, counts,
        attention;

    template <class Arena>
    static QsaBuffers alloc(Arena& arena, std::int32_t width) {
        QsaBuffers out;
        out.query        = arena.alloc(DType::BF16, {Text::query_size, width});
        out.gate         = arena.alloc(DType::BF16, {Text::query_size, width});
        out.key          = arena.alloc(DType::BF16, {Text::kv_size, width});
        out.value        = arena.alloc(DType::BF16, {Text::kv_size, width});
        out.index        = arena.alloc(DType::BF16, {Text::index_rows, width});
        out.query_normed = arena.alloc(DType::BF16, {Text::query_size, width});
        out.key_normed   = arena.alloc(DType::BF16, {Text::kv_size, width});
        out.index_query =
            arena.alloc(DType::BF16, {Text::index_q_heads * Text::index_dim, width}, 256);
        out.ids       = arena.alloc(DType::I32, {ops::kSparseGqaMaximumGroups, width});
        out.counts    = arena.alloc(DType::I32, {width});
        out.attention = arena.alloc(DType::BF16, {Text::query_size, width});
        return out;
    }
};

template <class Text>
struct GdnBuffers {
    Tensor qkv, z, g, beta, convolved, query, key, value, core, normed;

    template <class Arena>
    static GdnBuffers alloc(Arena& arena, std::int32_t width) {
        GdnBuffers out;
        out.qkv       = arena.alloc(DType::BF16, {Text::conv_dim, width});
        out.z         = arena.alloc(DType::BF16, {Text::value_dim, width});
        out.g         = arena.alloc(DType::FP32, {Text::gdn_v_heads, width});
        out.beta      = arena.alloc(DType::FP32, {Text::gdn_v_heads, width});
        out.convolved = arena.alloc(DType::BF16, {Text::conv_dim, width});
        out.query     = arena.alloc(DType::BF16, {Text::key_dim, width});
        out.key       = arena.alloc(DType::BF16, {Text::key_dim, width});
        out.value     = arena.alloc(DType::BF16, {Text::value_dim, width});
        out.core      = arena.alloc(DType::BF16, {Text::value_dim, width});
        out.normed    = arena.alloc(DType::BF16, {Text::value_dim, width});
        return out;
    }
};

template <class Text>
struct PleBuffers {
    Tensor rows, embedding, key, value;

    template <class Arena>
    static PleBuffers alloc(Arena& arena, std::int32_t width) {
        PleBuffers out;
        out.rows      = arena.alloc(DType::I32, {Text::ple_heads, width});
        out.embedding = arena.alloc(DType::BF16, {Text::ple_heads * Text::ple_dim, width});
        out.key       = arena.alloc(DType::BF16, {Text::residual, width});
        out.value     = arena.alloc(DType::BF16, {Text::hidden, width});
        return out;
    }
};

template <class Text>
struct HeadBuffers {
    Tensor hidden, logits;

    template <class Arena>
    static HeadBuffers alloc(Arena& arena, std::int32_t rows) {
        HeadBuffers out;
        out.hidden = arena.alloc(DType::BF16, {Text::hidden, rows});
        out.logits = arena.alloc(DType::BF16, {Text::vocab_rows, rows});
        return out;
    }
};

// Op transient capacities over every width in [1, chunk], fixed at startup.
struct StageWorkspace {
    std::size_t hc   = 0;
    std::size_t qsa  = 0;
    std::size_t gdn  = 0;
    std::size_t ple  = 0;
    std::size_t moe  = 0;
    std::size_t head = 0;
};

template <class Variant>
[[nodiscard]] StageWorkspace stage_workspace(const PlanInputs& inputs) {
    using Text            = typename Variant::TextConfig;
    const auto chunk      = static_cast<std::int32_t>(inputs.prefill_chunk);
    const auto widest     = std::max(chunk, kReadoutBlock);
    const auto prefill    = TextPhase::Prefill;
    const auto policy     = ops::LinearPolicy::A16Only;
    StageWorkspace out;
    out.hc  = ops::gated_residual_workspace_capacity_bytes(1, widest);
    out.qsa = std::max({Variant::qsa_projection_workspace_capacity_bytes(prefill, 1, chunk),
                        ops::qsa_index_select_workspace_capacity_bytes(
                            1, static_cast<int>(inputs.capacity), 1, chunk),
                        ops::sparse_gqa_attention_workspace_capacity_bytes(1, 1, chunk),
                        Variant::attention_output_projection_workspace_capacity_bytes(prefill, 1,
                                                                                      chunk)});
    out.gdn = std::max({Variant::gdn_input_projection_workspace_capacity_bytes(prefill, 1, chunk),
                        ops::gated_delta_net_workspace_capacity_bytes(
                            Text::gdn_qk_heads, Text::gdn_v_heads, true, 1, chunk),
                        Variant::gdn_output_projection_workspace_capacity_bytes(prefill, 1, chunk)});
    out.ple = std::max({ops::ple_mix_workspace_bytes(ops::PleMixForm::UpdateHistory, 1, chunk),
                        ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::residual,
                                                             Text::hidden, policy, 1, chunk),
                        ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, Text::hidden,
                                                             Text::hidden, policy, 1, chunk)});
    out.moe  = Variant::post_mixer_workspace_capacity_bytes(prefill, 1, chunk);
    out.head = std::max(ops::linear_workspace_capacity_bytes(QType::Q6G64_F16S, Text::vocab_rows,
                                                             Text::hidden, policy, 1,
                                                             kReadoutBlock),
                        ops::sampling_workspace_capacity_bytes(Text::token_domain, 1, 1));
    return out;
}

template <class Variant>
[[nodiscard]] std::size_t workspace_bytes(const PlanInputs& inputs) {
    using Text            = typename Variant::TextConfig;
    const auto chunk      = static_cast<std::int32_t>(inputs.prefill_chunk);
    const StageWorkspace stages = stage_workspace<Variant>(inputs);
    WorkspaceLayoutBuilder builder;
    (void)SpanBuffers<Text>::alloc(builder, chunk);
    (void)builder.alloc_bytes(std::max<std::size_t>(stages.hc, 1));
    {
        auto scope = builder.scope();
        (void)QsaBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.qsa, 1));
    }
    {
        auto scope = builder.scope();
        (void)GdnBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.gdn, 1));
    }
    {
        auto scope = builder.scope();
        (void)PleBuffers<Text>::alloc(builder, chunk);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.ple, 1));
    }
    {
        auto scope = builder.scope();
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.moe, 1));
    }
    {
        auto scope = builder.scope();
        (void)HeadBuffers<Text>::alloc(builder, kReadoutBlock);
        (void)builder.alloc_bytes(std::max<std::size_t>(stages.head, 1));
    }
    return builder.peak_bytes(256);
}

template <class Variant>
struct SequencePlanImpl {
    PlanInputs inputs;
    std::uint32_t page_groups            = 0;
    std::uint32_t kv_capacity            = 0;
    std::size_t persistent_bytes         = 0;
    std::size_t workspace_bytes          = 0;
    std::size_t device_reservation_bytes = 0;
};

template <class Variant>
struct SequencePlannerImpl {
    PlanInputs inputs;
    runtime::SequenceCapacityCurve curve;
};

template <class Variant>
struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
};

template <class Variant>
struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::uint32_t kv_page_entitlement = 0;
    std::uint32_t kv_page_ceiling     = 0;
};

template <class Variant>
[[nodiscard]] std::unique_ptr<SequencePlanImpl<Variant>>
build_sequence_plan(const PlanInputs& inputs, std::uint32_t page_groups) {
    auto plan                      = std::make_unique<SequencePlanImpl<Variant>>();
    plan->inputs                   = inputs;
    plan->page_groups              = page_groups;
    plan->kv_capacity              = page_groups * static_cast<std::uint32_t>(kPagedKVPageSize);
    plan->persistent_bytes         = plan_persistent<Variant>(inputs, page_groups).bytes;
    plan->workspace_bytes          = workspace_bytes<Variant>(inputs);
    plan->device_reservation_bytes = plan->persistent_bytes + plan->workspace_bytes;
    return plan;
}

enum class Lifecycle : std::uint8_t {
    Empty,
    Prefilling,
    Active,
    Pending,
    Complete,
};

enum class PendingKind : std::uint8_t {
    None,
    Begin,
    Ordinary,
};

struct LaneState {
    Lifecycle lifecycle = Lifecycle::Empty;
    std::optional<PagedKVAllocation> kv;
    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    PendingKind pending        = PendingKind::None;
    std::uint32_t pending_base = 0;
    ops::SamplingConfig sampling;
    GenerationTimings timings;
    std::uint32_t kv_page_ceiling = 0;
    std::optional<PreparedPrompt> prompt;
    std::uint32_t cursor        = 0;
    std::uint32_t prompt_tokens = 0;
};

// Which half of the expert route counters a span adds to.
enum class RoutePhase : std::uint8_t { Prefill = 0, Decode = 1 };

// Qualification hook (tests and parity tools): every layer's post-block residual (BF16
// [residual, W], the oracle's pre-mixer tap) and readout hidden/logits (BF16 [hidden, R] and
// [vocab_rows, R]) as stream-ordered device views, during spans only. With `every_position`,
// a prefill span reads out every column in blocks of kReadoutBlock. Serving leaves it unset.
class SpanObserver {
public:
    virtual ~SpanObserver() = default;
    virtual void layer_output(int /*layer*/, const Tensor& /*residual*/) {}
    virtual void readout(std::uint32_t /*first_position*/, const Tensor& /*hidden*/,
                         const Tensor& /*logits*/) {}
    [[nodiscard]] virtual bool every_position() const { return false; }
};

class RoundFault final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

template <class Variant>
class ProgramImpl {
public:
    using Text     = typename Variant::TextConfig;
    using Model    = typename Variant::ModelView;
    using Clock    = std::chrono::steady_clock;
    using BasePlan = RequestBasePlan<Variant>;
    using Plan     = RequestPlan<Variant>;

    static constexpr float kEps = Text::rms_epsilon;

    ProgramImpl(const Model& model_in, const SequencePlanImpl<Variant>& plan,
                DeviceContext& device_in, std::string_view model_id_in,
                std::string_view weights_id_in, std::span<const std::uint8_t> fingerprint_in)
        : model(model_in), device(device_in), model_id(model_id_in), weights_id(weights_id_in),
          artifact_fingerprint(fingerprint_in.begin(), fingerprint_in.end()), inputs(plan.inputs),
          capacity(plan.inputs.capacity), kv_capacity(plan.kv_capacity),
          max_concurrency(plan.inputs.max_concurrency), prefill_chunk(plan.inputs.prefill_chunk),
          io_layout{.chunk = static_cast<std::int32_t>(plan.inputs.prefill_chunk)},
          layout(plan_persistent<Variant>(plan.inputs, plan.page_groups)),
          stages(stage_workspace<Variant>(plan.inputs)), persistent(layout.bytes),
          workspace(plan.workspace_bytes),
          io_host(sizeof(std::int32_t) * static_cast<std::size_t>(io_layout.ints())),
          egress_host(sizeof(std::int32_t) * kMaximumConcurrency),
          ngram_params(ops::make_ngram_parameters(Text::vocab_rows, Text::eos_token,
                                                  Text::ple_base, 0, Text::ple_seed)) {
        const DeviceSpan backing = persistent.alloc_bytes(layout.bytes, 256);
        kv.emplace(backing, layout.kv);
        conv         = layout.conv.bind(backing);
        recurrent    = layout.recurrent.bind(backing);
        tails        = layout.tails.bind(backing);
        ngram        = layout.ngram.bind(backing);
        ple_history  = layout.ple_history.bind(backing);
        token_counts = layout.token_counts.bind(backing);
        route_counts = layout.route_counts.bind(backing);
        hc_sync      = layout.hc_sync.bind(backing);
        io           = layout.io.bind(backing);
        egress       = layout.egress.bind(backing);
        sampling_device =
            static_cast<ops::SamplingConfig*>(layout.sampling.bind(backing).data);
        CUDA_CHECK(cudaMemsetAsync(backing.data, 0, backing.bytes, device.stream));
        index_keys.reserve(Text::qsa_layers);
        const auto pages = static_cast<std::int32_t>(kv->pool().page_group_count());
        for (std::uint32_t layer = 0; layer < static_cast<std::uint32_t>(Text::qsa_layers);
             ++layer) {
            index_keys.emplace_back(kv->aux_plane(layer, 0).data, DType::BF16,
                                    std::initializer_list<std::int32_t>{
                                        Text::index_dim, kPagedKVPageSize / Text::index_ratio,
                                        pages});
        }
        device.synchronize();
    }

    ProgramImpl(const ProgramImpl&)            = delete;
    ProgramImpl& operator=(const ProgramImpl&) = delete;

    ~ProgramImpl() noexcept {
        try {
            device.synchronize();
        } catch (...) {}
    }

    // ----------------------------------------------------------------------------- planning

    [[nodiscard]] BasePlan plan_request_base(const PreparedPrompt& prompt,
                                             const runtime::ResolvedExecutionOptions& options) {
        const std::size_t size = prompt.token_ids.size();
        if (size == 0) { throw std::invalid_argument("prompt must contain tokens"); }
        if (size > capacity) {
            throw std::invalid_argument("prompt exceeds configured context capacity");
        }
        for (const TokenId id : prompt.token_ids) {
            if (id < 0 || id >= Text::token_domain) {
                throw std::invalid_argument("prompt contains a token outside the model vocabulary");
            }
        }
        if (options.adapter != -1) {
            throw std::invalid_argument("Qwen4 has no LoRA adapter pool");
        }
        auto base                             = std::make_unique<RequestBasePlanImpl<Variant>>();
        base->summary.prompt_tokens           = static_cast<std::uint32_t>(size);
        base->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t capacity_output   = capacity - base->summary.prompt_tokens + 1U;
        base->summary.effective_output_tokens =
            std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                                   ? FinishReason::OutputLimit
                                                   : FinishReason::ContextCapacity;
        base->summary.transient_alignment    = 1;
        base->summary.transient_bytes        = 0;
        base->sampling                       = translate_sampling(options.sampling);
        const std::uint32_t full_output      = base->summary.effective_output_tokens == 0
                                                   ? 0U
                                                   : base->summary.effective_output_tokens - 1U;
        const auto reach                     = [&](std::uint32_t output) {
            return pages_for_tokens(std::min(capacity, base->summary.prompt_tokens + output));
        };
        base->kv_page_entitlement = reach(std::min(full_output, kDecodeReservationWindow));
        base->kv_page_ceiling     = reach(full_output);
        base->summary.admission   = runtime::AdmissionResources{
              .active_lanes = 1, .main_kv_pages = base->kv_page_entitlement, .backend_kv_pages = 0};
        base->summary.service_work_quanta = service_work(base->summary);
        return BasePlan(std::move(base));
    }

    [[nodiscard]] Plan plan_request_for_lane(std::uint32_t lane, const PreparedPrompt&,
                                             const BasePlan& base_plan,
                                             std::span<const std::uint32_t>) {
        require_lane(lane);
        if (running(lanes[lane])) {
            throw std::logic_error("cannot plan a request while the lane is active");
        }
        if (base_plan.impl_ == nullptr) { throw std::logic_error("request base plan is empty"); }
        const RequestBasePlanImpl<Variant>& base = *base_plan.impl_;
        auto plan                                = std::make_unique<RequestPlanImpl<Variant>>();
        plan->summary                            = base.summary;
        plan->sampling                           = base.sampling;
        plan->kv_page_entitlement                = base.kv_page_entitlement;
        plan->kv_page_ceiling                    = base.kv_page_ceiling;
        return Plan(std::move(plan));
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const Plan& plan) const noexcept {
        if (lane >= max_concurrency || plan.impl_ == nullptr || running(lanes[lane])) {
            return false;
        }
        const std::uint32_t old = lanes[lane].kv ? lanes[lane].kv->page_entitlement() : 0U;
        return kv->pool().can_replace_entitlement(old, plan.impl_->kv_page_entitlement);
    }

    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept {
        return runtime::AdmissionResources{.active_lanes     = max_concurrency,
                                           .main_kv_pages    = kv->pool().page_group_count(),
                                           .backend_kv_pages = 0};
    }

    [[nodiscard]] bool kv_reservation_fits(std::uint32_t pages,
                                           std::uint32_t backend) const noexcept {
        return pages != 0 && backend == 0 && kv->pool().can_reserve(pages);
    }

    [[nodiscard]] runtime::KvPageFootprint lane_kv_footprint(std::uint32_t lane) const noexcept {
        if (lane >= max_concurrency || !lanes[lane].kv) { return {}; }
        return runtime::KvPageFootprint{.text_pages    = lanes[lane].kv->page_entitlement(),
                                        .backend_pages = 0};
    }

    // ------------------------------------------------------------------------------ prefill

    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                PreparedPrompt&& prompt,
                                                                Plan&& plan_in) {
        require_lane(lane);
        if (plan_in.impl_ == nullptr) { throw std::invalid_argument("request plan is empty"); }
        const RequestPlanImpl<Variant>& plan = *plan_in.impl_;
        LaneState& state                     = lanes[lane];
        if (running(state)) { throw std::logic_error("staged prefill requires a free lane"); }
        const auto prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
        if (prompt_tokens != plan.summary.prompt_tokens) {
            throw std::invalid_argument("request plan does not describe the prepared prompt");
        }
        const auto started = Clock::now();
        try {
            state.kv.reset();
            state.kv.emplace(kv->pool().reserve(plan.kv_page_entitlement));
            state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
            reset_lane_state(lane);
            state.kv->materialize_tokens(prompt_tokens, device.stream);
            install_sampling(lane, plan.sampling);
            state.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
            state.execution_frontier = 0;
            state.ledger_frontier    = 0;
            state.timings            = {};
            state.kv_page_ceiling    = plan.kv_page_ceiling;
            state.pending            = PendingKind::None;
            state.prompt_tokens      = prompt_tokens;
            state.cursor             = 0;
            state.prompt.emplace(std::move(prompt));
            state.lifecycle = Lifecycle::Prefilling;
            state.timings.prefill_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
            return advance_prefill(lane);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
    }

    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane) {
        require_lane(lane);
        if (lanes[lane].lifecycle != Lifecycle::Prefilling) {
            throw std::logic_error("advance_prefill_lane requires a prefilling lane");
        }
        try {
            return advance_prefill(lane);
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            clear_lane(lane);
            throw;
        }
    }

    void resolve_prefill_lane(std::uint32_t lane, bool terminal) {
        require_lane(lane);
        if (lanes[lane].pending != PendingKind::Begin) {
            throw std::logic_error("resolve_prefill_lane requires a pending prefill token");
        }
        resolve_pending(lane, terminal);
    }

    // ------------------------------------------------------------------------------- decode

    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> batch_lanes,
                 std::span<const runtime::RoundBudget> budgets) {
        if (batch_lanes.empty() || batch_lanes.size() > max_concurrency ||
            budgets.size() != batch_lanes.size()) {
            throw std::invalid_argument("decode batch membership is invalid");
        }
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::uint32_t lane = batch_lanes[row];
            require_lane(lane);
            if (std::find(batch_lanes.begin(),
                          batch_lanes.begin() + static_cast<std::ptrdiff_t>(row),
                          lane) != batch_lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
                throw std::invalid_argument("decode batch contains a duplicate lane");
            }
            const LaneState& state = lanes[lane];
            if (state.lifecycle != Lifecycle::Active ||
                budgets[row].generated_tokens_remaining == 0 || !state.kv ||
                state.execution_frontier >= capacity ||
                state.ledger_frontier != state.execution_frontier + 1 ||
                state.ledger.size() != state.ledger_frontier) {
                throw std::logic_error("decode batch row is not decode-ready");
            }
        }
        const auto start = Clock::now();
        try {
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                const std::uint32_t lane = batch_lanes[row];
                LaneState& state         = lanes[lane];
                const TokenId token      = state.ledger.back();
                state.kv->materialize_tokens(state.execution_frontier + 1U, device.stream);
                run_span(lane, std::span<const TokenId>(&token, 1), state.execution_frontier,
                         RoutePhase::Decode, true, ops::kSamplePurposeDecode);
                egress_rows[row] = read_sampled();
            }
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
                LaneState& state   = lanes[batch_lanes[row]];
                const TokenId token = egress_rows[row];
                validate_token(token);
                state.pending_base = state.execution_frontier;
                state.lifecycle    = Lifecycle::Pending;
                state.pending      = PendingKind::Ordinary;
                state.timings.decode_seconds += seconds;
                state.ledger.push_back(token);
            }
            return runtime::BatchedGeneratedRound{
                .tokens = std::span<const TokenId>(egress_rows.data(), batch_lanes.size())};
        } catch (...) {
            try {
                device.synchronize();
            } catch (...) {}
            for (const std::uint32_t lane : batch_lanes) {
                if (lane < max_concurrency) { clear_lane(lane); }
            }
            throw;
        }
    }

    void resolve_pending_batch(std::span<const std::uint32_t> batch_lanes,
                               std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled) {
        if (batch_lanes.empty() || batch_lanes.size() > max_concurrency ||
            accepted.size() != batch_lanes.size() || terminal.size() != batch_lanes.size() ||
            cancelled.size() != batch_lanes.size()) {
            throw std::invalid_argument("pending batch resolution has inconsistent membership");
        }
        for (std::size_t row = 0; row < batch_lanes.size(); ++row) {
            const std::uint32_t lane = batch_lanes[row];
            require_lane(lane);
            LaneState& state = lanes[lane];
            if (state.lifecycle != Lifecycle::Pending || state.pending != PendingKind::Ordinary) {
                throw std::logic_error("pending batch no longer matches Program state");
            }
            if (cancelled[row] != 0) {
                clear_lane(lane);
                continue;
            }
            if (accepted[row] != 1) {
                throw std::logic_error("a non-speculative round commits its single token");
            }
            resolve_pending(lane, terminal[row] != 0);
        }
    }

    void retire_lane(std::uint32_t lane) {
        require_lane(lane);
        LaneState& state = lanes[lane];
        if (state.lifecycle != Lifecycle::Active || state.pending != PendingKind::None) {
            throw std::logic_error("retire_lane requires an active lane at a round boundary");
        }
        complete_lane(lane);
    }

    void abort_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency) { clear_lane(lane); }
    }

    [[nodiscard]] bool try_grow_decode_headroom(std::uint32_t lane) {
        if (lane >= max_concurrency) { return false; }
        LaneState& state = lanes[lane];
        if (!state.kv || !state.kv->valid()) { return false; }
        const auto required_tokens   = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(state.execution_frontier) + 1ULL));
        const std::uint32_t required = pages_for_tokens(required_tokens);
        const std::uint32_t current  = state.kv->page_entitlement();
        if (required <= current) { return true; }
        if (required > state.kv_page_ceiling) { return false; }
        const std::uint32_t chunked = std::min(capacity, required_tokens + kDecodeGrowthChunkTokens);
        for (const std::uint32_t tokens : {chunked, required_tokens}) {
            const std::uint32_t pages = std::max(
                current, std::clamp(pages_for_tokens(tokens), required, state.kv_page_ceiling));
            if (!kv->pool().can_replace_entitlement(current, pages)) { continue; }
            std::array<PagedKVResize, 1> change{
                PagedKVResize{.allocation       = &*state.kv,
                              .mapped_pages     = state.kv->mapped_page_count(),
                              .page_entitlement = pages}};
            resize_paged_kv_bundle(change);
            return true;
        }
        return false;
    }

    // -------------------------------------------------------------------------- telemetry

    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept {
        return lane < max_concurrency ? lanes[lane].timings : GenerationTimings{};
    }

    [[nodiscard]] MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.device      = device.device;
        out.max_context = capacity;
        out.kv_capacity = kv_capacity;
        out.kv_cache    = inputs.codec.storage;
        if (model.weights_arena != nullptr) {
            const DeviceArena& weights = *model.weights_arena;
            out.weights =
                ArenaMemorySummary{weights.capacity(), weights.used(), weights.peak_used()};
        }
        out.sequence =
            ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
        out.workspace =
            ArenaMemorySummary{workspace.capacity(), workspace.used(), workspace.peak_used()};
        out.kv_payload_bytes = layout.kv.payload_bytes();
        out.text_kv_bytes    = layout.kv.payload_bytes();
        return out;
    }

    void reset_memory_peaks() noexcept {
        if (model.weights_arena != nullptr) { model.weights_arena->reset_peak(); }
        persistent.reset_peak();
        workspace.reset_peak();
    }

    // ------------------------------------------------------------------ expert routing

    [[nodiscard]] static ExpertRouting expert_routing_layout() {
        ExpertRouting out;
        out.available = true;
        out.experts   = static_cast<std::uint32_t>(Text::experts);
        out.top_k     = static_cast<std::uint32_t>(Text::experts_per_token);
        for (int layer = 0; layer < Text::layers; ++layer) {
            out.rows.push_back(ExpertRoutingRow{.label = "L" + std::to_string(layer),
                                                .layer = static_cast<std::uint32_t>(layer),
                                                .pass  = 1});
        }
        return out;
    }

    void begin_expert_routing_read() {
        CUDA_CHECK(cudaMemcpyAsync(route_host.data(), route_counts.data, route_host.size(),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaEventRecord(route_read, device.stream));
    }

    [[nodiscard]] bool expert_routing_read_ready() const {
        const cudaError_t status = cudaEventQuery(route_read);
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        return true;
    }

    void wait_expert_routing_read() const { CUDA_CHECK(cudaEventSynchronize(route_read)); }

    [[nodiscard]] std::span<const std::uint32_t> expert_routing_counts() const noexcept {
        return {static_cast<const std::uint32_t*>(route_host.data()), kRouteCounterCells};
    }

    // ------------------------------------------------------------------------------ state

    const Model& model;
    DeviceContext& device;
    const std::string model_id;
    const std::string weights_id;
    const std::vector<std::uint8_t> artifact_fingerprint;
    const PlanInputs inputs;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const std::uint32_t prefill_chunk;
    const IoLayout io_layout;
    const PersistentLayout<Variant> layout;
    const StageWorkspace stages;

    DeviceArena persistent;
    WorkspaceArena workspace;
    std::optional<LayeredPagedKVCache> kv;
    std::vector<Tensor> index_keys; // per QSA layer, the index plane as [128, 16, pages]
    Tensor conv, recurrent, tails, ngram, ple_history, token_counts, route_counts, hc_sync, io,
        egress;
    ops::SamplingConfig* sampling_device = nullptr;

    PinnedHostBuffer io_host;
    PinnedHostBuffer egress_host;
    std::array<TokenId, kMaximumConcurrency> egress_rows{};
    const ops::NgramHashParameters ngram_params;

    static constexpr std::size_t kRouteCounterCells =
        2U * static_cast<std::size_t>(Text::layers) * static_cast<std::size_t>(Text::experts);
    PinnedHostBuffer route_host{kRouteCounterCells * sizeof(std::uint32_t)};
    cudaEvent_t route_read = make_event();

    std::array<LaneState, kMaximumConcurrency> lanes{};

    SpanObserver* observer = nullptr;

private:
    [[nodiscard]] static cudaEvent_t make_event() {
        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    void require_lane(std::uint32_t lane) const {
        if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    }

    [[nodiscard]] static bool running(const LaneState& state) noexcept {
        return state.lifecycle == Lifecycle::Prefilling || state.lifecycle == Lifecycle::Active ||
               state.lifecycle == Lifecycle::Pending;
    }

    [[nodiscard]] std::uint64_t service_work(const runtime::RequestPlanSummary& summary) const {
        const std::uint32_t suffix = summary.prompt_tokens;
        const std::uint64_t prefill =
            suffix == 0 ? 1ULL : 1ULL + (static_cast<std::uint64_t>(suffix) - 1ULL) / prefill_chunk;
        const std::uint64_t decode =
            summary.effective_output_tokens == 0 ? 0ULL : summary.effective_output_tokens - 1ULL;
        return prefill + decode;
    }

    [[nodiscard]] static ops::SamplingConfig
    translate_sampling(const ResolvedSamplingParameters& in) {
        if (!(in.temperature >= 0.0F) || !(in.top_p > 0.0F) || !(in.min_p >= 0.0F)) {
            throw std::invalid_argument("sampling parameters are out of range");
        }
        return ops::SamplingConfig{.temperature       = in.temperature,
                                   .top_k             = in.top_k,
                                   .top_p             = in.top_p,
                                   .min_p             = in.min_p,
                                   .presence_penalty  = in.presence_penalty,
                                   .frequency_penalty = in.frequency_penalty,
                                   .seed              = in.seed,
                                   .token_counts      = nullptr};
    }

    void install_sampling(std::uint32_t lane, const ops::SamplingConfig& config) {
        Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(lane), 1);
        CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream));
        LaneState& state     = lanes[lane];
        state.sampling       = config;
        const bool penalties = config.presence_penalty != 0.0F || config.frequency_penalty != 0.0F;
        state.sampling.token_counts = penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    }

    static void validate_token(TokenId token) {
        if (token < 0 || token >= Text::token_domain) {
            throw RoundFault("sampled token " + std::to_string(token) +
                             " is outside the vocabulary");
        }
    }

    // A fresh sequence: zero recurrent and convolution state, zero PLE history, EOS n-gram
    // history. QSA tails need no reset: a sequence starts on a group boundary.
    void reset_lane_state(std::uint32_t lane) {
        const auto l = static_cast<std::int32_t>(lane);
        for (Tensor view : {conv.slice(2, l, 1), recurrent.slice(3, l, 1),
                            ple_history.slice(2, l, 1)}) {
            CUDA_CHECK(cudaMemsetAsync(view.data, 0, view.bytes(), device.stream));
        }
        const std::array<std::int32_t, 2> eos{Text::eos_token, Text::eos_token};
        auto* host = static_cast<std::int32_t*>(io_host.data());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::copy(eos.begin(), eos.end(), host);
        Tensor history = ngram.slice(1, l, 1);
        CUDA_CHECK(cudaMemcpyAsync(history.data, host, history.bytes(), cudaMemcpyHostToDevice,
                                   device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }

    void clear_lane(std::uint32_t lane) noexcept {
        LaneState& state = lanes[lane];
        state.kv.reset();
        state.prompt.reset();
        state.ledger.clear();
        state.execution_frontier = 0;
        state.ledger_frontier    = 0;
        state.pending            = PendingKind::None;
        state.lifecycle          = Lifecycle::Empty;
    }

    void complete_lane(std::uint32_t lane) noexcept {
        const GenerationTimings timings = lanes[lane].timings;
        clear_lane(lane);
        lanes[lane].timings   = timings;
        lanes[lane].lifecycle = Lifecycle::Complete;
    }

    void resolve_pending(std::uint32_t lane, bool terminal) {
        LaneState& state = lanes[lane];
        if (state.lifecycle != Lifecycle::Pending) {
            throw std::logic_error("pending resolution requires a pending round");
        }
        if (state.pending == PendingKind::Begin) {
            state.execution_frontier = state.prompt_tokens;
            state.ledger_frontier    = state.prompt_tokens + 1;
        } else {
            state.execution_frontier = state.pending_base + 1;
            state.ledger_frontier    = state.pending_base + 2;
        }
        if (state.ledger.size() != state.ledger_frontier) {
            throw std::logic_error("resolved round did not establish a valid frontier");
        }
        state.pending = PendingKind::None;
        if (terminal) {
            complete_lane(lane);
            return;
        }
        state.kv->trim_tokens(state.execution_frontier);
        state.lifecycle = Lifecycle::Active;
    }

    [[nodiscard]] runtime::PrefillStepResult advance_prefill(std::uint32_t lane) {
        LaneState& state          = lanes[lane];
        const auto started        = Clock::now();
        const std::uint32_t begin = state.cursor;
        const std::uint32_t end   = std::min(state.prompt_tokens, begin + prefill_chunk);
        const bool last           = end == state.prompt_tokens;
        const std::span<const TokenId> ids(state.prompt->token_ids);
        run_span(lane, ids.subspan(begin, end - begin), begin, RoutePhase::Prefill, last,
                 ops::kSamplePurposePrefill);
        TokenId token = 0;
        if (last) { token = read_sampled(); }
        device.synchronize();
        state.cursor = end;
        state.timings.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        runtime::PrefillStepResult result;
        result.summary = runtime::BeginSummary{.prompt_tokens        = state.prompt_tokens,
                                               .reused_prompt_tokens = 0,
                                               .prefix_reuse_path    = PrefixReusePath::FullReset};
        result.processed_prompt_tokens = end - begin;
        result.host_input_consumed     = true;
        if (!last) { return result; }

        validate_token(token);
        state.ledger.push_back(token);
        egress_rows[0] = token;
        state.prompt.reset();
        state.pending   = PendingKind::Begin;
        state.lifecycle = Lifecycle::Pending;
        result.complete = true;
        result.round = runtime::GeneratedRound{.tokens = std::span<const TokenId>(egress_rows.data(), 1)};
        return result;
    }

    [[nodiscard]] TokenId read_sampled() {
        CUDA_CHECK(cudaMemcpyAsync(egress_host.data(), egress.data, sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        return *static_cast<const std::int32_t*>(egress_host.data());
    }

    // ---------------------------------------------------------------------------- span

    // One lane's `tokens` at positions [begin, begin + W): every layer, then (with `sample`) the
    // last column's readout and one sampled token in egress[0].
    void run_span(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t begin,
                  RoutePhase phase, bool sample, std::int32_t purpose) {
        const auto width = static_cast<std::int32_t>(tokens.size());
        if (width <= 0 || width > static_cast<std::int32_t>(prefill_chunk)) {
            throw std::logic_error("Qwen4 span width is outside the planned chunk");
        }
        cudaStream_t s = device.stream;
        stage_io(lane, tokens, begin);
        const auto base = static_cast<std::int32_t*>(io.data);
        const Tensor ids(base + io_layout.tokens(), DType::I32, {width});
        const Tensor positions(base + io_layout.positions(), DType::I32, {width, 1});
        const Tensor rope(base + io_layout.rope(), DType::I32, {width, 3});
        const std::int32_t* controls = base + io_layout.controls();
        const Tensor starts(const_cast<std::int32_t*>(controls), DType::I32, {1});
        const Tensor rows(const_cast<std::int32_t*>(controls + 1), DType::I32, {1});
        const Tensor slots(const_cast<std::int32_t*>(controls + 2), DType::I32, {2, 1});
        const Tensor segments(const_cast<std::int32_t*>(controls + 4), DType::I32, {2, 1});
        const Tensor logical(const_cast<std::int32_t*>(controls + 6), DType::I32, {1});

        workspace.reset();
        SpanBuffers<Text> span = SpanBuffers<Text>::alloc(workspace, width);
        WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
        const TextPhase text_phase =
            phase == RoutePhase::Prefill ? TextPhase::Prefill : TextPhase::Verify;
        auto* counts_base = static_cast<std::uint32_t*>(route_counts.data) +
                            static_cast<std::size_t>(phase) * Text::layers * Text::experts;

        Tensor* w_now  = &span.w0;
        Tensor* w_next = &span.w1;
        ops::embedding(ids, model.token_embedding, span.y, s);
        ops::gated_residual_expand_read(span.y, attention_hc(0), kEps, span.residual, span.x,
                                        *w_now, hc_work, hc_sync, s);
        for (int layer = 0; layer < Text::layers; ++layer) {
            if (is_qsa(layer)) {
                qsa_mixer(layer / 4, lane, span, ids, rope, positions, starts, rows, slots, begin,
                          width, text_phase);
            } else {
                gdn_mixer(gdn_index(layer), lane, span, text_phase);
            }
            ops::gated_residual_combine_read(span.residual, span.y, *w_now, moe_hc(layer), kEps,
                                             span.residual, span.x, *w_next, hc_work, hc_sync, s);
            std::swap(w_now, w_next);
            {
                auto scope = workspace.scope();
                WorkspaceArena moe_work(workspace.alloc_bytes(std::max<std::size_t>(stages.moe, 1)));
                Variant::post_mixer(span.x, post_mixer(layer), span.y, text_phase, moe_work, s,
                                    counts_base + static_cast<std::size_t>(layer) * Text::experts);
            }
            if (layer == Text::ple_layer - 1) {
                ops::gated_residual_combine(span.residual, span.y, *w_now, span.residual, s);
                if (observer != nullptr) { observer->layer_output(layer, span.residual); }
                ple(lane, span, ids, segments);
                ops::gated_residual_read(span.residual, attention_hc(layer + 1), kEps, span.x,
                                         *w_next, hc_work, hc_sync, s);
                std::swap(w_now, w_next);
            } else if (layer + 1 < Text::layers) {
                ops::gated_residual_combine_read(span.residual, span.y, *w_now,
                                                 attention_hc(layer + 1), kEps, span.residual,
                                                 span.x, *w_next, hc_work, hc_sync, s);
                std::swap(w_now, w_next);
                if (observer != nullptr) { observer->layer_output(layer, span.residual); }
            } else {
                ops::gated_residual_combine(span.residual, span.y, *w_now, span.residual, s);
                if (observer != nullptr) { observer->layer_output(layer, span.residual); }
            }
        }

        if (observer != nullptr && observer->every_position() && phase == RoutePhase::Prefill) {
            for (std::int32_t first = 0; first < width; first += kReadoutBlock) {
                const std::int32_t count = std::min(kReadoutBlock, width - first);
                auto scope               = workspace.scope();
                HeadBuffers<Text> head   = readout(span, hc_work, first, count);
                observer->readout(begin + static_cast<std::uint32_t>(first), head.hidden,
                                  head.logits);
            }
        }
        if (!sample) { return; }
        auto scope             = workspace.scope();
        HeadBuffers<Text> head = readout(span, hc_work, width - 1, 1);
        if (observer != nullptr && !(observer->every_position() && phase == RoutePhase::Prefill)) {
            observer->readout(begin + static_cast<std::uint32_t>(width - 1), head.hidden,
                              head.logits);
        }
        WorkspaceArena sample_work(workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1)));
        Tensor out(egress.data, DType::I32, {1});
        ops::sample(head.logits, out, Text::token_domain, sampling_device + lane, logical, purpose,
                    sample_work, s);
    }

    // The final mixer read and the head over columns [first, first + count).
    [[nodiscard]] HeadBuffers<Text> readout(const SpanBuffers<Text>& span,
                                            WorkspaceArena& hc_work, std::int32_t first,
                                            std::int32_t count) {
        cudaStream_t s         = device.stream;
        HeadBuffers<Text> head = HeadBuffers<Text>::alloc(workspace, count);
        Tensor hidden          = head.hidden.slice(1, 0, count);
        Tensor no_inject;
        ops::gated_residual_read(span.residual.slice(1, first, count), model.final_mixer, kEps,
                                 hidden, no_inject, hc_work, hc_sync, s);
        auto scope = workspace.scope();
        WorkspaceArena head_work(workspace.alloc_bytes(std::max<std::size_t>(stages.head, 1)));
        ops::linear(hidden, model.output_head, head.logits, ops::LinearPolicy::A16Only, head_work,
                    s);
        return head;
    }

    void stage_io(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t begin) {
        const auto width = static_cast<std::int32_t>(tokens.size());
        auto* host       = static_cast<std::int32_t*>(io_host.data());
        // The previous span's copy has completed: every span ends on a host synchronization.
        for (std::int32_t t = 0; t < width; ++t) {
            const auto position = static_cast<std::int32_t>(begin) + t;
            host[io_layout.tokens() + t]    = tokens[static_cast<std::size_t>(t)];
            host[io_layout.positions() + t] = position;
            for (int axis = 0; axis < 3; ++axis) {
                host[io_layout.rope() + axis * width + t] = position; // Text: T = H = W
            }
        }
        std::int32_t* controls = host + io_layout.controls();
        controls[0]            = static_cast<std::int32_t>(begin);
        controls[1]            = static_cast<std::int32_t>(lane);
        controls[2]            = static_cast<std::int32_t>(lane);
        controls[3]            = static_cast<std::int32_t>(lane);
        controls[4]            = 0;
        controls[5]            = width;
        controls[6]            = static_cast<std::int32_t>(begin) + width;
        controls[7]            = 0;
        CUDA_CHECK(cudaMemcpyAsync(io.data, host, io.bytes(), cudaMemcpyHostToDevice,
                                   device.stream));
        CUDA_CHECK(cudaMemcpyAsync(sampling_device + lane, &lanes[lane].sampling,
                                   sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice,
                                   device.stream));
    }

    // ------------------------------------------------------------------------- mixers

    [[nodiscard]] static constexpr bool is_qsa(int layer) noexcept { return layer % 4 == 3; }

    [[nodiscard]] static constexpr int gdn_index(int layer) noexcept {
        return layer - (layer + 1) / 4;
    }

    [[nodiscard]] const ops::GatedResidualWeights& attention_hc(int layer) const {
        return is_qsa(layer) ? model.qsa_layers[static_cast<std::size_t>(layer / 4)].attention_hc
                             : model.gdn_layers[static_cast<std::size_t>(gdn_index(layer))]
                                   .attention_hc;
    }

    [[nodiscard]] const ops::GatedResidualWeights& moe_hc(int layer) const {
        return is_qsa(layer) ? model.qsa_layers[static_cast<std::size_t>(layer / 4)].moe_hc
                             : model.gdn_layers[static_cast<std::size_t>(gdn_index(layer))].moe_hc;
    }

    [[nodiscard]] const typename Variant::PostMixerWeights& post_mixer(int layer) const {
        return is_qsa(layer) ? model.qsa_layers[static_cast<std::size_t>(layer / 4)].post_mixer
                             : model.gdn_layers[static_cast<std::size_t>(gdn_index(layer))]
                                   .post_mixer;
    }

    void qsa_mixer(int index, std::uint32_t lane, SpanBuffers<Text>& span, const Tensor&,
                   const Tensor& rope, const Tensor& positions, const Tensor& starts,
                   const Tensor& rows, const Tensor& slots, std::uint32_t begin,
                   std::int32_t width, TextPhase phase) {
        cudaStream_t s = device.stream;
        const auto& w  = model.qsa_layers[static_cast<std::size_t>(index)];
        auto scope     = workspace.scope();
        QsaBuffers<Text> b = QsaBuffers<Text>::alloc(workspace, width);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.qsa, 1)));

        Variant::qsa_projection(span.x, w.projection, b.query, b.gate, b.key, b.value, b.index,
                                phase, work, s);
        Tensor q  = b.query.view({Text::head_dim, Text::q_heads, width});
        Tensor k  = b.key.view({Text::head_dim, Text::kv_heads, width});
        Tensor qn = b.query_normed.view({Text::head_dim, Text::q_heads, width});
        Tensor kn = b.key_normed.view({Text::head_dim, Text::kv_heads, width});
        ops::rmsnorm(q, w.query_norm, kEps, true, qn, s);
        ops::rmsnorm(k, w.key_norm, kEps, true, kn, s);
        ops::rope(rope, Text::rotary_dim, Text::rope_theta, ops::RopeFrequency::ReciprocalPower,
                  qn, kn, s);

        const ops::QsaIndexBatch batch{.keys   = index_keys[static_cast<std::size_t>(index)],
                                       .tables = kv->pool().block_tables(),
                                       .rows   = rows,
                                       .starts = starts};
        Tensor layer_tails = tails.slice(2, index, 1).view(
            {ops::kQsaTailWords, static_cast<std::int32_t>(max_concurrency)});
        Tensor index_query = b.index_query.view({Text::index_q_heads * Text::index_dim, width, 1});
        ops::qsa_index_prepare(b.index.view({Text::index_rows, width, 1}), rope,
                               w.index_query_norm, w.index_key_norm, batch, slots, layer_tails,
                               index_query, s);
        Tensor ids    = b.ids.view({ops::kSparseGqaMaximumGroups, width, 1});
        Tensor counts = b.counts.view({width, 1});
        ops::qsa_index_select(index_query, batch, static_cast<int>(begin) + width, ids, counts,
                              work, s);
        Tensor attention = b.attention.view({Text::head_dim, Text::q_heads, width, 1});
        ops::sparse_gqa_attention(qn.view({Text::head_dim, Text::q_heads, width, 1}),
                                  b.gate.view({Text::head_dim, Text::q_heads, width, 1}),
                                  kn.view({Text::head_dim, Text::kv_heads, width, 1}),
                                  b.value.view({Text::head_dim, Text::kv_heads, width, 1}),
                                  positions, Tensor{}, rows, ids, counts, Variant::attention_scale,
                                  kv->batch_layer_view(static_cast<std::uint32_t>(index)), work,
                                  attention, s);
        Variant::attention_output_projection(b.attention, w.output, span.y, phase, work, s);
        (void)lane;
    }

    void gdn_mixer(int index, std::uint32_t lane, SpanBuffers<Text>& span, TextPhase phase) {
        cudaStream_t s     = device.stream;
        const auto& w      = model.gdn_layers[static_cast<std::size_t>(index)];
        const auto width   = static_cast<std::int32_t>(span.x.ne[1]);
        auto scope         = workspace.scope();
        GdnBuffers<Text> b = GdnBuffers<Text>::alloc(workspace, width);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.gdn, 1)));
        const auto l = static_cast<std::int32_t>(lane);

        Variant::gdn_input_projection(span.x, w.projection, b.qkv, b.z, b.g, b.beta, phase, work,
                                      s);
        Tensor conv_state = conv.slice(2, l, 1).slice(1, index, 1).view(
            {Text::conv_dim, Text::conv_state});
        ops::causal_conv1d_silu(b.qkv, w.convolution, conv_state, conv_state, b.convolved, s);
        ops::extract_bf16_columns(b.convolved, 0, b.query, s);
        ops::extract_bf16_columns(b.convolved, Text::key_dim, b.key, s);
        ops::extract_bf16_columns(b.convolved, 2 * Text::key_dim, b.value, s);
        Tensor state = recurrent.slice(3, l, 1).slice(2, index, 1).view(
            {Text::gdn_head_dim, Text::gdn_head_dim, Text::gdn_v_heads});
        Tensor core = b.core.view({Text::gdn_head_dim, Text::gdn_v_heads, width});
        ops::gated_delta_net(b.query.view({Text::gdn_head_dim, Text::gdn_qk_heads, width}),
                             b.key.view({Text::gdn_head_dim, Text::gdn_qk_heads, width}),
                             b.value.view({Text::gdn_head_dim, Text::gdn_v_heads, width}), b.g,
                             b.beta, Variant::gdn_scale, /*normalize_qk=*/true, work, state, core,
                             s);
        Tensor normed = b.normed.view({Text::gdn_head_dim, Text::gdn_v_heads, width});
        ops::gated_rmsnorm(core, w.norm, b.z.view({Text::gdn_head_dim, Text::gdn_v_heads, width}),
                           kEps, ops::RmsGate::Sigmoid, normed, s);
        Variant::gdn_output_projection(b.normed, w.output, span.y, phase, work, s);
    }

    // r += PLE(r, ids) before layer 1's attention read.
    void ple(std::uint32_t lane, SpanBuffers<Text>& span, const Tensor& ids,
             const Tensor& segments) {
        cudaStream_t s     = device.stream;
        const auto width   = static_cast<std::int32_t>(span.x.ne[1]);
        auto scope         = workspace.scope();
        PleBuffers<Text> b = PleBuffers<Text>::alloc(workspace, width);
        WorkspaceArena work(workspace.alloc_bytes(std::max<std::size_t>(stages.ple, 1)));
        const auto l = static_cast<std::int32_t>(lane);

        Tensor history = ngram.slice(1, l, 1);
        ops::ngram_hash(ids, segments, history, ngram_params, b.rows, s);
        ops::ple_lookup(model.ple.table, b.rows, b.embedding, s);
        ops::linear(b.embedding, model.ple.key_projection, b.key, ops::LinearPolicy::A16Only, work,
                    s);
        ops::linear(b.embedding, model.ple.value_projection, b.value, ops::LinearPolicy::A16Only,
                    work, s);
        Tensor mix_history = ple_history.slice(2, l, 1);
        ops::ple_mix(span.residual, b.key, b.value, model.ple.mix, segments, mix_history, work, s);
    }
};

} // namespace detail
} // namespace ninfer::targets::qwen4
