#pragma once

// Decisions (runtime/decision) on the Muse Glimmer family Program. A decision is a prefill-only
// lane. Its state prefills in ordinary chunks (Vision encodes the uncached state images as for a
// prompt); once the state is done, every distinct question image is encoded once into the lane's
// Vision output. Short branches run as packed passes whose segmented attention reads the rings and
// pages without writing them. Long branches run chunk by chunk as an ordinary continuation of the
// state: the target rings at the state are saved to the lane's pinned checkpoint buffer before the
// first and restored after each, and their global KV lands above the state. The pointer head
// scores every question from final-norm readouts. An embedding runs the same units with its
// items as branches; the embedding head reads the final norm at each item's pooling token, and
// the lane retains nothing. Neither ever computes logits, samples, drafts, touches the assistant
// context or captures a turn checkpoint. Included once from api_impl.h.

#include "targets/muse_glimmer/impl/runtime/program.h"

#include "ninfer/ops/pointer_head.h"
#include "ninfer/ops/scatter.h"
#include "runtime/decision/plan.h"
#include "runtime/decision/prompt_cache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::muse_glimmer::detail {

namespace decision_detail {

// The media runs of `media` that start inside [0, depth), as an image prefix of that depth keeps.
[[nodiscard]] inline image::MediaIdentity prefix_media(const image::MediaIdentity& media,
                                                       std::uint32_t depth) {
    image::MediaIdentity out;
    for (const image::MediaRun& run : media) {
        if (run.begin < depth) { out.push_back(run); }
    }
    return out;
}

// Whether a lane's decision state at `depth` is a prefix of the decision state row `state`. A
// state may continue at its own end: the branches then run directly over it.
[[nodiscard]] inline bool continues_state(const LaneState& lane, const PreparedPrompt& state,
                                          std::uint32_t depth) {
    const std::span<const TokenId> tokens(state.token_ids);
    return depth != 0 && depth <= tokens.size() && depth <= lane.ledger.size() &&
           image::common_prefix(tokens.first(depth), lane.ledger,
                                prefix_media(image::media_identity(state), depth),
                                prefix_media(lane.media, depth)) == depth;
}

// State chunks from `reuse_base`, each split at the next capture frontier (ascending `captures`,
// all past `reuse_base` and inside the state), as decision_state_unit issues them.
[[nodiscard]] inline std::uint64_t
state_units(std::uint32_t state, std::uint32_t reuse_base, std::uint32_t chunk,
            std::span<const std::uint32_t> captures = {}) noexcept {
    std::uint64_t units = 0;
    for (const std::uint32_t end : captures) {
        if (end <= reuse_base || end >= state) { continue; }
        units += 1ULL + (static_cast<std::uint64_t>(end - reuse_base) - 1ULL) / chunk;
        reuse_base = end;
    }
    const std::uint32_t suffix = state - reuse_base;
    return units +
           (suffix == 0 ? 0ULL : 1ULL + (static_cast<std::uint64_t>(suffix) - 1ULL) / chunk);
}

inline void upload_i32(std::span<const std::int32_t> host, const Tensor& device,
                       cudaStream_t stream) {
    if (device.dtype != DType::I32 || device.data == nullptr ||
        device.bytes() != host.size() * sizeof(std::int32_t)) {
        throw std::logic_error("decision index upload does not match its device view");
    }
    CUDA_CHECK(
        cudaMemcpyAsync(device.data, host.data(), device.bytes(), cudaMemcpyHostToDevice, stream));
}

} // namespace decision_detail

// ------------------------------------------------------------------------------ planning

template <class Variant>
auto ProgramImpl<Variant>::plan_decision_base(
    const DecisionPrompt& prompt, const runtime::ResolvedDecisionOptions& options) -> BasePlan {
    const bool embedding = options.readout == runtime::BranchReadout::Embedding;
    if (!model.lora || (embedding ? !embedding_host : decision_keys.data == nullptr)) {
        throw std::invalid_argument(embedding ? "embeddings need a pool with an embedding adapter"
                                              : "decisions need a pool with a decision adapter");
    }
    const auto& lora   = *model.lora;
    const auto adapter = static_cast<std::size_t>(options.adapter);
    if (options.adapter < 0 || adapter >= lora.kinds.size() ||
        lora.kinds[adapter] !=
            (embedding ? LoraAdapterKind::Embedding : LoraAdapterKind::Decision)) {
        throw std::invalid_argument("the selected adapter does not serve this readout");
    }
    double temperature = 0.0;
    if (embedding) {
        if (!lora.embedding_head.present() || lora.embedding_dims.size() != lora.kinds.size() ||
            options.embedding_dimensions == 0 ||
            options.embedding_dimensions >
                static_cast<std::uint32_t>(lora.embedding_dims[adapter])) {
            throw std::invalid_argument("embedding dimensions exceed the adapter's head");
        }
    } else {
        if (!lora.decision_head.present() ||
            lora.decision_temperatures.size() != lora.kinds.size()) {
            throw std::logic_error("the decision adapter pool carries no pointer head");
        }
        temperature = lora.decision_temperatures[adapter];
        if (!std::isfinite(temperature) || temperature <= 0.0) {
            throw std::logic_error("decision adapter temperature must be positive and finite");
        }
    }
    const std::uint32_t state = prompt.state_tokens();
    if (state == 0 || state != prompt.state.token_ids.size() || prompt.branches.empty()) {
        throw std::invalid_argument("decision prompt holds no state or no question");
    }
    const DecisionBranchMedia& media = prompt.branch_media;
    if ((prompt.state.has_media() || media.has_media()) && !inputs.features.vision) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    runtime::decision::validate_layout(prompt, options.readout);
    // The question images share the Vision output, one row range per distinct image.
    std::uint64_t rows = 0;
    for (const media::muse_glimmer::Item& item : media.images) { rows += item.rows(); }
    if (rows > static_cast<std::uint64_t>(VisionEncoder<Variant>::max_rows)) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "decision question images exceed the Vision row envelope");
    }
    for (const DecisionBranch& branch : prompt.branches) {
        for (const DecisionBranchImage& image : branch.images) {
            if (image.item >= media.images.size() ||
                static_cast<std::uint64_t>(media.images[image.item].rows()) != image.count) {
                throw std::invalid_argument("decision question image span names no item");
            }
        }
    }
    for (const auto* tokens : {&prompt.state.token_ids, &prompt.branch_tokens}) {
        for (const TokenId id : *tokens) {
            if (id < 0 || id >= Text::vocab_rows) {
                throw std::invalid_argument(
                    "decision prompt contains a token outside the model vocabulary");
            }
        }
    }
    if (runtime::decision::decision_context_tokens(prompt) > capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "decision state and its longest branch exceed Engine context capacity");
    }
    // An embedding pass reads out every item it packs, so its items are capped at the head
    // scratch's readout columns.
    auto plan = std::make_shared<runtime::decision::DecisionPlan>(
        embedding ? runtime::decision::plan_decision(
                        prompt, prefill_chunk,
                        static_cast<std::uint32_t>(embedding_readouts(prefill_chunk)))
                  : runtime::decision::plan_decision(prompt, prefill_chunk));
    if (embedding) {
        // An embedding retains nothing: its lane clears once its last item is read out.
        plan->readout              = runtime::BranchReadout::Embedding;
        plan->embedding_dimensions = options.embedding_dimensions;
    } else {
        plan->logit_scale =
            runtime::decision::pointer_logit_scale(kDecisionPointerDim, temperature);
        plan->retain_state = options.allow_prefix_reuse;
    }

    auto base                            = std::make_unique<RequestBasePlanImpl<Variant>>();
    base->adapter                        = options.adapter;
    base->reusable                       = options.allow_prefix_reuse && !embedding;
    base->summary.prompt_tokens          = plan->input_tokens;
    base->summary.effective_limit_reason = FinishReason::None;
    base->summary.transient_alignment    = 1;
    base->summary.transient_bytes        = 0;
    base->kv_page_entitlement            = pages_for_tokens(state + plan->scratch_extent);
    base->kv_page_ceiling                = base->kv_page_entitlement;
    base->summary.admission              = runtime::AdmissionResources{
                     .active_lanes = 1, .main_kv_pages = base->kv_page_entitlement, .backend_kv_pages = 0};
    base->summary.service_work_quanta =
        decision_detail::state_units(state, 0, plan->pass_columns) + plan->branch_units;
    base->decision = std::move(plan);
    return BasePlan(std::move(base));
}

// Only a retained decision state of the same adapter and prompt-cache partition continues: its
// rings exist only at its own frontier, so that frontier must be a prefix of this state the
// request's cache mode lets it reuse.
template <class Variant>
auto ProgramImpl<Variant>::plan_decision_for_lane(
    std::uint32_t lane, const DecisionPrompt& prompt, const BasePlan& base_plan,
    std::span<const std::uint32_t> capture_depths) -> Plan {
    require_lane(lane);
    if (running(lanes[lane])) {
        throw std::logic_error("cannot plan a request while the lane is active");
    }
    if (base_plan.impl_ == nullptr || !base_plan.impl_->decision) {
        throw std::logic_error("request base plan is not a decision");
    }
    const RequestBasePlanImpl<Variant>& base        = *base_plan.impl_;
    const runtime::decision::DecisionPlan& decision = *base.decision;
    if (prompt.state.token_ids.size() + prompt.branch_tokens.size() != decision.input_tokens ||
        prompt.state_tokens() != decision.state_tokens) {
        throw std::invalid_argument("decision base plan does not describe the prompt");
    }
    auto plan                 = std::make_unique<RequestPlanImpl<Variant>>();
    plan->summary             = base.summary;
    plan->kv_page_entitlement = base.kv_page_entitlement;
    plan->kv_page_ceiling     = base.kv_page_ceiling;
    plan->reusable            = base.reusable;
    plan->adapter             = base.adapter;
    plan->decision            = base.decision;
    const LaneState& state    = lanes[lane];
    if (base.reusable && state.retained && state.kv && state.decision_state &&
        state.adapter == base.adapter && state.decision_partition == prompt.cache_key &&
        decision_detail::continues_state(state, prompt.state, state.execution_frontier) &&
        runtime::decision::l1_continues(prompt, state.execution_frontier)) {
        plan->reuse      = PrefixReusePath::AppendAtFrontier;
        plan->reuse_base = state.execution_frontier;
    }
    // A lease of the KV tail needs a lane that holds none of it; question images read the
    // Vision output through the last branch unit showing one.
    const bool branch_media = prompt.branch_media.has_media();
    if (state.kv && state.kv->tail_page_count() &&
        (branch_media || media_after(prompt.state, plan->reuse_base))) {
        plan->reuse      = PrefixReusePath::FullReset;
        plan->reuse_base = 0;
    }
    plan->summary.reusable_prompt_tokens = plan->reuse_base;
    plan->capture_frontiers =
        runtime::decision::capture_frontiers(prompt, capture_depths, plan->reuse_base);
    plan->vision = plan_vision<Variant>(prompt.state, plan->reuse_base);
    if (branch_media || !plan->vision.empty()) {
        if (encoder_work) {
            plan->summary.kv_tail_pages = tail.tail_pages();
        } else {
            plan->summary.transient_bytes     = vision_output_bytes<Variant>;
            plan->summary.transient_alignment = 256;
        }
    }
    plan->summary.admission.main_kv_pages = plan->kv_page_entitlement + plan->summary.kv_tail_pages;
    plan->summary.service_work_quanta =
        decision_detail::state_units(decision.state_tokens, plan->reuse_base, decision.pass_columns,
                                     plan->capture_frontiers) +
        decision.branch_units;
    return Plan(std::move(plan));
}

// ----------------------------------------------------------------------------- execution

template <class Variant>
runtime::PrefillStepResult
ProgramImpl<Variant>::start_decision_lane(std::uint32_t lane, DecisionPrompt&& prompt,
                                          Plan&& plan_in, runtime::TransientRegion transient) {
    require_lane(lane);
    if (plan_in.impl_ == nullptr || !plan_in.impl_->decision) {
        throw std::invalid_argument("request plan is not a decision");
    }
    RequestPlanImpl<Variant>& plan = *plan_in.impl_;
    const auto& decision           = plan.decision;
    LaneState& state               = lanes[lane];
    if (running(state)) { throw std::logic_error("a decision requires a free request lane"); }
    if (prompt.state.token_ids.size() + prompt.branch_tokens.size() != decision->input_tokens ||
        prompt.state_tokens() != decision->state_tokens) {
        throw std::invalid_argument("request plan does not describe the decision");
    }
    const std::uint32_t base = plan.reuse_base;
    if (plan.reuse != PrefixReusePath::FullReset &&
        (plan.reuse != PrefixReusePath::AppendAtFrontier || !state.retained || !state.kv ||
         !state.decision_state || state.adapter != plan.adapter ||
         state.execution_frontier != base ||
         !decision_detail::continues_state(state, prompt.state, base))) {
        throw std::logic_error("planned resident decision state is no longer reusable");
    }
    try {
        order_after_checkpoint(lane);
        state.checkpoint = {};
        if (plan.reuse == PrefixReusePath::FullReset) { state.kv.reset(); }
        // Acquire before reserving or growing the allocation, as a prompt prefill does.
        if (plan.summary.kv_tail_pages) {
            auto& vision = state.vision.emplace();
            vision.lease = std::make_unique<runtime::VisionLease>(
                *pool, *model.pinned_vision, lease_layout.weights.bind(tail.alias()),
                device.stream);
            vision.output = lease_layout.output.bind(tail.alias());
        } else if (plan.summary.transient_bytes) {
            if (!transient || transient.size < plan.summary.transient_bytes) {
                throw std::invalid_argument("Muse Glimmer Vision needs a feature buffer");
            }
            state.vision.emplace().output = {transient.data, transient.size};
        }
        if (plan.reuse == PrefixReusePath::FullReset) {
            state.kv.emplace(pool->reserve(plan.kv_page_entitlement));
            state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
        } else {
            state.kv->trim_tokens(base);
            state.kv->set_page_entitlement(
                std::max(state.kv->mapped_page_count(), plan.kv_page_entitlement));
        }
        state.retained           = false;
        state.decision_state     = false;
        state.decision_partition = prompt.cache_key;
        state.adapter            = plan.adapter;
        state.kv->materialize_tokens(decision->state_tokens + decision->scratch_extent,
                                     device.stream);
        state.ledger             = prompt.state.token_ids;
        state.media              = image::media_identity(prompt.state);
        state.execution_frontier = base;
        state.ledger_frontier    = base;
        state.timings            = {};
        state.speculative        = {};
        state.kv_page_ceiling    = plan.kv_page_ceiling;
        state.pending            = PendingKind::None;
        state.prompt_tokens      = decision->input_tokens;
        state.reuse_base         = base;
        state.reuse              = plan.reuse;
        state.reusable           = false;
        state.capture_frontiers  = std::move(plan.capture_frontiers);
        state.captured.clear();
        state.prompt.reset();
        state.logprobs.reset();
        state.draft = {};
        if (state.vision) { state.vision->batches = std::move(plan.vision); }
        const std::size_t questions = prompt.branches.size();
        DecisionRun& run =
            state.decision.emplace(DecisionRun{.prompt = std::move(prompt), .plan = decision});
        run.state_cursor = base;
        (decision->readout == runtime::BranchReadout::Embedding ? run.outcome.embeddings
                                                                : run.outcome.probabilities)
            .resize(questions);
        run.outcome.reused_state_tokens = base;
        state.lifecycle                 = Lifecycle::Prefilling;
        return advance_decision(lane);
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(lane);
        throw;
    }
}

template <class Variant>
runtime::PrefillStepResult ProgramImpl<Variant>::advance_decision(std::uint32_t lane) {
    LaneState& state = lanes[lane];
    if (!state.decision || state.decision->complete) {
        throw std::logic_error("decision step requires a decision in progress");
    }
    DecisionRun& run                            = *state.decision;
    const runtime::decision::DecisionPlan& plan = *run.plan;
    const auto started                          = Clock::now();
    const auto elapsed                          = [&] {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    std::uint32_t processed = 0;
    if (run.state_cursor < plan.state_tokens) {
        processed = decision_state_unit(lane, run);
        run.outcome.state_seconds += elapsed();
    } else {
        if (run.prompt.branch_media.has_media() && run.branch_rows.empty()) {
            encode_branch_images(lane, run);
        }
        if (run.next_pass < plan.passes.size()) {
            const auto& pass = plan.passes[run.next_pass];
            decision_pass_unit(lane, run, pass);
            processed = pass.columns;
            ++run.next_pass;
            ++run.outcome.branch_passes;
        } else if (run.next_long < plan.long_branches.size()) {
            processed = decision_long_unit(lane, run);
            ++run.outcome.long_branch_chunks;
        }
        run.outcome.branch_seconds += elapsed();
    }
    run.outcome.vision_seconds = state.timings.vision_seconds;
    runtime::PrefillStepResult result;
    if (state.vision && !decision_reads_images(run)) {
        result.release_transient = !state.vision->lease;
        state.vision.reset();
    }
    run.complete = run.state_cursor == plan.state_tokens && run.next_pass == plan.passes.size() &&
                   run.next_long == plan.long_branches.size();
    result.summary =
        runtime::BeginSummary{.prompt_tokens        = plan.input_tokens,
                              .reused_prompt_tokens = run.outcome.reused_state_tokens,
                              .prefix_reuse_path    = run.outcome.reused_state_tokens != 0
                                                          ? PrefixReusePath::AppendAtFrontier
                                                          : PrefixReusePath::FullReset};
    result.holding_kv_tail         = state.vision && state.vision->lease;
    result.processed_prompt_tokens = processed;
    result.complete                = run.complete;
    result.host_input_consumed     = true;
    return result;
}

// Stages one decision span of B = 1 in the prefill I/O region: the tokens and positions, the lane
// selector, the ring commit count and the adapter slot, then for a branch pass continuing the
// state at `position` its segment table, every column at position + i - c_s.
template <class Variant>
SpanControl
ProgramImpl<Variant>::stage_decision_span(std::uint32_t lane, std::span<const TokenId> ids,
                                          std::uint32_t position,
                                          std::span<const runtime::branch_pack::Segment> segments) {
    const auto width        = static_cast<std::int32_t>(ids.size());
    const auto base         = static_cast<std::int32_t>(prefill_chunk);
    const auto count        = static_cast<std::int32_t>(segments.size());
    const std::int32_t slot = lora_residency.slot_of(lanes[lane].adapter);
    if (width == 0 || width > base || count > base || slot < 0) {
        throw std::logic_error("decision span does not fit the prefill ingress");
    }
    const std::int32_t commit = std::min(width, static_cast<std::int32_t>(Geometry::ring_rows));
    auto* host                = static_cast<std::int32_t*>(prefill_host.data());
    std::copy(ids.begin(), ids.end(), host);
    if (segments.empty()) {
        for (std::int32_t column = 0; column < width; ++column) {
            host[base + column] = static_cast<std::int32_t>(position) + column;
        }
    } else {
        std::int32_t* table = host + 2 * base + 4;
        for (std::int32_t s = 0; s < count; ++s) {
            const runtime::branch_pack::Segment& segment = segments[static_cast<std::size_t>(s)];
            table[2 * s]                                 = segment.column;
            table[2 * s + 1]                             = segment.length;
            for (std::int32_t i = 0; i < segment.length; ++i) {
                host[base + segment.column + i] = static_cast<std::int32_t>(position) + i;
            }
        }
    }
    host[2 * base]     = static_cast<std::int32_t>(lane);
    host[2 * base + 1] = commit;
    host[2 * base + 2] = 0;
    host[2 * base + 3] = slot;
    CUDA_CHECK(cudaMemcpyAsync(prefill_io.data, host, prefill_io.bytes(), cudaMemcpyHostToDevice,
                               device.stream));

    auto* io = static_cast<std::int32_t*>(prefill_io.data);
    SpanControl span;
    span.width          = width;
    span.batch          = 1;
    span.tokens         = Tensor(io, DType::I32, {width});
    span.positions      = Tensor(io + base, DType::I32, {width, 1});
    span.selectors      = Tensor(io + 2 * base, DType::I32, {1});
    span.commit_counts  = Tensor(io + 2 * base + 1, DType::I32, {1});
    span.commit_columns = commit;
    span.max_visible    = position + static_cast<std::uint32_t>(width);
    span.readout_first  = width - 1;
    span.readout        = 1;
    span.purpose        = ops::kSamplePurposePrefill;
    span.lora           = LoraMode::On;
    span.adapters       = Tensor(io + 2 * base + 3, DType::I32, {1});
    span.occupant       = &model.lora->bank->pool()[static_cast<std::size_t>(lanes[lane].adapter)];
    if (!segments.empty()) {
        span.segments       = Tensor(io + 2 * base + 4, DType::I32, {2, count});
        span.segment_prefix = static_cast<std::int32_t>(position);
    }
    return span;
}

template <class Variant>
template <class Readout>
void ProgramImpl<Variant>::run_decision_span(const SpanControl& span, Readout&& readout) {
    auto scope        = workspace.scope();
    SpanBuffers spans = allocate_span<Variant>(workspace, span.width, 1, 1);
    run_layers(span, spans);
    readout(spans);
}

template <class Variant>
Tensor ProgramImpl<Variant>::normed_readouts(const Tensor& x, SpanBuffers& b,
                                             std::span<const std::int32_t> columns,
                                             const Tensor& index_storage,
                                             std::span<const std::int32_t> observed_windows,
                                             std::span<const std::int32_t> observed_positions) {
    const auto count     = static_cast<std::int32_t>(columns.size());
    const Tensor indices = index_storage.slice(0, 0, count);
    decision_detail::upload_i32(columns, indices, device.stream);
    // `mlp` ([intermediate, W]) and `projected` ([D, W]) are free once the layers are done.
    Tensor gathered(b.mlp.data, DType::BF16, {kD, count});
    ops::gather_bf16_columns(x, indices, gathered, device.stream);
    Tensor normed(b.projected.data, DType::BF16, {kD, count});
    ops::rmsnorm(gathered, model.final_norm, kEps, false, normed, device.stream);
    if (observer != nullptr) {
        observer->decision_readout(observed_windows, observed_positions, normed);
    }
    return normed;
}

// Scores every question of `questions` (decide column, first key, key count) and copies the
// per-option probabilities, in key order, to `decision_host`.
template <class Variant>
void ProgramImpl<Variant>::score_options(const Tensor& queries, const Tensor& keys,
                                         std::span<const std::int32_t> questions,
                                         const Tensor& table_storage,
                                         const Tensor& probabilities_storage, float scale) {
    const std::int32_t count = keys.ne[1];
    const Tensor table       = table_storage.slice(1, 0, queries.ne[1]);
    decision_detail::upload_i32(questions, table, device.stream);
    Tensor probabilities = probabilities_storage.slice(0, 0, count);
    ops::pointer_head_score(queries, keys, table, scale, probabilities, device.stream);
    CUDA_CHECK(cudaMemcpyAsync(decision_host->data(), probabilities.data, probabilities.bytes(),
                               cudaMemcpyDeviceToHost, device.stream));
}

template <class Variant>
runtime::lora::DecisionHeadPlanes ProgramImpl<Variant>::decision_head(std::int32_t adapter) const {
    return model.lora->decision_head.slot(lora_residency.slot_of(adapter), model.lora->slots);
}

template <class Variant>
void ProgramImpl<Variant>::project_embeddings(std::uint32_t lane, const DecisionRun& run,
                                              SpanBuffers& b, std::span<const std::int32_t> columns,
                                              std::span<const std::int32_t> observed_windows,
                                              std::span<const std::int32_t> observed_positions) {
    const auto dimensions       = static_cast<std::int32_t>(run.plan->embedding_dimensions);
    const auto count            = static_cast<std::int32_t>(columns.size());
    const std::int32_t readouts = embedding_readouts(prefill_chunk);
    const auto& head            = model.lora->embedding_head;
    if (count == 0 || count > readouts) {
        throw std::logic_error("embedding readouts exceed the head scratch");
    }
    const runtime::lora::EmbeddingHeadPlanes planes =
        head.slot(lora_residency.slot_of(lanes[lane].adapter), model.lora->slots, dimensions);
    const EmbeddingHeadScratch scratch =
        allocate_embedding_head(workspace, readouts, head.max_dim());
    const Tensor normed =
        normed_readouts(b.x, b, columns, scratch.columns, observed_windows, observed_positions);
    Tensor vectors(scratch.vectors.data, DType::FP32, {dimensions, count});
    ops::pointer_head_project(normed, planes.weight, planes.bias, vectors, device.stream);
    CUDA_CHECK(cudaMemcpyAsync(embedding_host->data(), vectors.data, vectors.bytes(),
                               cudaMemcpyDeviceToHost, device.stream));
}

template <class Variant>
void ProgramImpl<Variant>::store_embeddings(DecisionRun& run,
                                            std::span<const std::uint32_t> items) {
    const auto* host    = static_cast<const float*>(embedding_host->data());
    const std::size_t d = run.plan->embedding_dimensions;
    for (std::size_t i = 0; i < items.size(); ++i) {
        run.outcome.embeddings[items[i]].assign(host + i * d, host + (i + 1) * d);
    }
}

template <class Variant>
void ProgramImpl<Variant>::observe_span(SpanBuffers& b, std::span<const std::int32_t> windows,
                                        std::span<const std::int32_t> positions) {
    Tensor normed(b.projected.data, DType::BF16, {kD, b.x.ne[1]});
    ops::rmsnorm(b.x, model.final_norm, kEps, false, normed, device.stream);
    observer->decision_hidden(windows, positions, normed);
}

template <class Variant>
std::uint32_t ProgramImpl<Variant>::decision_state_unit(std::uint32_t lane, DecisionRun& run) {
    LaneState& state          = lanes[lane];
    const std::uint32_t begin = run.state_cursor;
    const std::uint32_t total = run.plan->state_tokens;
    // A chunk ends on the next capture frontier so the state there can be exported.
    std::uint32_t end =
        std::min({total, begin + prefill_chunk,
                  state.capture_frontiers.empty() ? total : state.capture_frontiers.front()});
    // The session outlives the state's batches when question images follow; prepare only while
    // a state batch remains.
    if (state.vision &&
        (!state.vision->runs.empty() || state.vision->next < state.vision->batches.size())) {
        state.vision->prepare<Variant>(
            run.prompt.state, end, leased_weights ? *leased_weights : *model.vision,
            encoder_work ? *encoder_work : workspace, state.timings, device);
    }
    const std::uint32_t width = end - begin;
    const std::span<const TokenId> ids(run.prompt.state.token_ids);
    SpanControl span = stage_decision_span(lane, ids.subspan(begin, width), begin, {});
    span.vision      = state.vision ? &*state.vision : nullptr;
    run_decision_span(span, [&](SpanBuffers& b) {
        if (observer == nullptr || !observer->every_position()) { return; }
        const std::vector<std::int32_t> windows(width, -1);
        std::vector<std::int32_t> positions(width);
        for (std::uint32_t i = 0; i < width; ++i) {
            positions[i] = static_cast<std::int32_t>(begin + i);
        }
        observe_span(b, windows, positions);
    });
    device.synchronize();
    if (state.vision) { (void)state.vision->finished(end); }
    run.state_cursor         = end;
    state.execution_frontier = end;
    state.ledger_frontier    = end;
    if (!state.capture_frontiers.empty() && end == state.capture_frontiers.front()) {
        state.captured.push_back(CapturedContinuation{
            .depth = end,
            .image = decision_state_image(lane, end, continuation_transfer, device.stream)});
        state.capture_frontiers.erase(state.capture_frontiers.begin());
    }
    return width;
}

template <class Variant>
void ProgramImpl<Variant>::decision_pass_unit(std::uint32_t lane, DecisionRun& run,
                                              const runtime::branch_pack::Pass& pass) {
    const runtime::decision::PassReadouts readouts =
        runtime::decision::pass_readouts(run.prompt, pass);
    SpanControl span =
        stage_decision_span(lane, readouts.ids, run.plan->state_tokens, readouts.segments);
    const std::vector<ImageRowRun> images = branch_image_runs(run, readouts.images);
    if (!images.empty()) {
        span.image_runs   = images;
        span.image_source = lanes[lane].vision->output;
    }
    const bool embedding              = run.plan->readout == runtime::BranchReadout::Embedding;
    const auto state                  = static_cast<std::int32_t>(run.plan->state_tokens);
    const auto query_count            = static_cast<std::int32_t>(readouts.query_columns.size());
    const auto key_count              = static_cast<std::int32_t>(readouts.key_columns.size());
    std::vector<std::int32_t> columns = readouts.query_columns;
    columns.insert(columns.end(), readouts.key_columns.begin(), readouts.key_columns.end());
    std::vector<std::int32_t> windows, positions, span_windows, span_positions;
    if (observer != nullptr) {
        for (const std::int32_t column : columns) {
            std::size_t s = 0;
            while (column >= readouts.segments[s].column + readouts.segments[s].length) { ++s; }
            windows.push_back(static_cast<std::int32_t>(pass.branches[s]));
            positions.push_back(state + column - readouts.segments[s].column);
        }
        if (observer->every_position()) {
            for (std::size_t s = 0; s < readouts.segments.size(); ++s) {
                for (std::int32_t i = 0; i < readouts.segments[s].length; ++i) {
                    span_windows.push_back(static_cast<std::int32_t>(pass.branches[s]));
                    span_positions.push_back(state + i);
                }
            }
        }
    }
    run_decision_span(span, [&](SpanBuffers& b) {
        if (!span_windows.empty()) { observe_span(b, span_windows, span_positions); }
        if (embedding) {
            project_embeddings(lane, run, b, columns, windows, positions);
            return;
        }
        const runtime::lora::DecisionHeadPlanes head = decision_head(lanes[lane].adapter);
        const DecisionHeadScratch scratch =
            allocate_decision_head(workspace, static_cast<std::int32_t>(prefill_chunk));
        const Tensor normed = normed_readouts(b.x, b, columns, scratch.columns, windows, positions);
        Tensor queries      = scratch.queries.slice(1, 0, query_count);
        ops::pointer_head_project(normed.slice(1, 0, query_count), head.query_weight,
                                  head.query_bias, queries, device.stream);
        Tensor keys = scratch.keys.slice(1, 0, key_count);
        ops::pointer_head_project(normed.slice(1, query_count, key_count), head.key_weight,
                                  head.key_bias, keys, device.stream);
        score_options(queries, keys, readouts.questions, scratch.questions, scratch.probabilities,
                      run.plan->logit_scale);
    });
    device.synchronize();
    if (embedding) {
        store_embeddings(run, pass.branches);
        return;
    }
    runtime::decision::store_pass_probabilities(
        pass, readouts,
        std::span<const float>(static_cast<const float*>(decision_host->data()),
                               static_cast<std::size_t>(key_count)),
        run.outcome);
}

template <class Variant>
std::uint32_t ProgramImpl<Variant>::decision_long_unit(std::uint32_t lane, DecisionRun& run) {
    const runtime::decision::DecisionPlan& plan = *run.plan;
    const std::uint32_t index                   = plan.long_branches[run.next_long];
    const DecisionBranch& branch                = run.prompt.branches[index];
    const std::uint32_t state                   = plan.state_tokens;
    void* saved                                 = checkpoint_host[lane].data();
    if (run.next_long == 0 && run.long_cursor == 0) {
        // The target rings at the state, which the branch overwrites. The lane holds no turn
        // checkpoint, so its pinned buffer is free.
        (void)settled_checkpoint_host(lane);
        pieces_to_buffer(target_pieces(lane, state), saved, device.stream);
    }
    const std::uint32_t begin = run.long_cursor;
    const std::uint32_t width = std::min(plan.pass_columns, branch.length - begin);
    const std::uint32_t end   = begin + width;
    const bool final          = end == branch.length;
    const std::span<const TokenId> ids =
        std::span<const TokenId>(run.prompt.branch_tokens).subspan(branch.begin + begin, width);
    SpanControl span = stage_decision_span(lane, ids, state + begin, {});
    const std::vector<ImageRowRun> images =
        branch_image_runs(run, runtime::decision::chunk_image_runs(branch, begin, end));
    if (!images.empty()) {
        span.image_runs   = images;
        span.image_source = lanes[lane].vision->output;
    }
    const std::vector<std::int32_t> key_columns =
        runtime::decision::chunk_option_columns(branch, begin, end);
    const auto option_count = static_cast<std::int32_t>(branch.option_readouts.size());
    const auto key_count    = static_cast<std::int32_t>(key_columns.size());
    if (run.long_keys + key_columns.size() > static_cast<std::size_t>(option_count)) {
        throw std::logic_error("decision long branch projects more keys than it has options");
    }
    if (final && run.long_keys + key_columns.size() != static_cast<std::size_t>(option_count)) {
        throw std::logic_error("decision long branch did not project every option key");
    }
    const bool embedding = plan.readout == runtime::BranchReadout::Embedding;
    // The decide query (an item's pooling column) first when the branch ends in this chunk, then
    // this chunk's option keys.
    std::vector<std::int32_t> columns;
    if (final) { columns.push_back(static_cast<std::int32_t>(branch.length - 1U - begin)); }
    columns.insert(columns.end(), key_columns.begin(), key_columns.end());
    const auto queries_first = static_cast<std::int32_t>(final ? 1 : 0);
    std::vector<std::int32_t> windows, positions, span_windows, span_positions;
    if (observer != nullptr) {
        windows.assign(columns.size(), static_cast<std::int32_t>(index));
        for (const std::int32_t column : columns) {
            positions.push_back(static_cast<std::int32_t>(state + begin) + column);
        }
        if (observer->every_position()) {
            span_windows.assign(width, static_cast<std::int32_t>(index));
            for (std::uint32_t i = 0; i < width; ++i) {
                span_positions.push_back(static_cast<std::int32_t>(state + begin + i));
            }
        }
    }
    run_decision_span(span, [&](SpanBuffers& b) {
        if (!span_windows.empty()) { observe_span(b, span_windows, span_positions); }
        if (columns.empty()) { return; }
        if (embedding) {
            project_embeddings(lane, run, b, columns, windows, positions);
            return;
        }
        const runtime::lora::DecisionHeadPlanes head = decision_head(lanes[lane].adapter);
        const Tensor lane_keys =
            decision_keys.slice(2, static_cast<std::int32_t>(lane), 1)
                .view({kDecisionPointerDim, static_cast<std::int32_t>(kMaximumDecisionOptions)});
        const DecisionHeadScratch scratch =
            allocate_decision_head(workspace, static_cast<std::int32_t>(prefill_chunk));
        const Tensor normed = normed_readouts(b.x, b, columns, scratch.columns, windows, positions);
        if (key_count != 0) {
            Tensor keys = lane_keys.slice(1, static_cast<std::int32_t>(run.long_keys), key_count);
            ops::pointer_head_project(normed.slice(1, queries_first, key_count), head.key_weight,
                                      head.key_bias, keys, device.stream);
        }
        if (final) {
            Tensor queries = scratch.queries.slice(1, 0, 1);
            ops::pointer_head_project(normed.slice(1, 0, 1), head.query_weight, head.query_bias,
                                      queries, device.stream);
            const std::array<std::int32_t, 3> question{0, 0, option_count};
            score_options(queries, lane_keys.slice(1, 0, option_count), question, scratch.questions,
                          scratch.probabilities, plan.logit_scale);
        }
    });
    if (final) { buffer_to_pieces(target_pieces(lane, state), saved, device.stream); }
    device.synchronize();
    run.long_keys += static_cast<std::uint32_t>(key_count);
    run.long_cursor = end;
    if (final) {
        if (embedding) {
            store_embeddings(run, std::span(&index, 1));
        } else {
            const auto* host = static_cast<const float*>(decision_host->data());
            run.outcome.probabilities[index].assign(host, host + option_count);
        }
        run.long_cursor = 0;
        run.long_keys   = 0;
        ++run.next_long;
    }
    return width;
}

// Encodes every distinct question image, in order, into consecutive rows of the lane's Vision
// output. The state's batches are done, so their rows are free.
template <class Variant>
void ProgramImpl<Variant>::encode_branch_images(std::uint32_t lane, DecisionRun& run) {
    LaneState& state = lanes[lane];
    if (!state.vision) { throw std::logic_error("decision question images have no Vision output"); }
    const auto started          = Clock::now();
    const std::size_t row_bytes = static_cast<std::size_t>(kD) * sizeof(std::uint16_t);
    std::uint32_t row           = 0;
    for (media::muse_glimmer::Item& item : run.prompt.branch_media.images) {
        const auto rows = static_cast<std::int32_t>(item.rows());
        Tensor features(static_cast<std::uint8_t*>(state.vision->output.data) + row * row_bytes,
                        DType::BF16, {kD, rows});
        VisionEncoder<Variant>::encode(leased_weights ? *leased_weights : *model.vision, item, 0,
                                       static_cast<int>(item.groups.size()),
                                       encoder_work ? *encoder_work : workspace, features,
                                       device.stream);
        run.branch_rows.push_back(row);
        row += static_cast<std::uint32_t>(rows);
        state.timings.encoded_vision_tokens += static_cast<std::uint32_t>(rows);
    }
    device.synchronize();
    for (media::muse_glimmer::Item& item : run.prompt.branch_media.images) {
        std::vector<std::uint8_t>().swap(item.patches);
    }
    state.timings.vision_seconds += std::chrono::duration<double>(Clock::now() - started).count();
}

// Whether a unit from the decision's cursor on still reads the lane's Vision output.
template <class Variant>
bool ProgramImpl<Variant>::decision_reads_images(const DecisionRun& run) const {
    return media_after(run.prompt.state, run.state_cursor) ||
           (run.prompt.branch_media.has_media() &&
            runtime::decision::images_after(run.prompt, *run.plan, run.next_pass, run.next_long));
}

template <class Variant>
std::vector<ImageRowRun>
ProgramImpl<Variant>::branch_image_runs(const DecisionRun& run,
                                        std::span<const runtime::decision::ImageRun> runs) const {
    std::vector<ImageRowRun> out;
    out.reserve(runs.size());
    for (const runtime::decision::ImageRun& image : runs) {
        out.push_back(ImageRowRun{
            .column = image.column,
            .row    = static_cast<std::int32_t>(run.branch_rows.at(image.item) + image.first),
            .count  = image.count});
    }
    return out;
}

template <class Variant>
DecisionOutcome ProgramImpl<Variant>::take_decision_lane(std::uint32_t lane) {
    require_lane(lane);
    LaneState& state = lanes[lane];
    if (state.lifecycle != Lifecycle::Prefilling || !state.decision || !state.decision->complete) {
        throw std::logic_error("lane holds no completed decision");
    }
    const std::uint32_t frontier = state.decision->plan->state_tokens;
    const bool retain            = state.decision->plan->retain_state;
    DecisionOutcome outcome      = std::move(state.decision->outcome);
    if (!retain) {
        clear_lane(lane);
        return outcome;
    }
    try {
        // Long-branch KV above the state is never read again.
        state.kv->trim_tokens(frontier);
        state.kv->cancel_unmapped_entitlement();
    } catch (...) {
        clear_lane(lane);
        throw;
    }
    state.execution_frontier = frontier;
    state.ledger_frontier    = frontier;
    state.vision.reset();
    state.decision.reset();
    state.decision_state = true;
    state.retained       = true;
    state.lifecycle      = Lifecycle::Complete;
    return outcome;
}

// ------------------------------------------------------------------ decision-state images

template <class Variant>
std::optional<std::string> ProgramImpl<Variant>::decision_state_alias(const DecisionPrompt& prompt,
                                                                      std::uint32_t depth) const {
    const std::uint32_t state = prompt.state_tokens();
    if (state == 0 || state > capacity || state != prompt.state.token_ids.size() || depth == 0 ||
        depth > state) {
        return std::nullopt;
    }
    try {
        return image::decision_state_alias(decision_key, prompt.state, depth);
    } catch (...) { return std::nullopt; }
}

// The lane's decision state prefix [0, depth): its global KV and the target rings, which must
// hold the state at `depth`.
template <class Variant>
cache::ContinuationImage ProgramImpl<Variant>::decision_state_image(std::uint32_t lane,
                                                                    std::uint32_t depth,
                                                                    PinnedTransferBuffer& transfer,
                                                                    cudaStream_t stream) const {
    const LaneState& state = lanes[lane];
    if (!state.kv || depth == 0 || depth > capacity || state.execution_frontier != depth ||
        state.ledger.size() < depth || state.adapter < 0) {
        throw std::logic_error("lane holds no exportable decision state prefix");
    }
    cache::ContinuationImage out;
    out.format_version    = image::kImageVersion;
    out.compatibility_key = decision_key;
    out.frontier_tokens   = depth;
    out.prefix_identity =
        image::encode_prefix(std::span<const TokenId>(state.ledger).first(depth), state.media);
    out.frontier_prefix_digest = image::sha256(out.prefix_identity);
    out.frontier_metadata      = image::encode_decision_state(image::DecisionStateMetadata{
             .state_tokens = depth, .adapter = adapter_fingerprint(state.adapter)});
    image::emit_paged(out.segments, export_paged_kv_logical(*state.kv, depth, transfer, stream));
    cache::Bytes rings(target_state_bytes(depth));
    pieces_to_bytes(target_pieces(lane, depth), rings, transfer, stream);
    out.segments.emplace(image::kLaneSegment, std::move(rings));
    return out;
}

template <class Variant>
cache::ContinuationImage
ProgramImpl<Variant>::export_decision_state_background(std::uint32_t lane) const {
    require_lane(lane);
    CUDA_CHECK(cudaStreamWaitEvent(export_stream.get(), events[lane].export_fence.get(), 0));
    const LaneState& state       = lanes[lane];
    const std::uint32_t frontier = state.execution_frontier;
    if (!state.retained || !state.decision_state || state.lifecycle != Lifecycle::Complete ||
        state.ledger.size() != frontier) {
        throw std::logic_error("lane holds no complete exportable decision state");
    }
    return decision_state_image(lane, frontier, export_transfer, export_stream.get());
}

template <class Variant>
std::uint32_t ProgramImpl<Variant>::preflight_decision_state_metadata(
    const cache::SessionCandidateDescriptor& candidate, const DecisionPrompt& prompt) const {
    const std::uint32_t state = prompt.state_tokens();
    if (candidate.status != cache::CacheLookupStatus::Hit ||
        candidate.image_format_version != image::kImageVersion ||
        candidate.compatibility_key != decision_key || state == 0 || state > capacity ||
        state != prompt.state.token_ids.size() || candidate.frontier_tokens == 0 ||
        candidate.frontier_tokens > state || candidate.boundary_tokens != 0 ||
        !candidate.boundary_prefix_digest.empty()) {
        return 0;
    }
    const auto depth = static_cast<std::uint32_t>(candidate.frontier_tokens);
    return image::sha256(image::decision_state_prefix(prompt.state, depth)) ==
                   candidate.frontier_prefix_digest
               ? depth
               : 0;
}

template <class Variant>
std::uint32_t
ProgramImpl<Variant>::preflight_decision_state(const cache::ContinuationImage& candidate,
                                               const DecisionPrompt& prompt, std::int32_t adapter,
                                               std::uint32_t* divergence) const {
    if (divergence != nullptr) { *divergence = 0; }
    const std::uint32_t state = prompt.state_tokens();
    if (candidate.format_version != image::kImageVersion ||
        candidate.compatibility_key != decision_key || state == 0 || state > capacity ||
        state != prompt.state.token_ids.size() || candidate.frontier_tokens == 0 ||
        candidate.frontier_tokens > state || candidate.boundary_tokens != 0 ||
        !candidate.boundary_prefix_digest.empty() || !candidate.boundary_metadata.empty() ||
        !model.lora || adapter < 0 ||
        static_cast<std::size_t>(adapter) >= model.lora->fingerprints.size()) {
        return 0;
    }
    const auto depth            = static_cast<std::uint32_t>(candidate.frontier_tokens);
    const cache::Bytes expected = image::decision_state_prefix(prompt.state, depth);
    const bool exact            = candidate.prefix_identity == expected;
    if (divergence != nullptr) {
        if (exact) {
            *divergence = depth;
        } else {
            image::MediaIdentity media;
            const std::vector<TokenId> ledger = image::decode_prefix(
                candidate.prefix_identity, static_cast<std::size_t>(capacity), media);
            *divergence = image::common_prefix(prompt.state.token_ids, ledger,
                                               image::media_identity(prompt.state), media);
        }
    }
    const image::DecisionStateMetadata metadata =
        image::decode_decision_state(candidate.frontier_metadata);
    if (!exact || metadata.state_tokens != depth ||
        metadata.adapter != adapter_fingerprint(adapter) ||
        candidate.frontier_prefix_digest != image::sha256(expected) ||
        !image::has_inventory(candidate,
                              image::segment_inventory(pool->plane_count(), false, false))) {
        return 0;
    }
    return depth;
}

template <class Variant>
std::shared_ptr<DecodedContinuation>
ProgramImpl<Variant>::decode_decision_state(const cache::ContinuationImage& candidate) const {
    if (candidate.compatibility_key != decision_key) {
        throw std::invalid_argument("continuation image is not a decision state");
    }
    const image::DecisionStateMetadata metadata =
        image::decode_decision_state(candidate.frontier_metadata);
    const std::uint32_t state = metadata.state_tokens;
    if (state > capacity) {
        throw std::invalid_argument("decision state image exceeds the context");
    }
    const auto found = candidate.segments.find(std::string(image::kLaneSegment));
    if (found == candidate.segments.end() || found->second.size() != target_state_bytes(state)) {
        throw std::invalid_argument("decision state lane segment is missing or missized");
    }
    auto out       = std::make_shared<DecodedContinuation>();
    out->global_kv = image::decode_paged(candidate.segments, *pool, state);
    out->lane      = found->second;
    return out;
}

template <class Variant>
ContinuationRestoreFailure ProgramImpl<Variant>::import_decision_state_lane(
    std::uint32_t lane, const cache::ContinuationImage& candidate,
    const DecodedContinuation& decoded, const DecisionPrompt& prompt, std::int32_t adapter,
    runtime::KvPageFootprint entitlement) {
    using Failure = ContinuationRestoreFailure;
    if (lane >= max_concurrency || running(lanes[lane]) || lanes[lane].retained || lanes[lane].kv) {
        return Failure::LaneUnavailable;
    }
    const std::uint32_t depth = preflight_decision_state(candidate, prompt, adapter, nullptr);
    if (depth == 0) { return Failure::VerifyDepthMismatch; }
    if (decoded.global_kv.valid_tokens != depth || decoded.checkpoint ||
        decoded.lane.size() != target_state_bytes(depth) || lora_residency.slot_of(adapter) < 0) {
        return Failure::MetadataMismatch;
    }
    // The decision's planned entitlement, long-branch scratch included, as a cold admission
    // reserves.
    const std::uint32_t pages = std::max(pages_for_tokens(depth), entitlement.text_pages);
    if (!kv_reservation_fits(pages, 0)) { return Failure::KvReservationExhausted; }
    LaneState& lane_state = lanes[lane];
    try {
        order_after_checkpoint(lane);
        lane_state.checkpoint = {};
        lane_state.kv.emplace(pool->reserve(pages));
        import_paged_kv_logical(*lane_state.kv, decoded.global_kv, continuation_transfer,
                                device.stream);
        lane_state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
        bytes_to_pieces(target_pieces(lane, depth), decoded.lane, continuation_transfer,
                        device.stream);
        device.synchronize();
        // Exactly the lane take_decision_lane leaves for a decision state of `depth` tokens.
        lane_state.ledger.assign(prompt.state.token_ids.begin(),
                                 prompt.state.token_ids.begin() + depth);
        lane_state.media =
            decision_detail::prefix_media(image::media_identity(prompt.state), depth);
        lane_state.decision_partition = prompt.cache_key;
        lane_state.execution_frontier = depth;
        lane_state.ledger_frontier    = depth;
        lane_state.prompt.reset();
        lane_state.adapter        = adapter;
        lane_state.pending        = PendingKind::None;
        lane_state.timings        = {};
        lane_state.reusable       = false;
        lane_state.decision_state = true;
        lane_state.retained       = true;
        lane_state.lifecycle      = Lifecycle::Complete;
        return Failure::None;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(lane);
        return Failure::DecodeFailed;
    }
}

} // namespace ninfer::targets::muse_glimmer::detail
