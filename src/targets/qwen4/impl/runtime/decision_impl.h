#pragma once

// System One decisions on the Qwen4 family Program (program.h). A decision is a prefill-only lane:
// its state prefills in ordinary spans, its short branches run as packed passes whose segmented
// QSA, GDN, convolution and PLE forms read the lane's resident state without writing it, and a
// branch longer than a pass runs chunk by chunk through ordinary spans over the state saved to the
// lane's pinned host buffer, which restores it afterwards. The pointer head scores every question
// from the final mixer's output gated_residual_read(residual, final_mixer). An embedding runs the
// same units with its items as branches; the embedding head reads the final mixer's output at
// each item's pooling token, and the lane retains nothing. Neither ever samples, runs the draft
// layer, captures a turn checkpoint or replays a CUDA Graph: every unit is an eager span
// (decision_span), and its lane is Prefilling, never in a decode batch. Included at the end of
// program.h.

#include "targets/qwen4/impl/runtime/program.h"

#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/pointer_head.h"
#include "ninfer/ops/scatter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen4::detail {

namespace decision_detail {

static_assert(sizeof(runtime::branch_pack::Segment) == 2 * sizeof(std::int32_t),
              "a packed segment is the (first, length) column of an I32 [2, S] table");

inline void upload_i32(std::span<const std::int32_t> host, const Tensor& device,
                       cudaStream_t stream) {
    if (device.dtype != DType::I32 || device.data == nullptr ||
        device.bytes() != host.size_bytes()) {
        throw std::logic_error("decision index upload does not match its device view");
    }
    CUDA_CHECK(cudaMemcpyAsync(device.data, host.data(), device.bytes(), cudaMemcpyHostToDevice,
                               stream));
}

// State chunks from `cursor`: each ends at the chunk width, the state end or the next capture
// frontier. A Vision chunk may end earlier at an item boundary; this counts the nominal chunks.
inline std::uint64_t state_units(std::uint32_t state, std::uint32_t cursor, std::uint32_t chunk,
                                 std::span<const std::uint32_t> captures) noexcept {
    std::uint64_t units = 0;
    while (cursor < state) {
        std::uint32_t end = cursor + std::min(chunk, state - cursor);
        for (const std::uint32_t capture : captures) {
            if (capture > cursor) {
                end = std::min(end, capture);
                break;
            }
        }
        cursor = end;
        ++units;
    }
    return units;
}

} // namespace decision_detail

// ------------------------------------------------------------------------------------ planning

template <class Variant>
RequestBasePlan<Variant>
ProgramImpl<Variant>::plan_decision_base(const DecisionPrompt& prompt,
                                         const runtime::ResolvedDecisionOptions& options) {
    const bool embedding = options.readout == runtime::BranchReadout::Embedding;
    if (!model.lora ||
        (embedding ? !model.lora->embedding_head.present() : decision_keys.data == nullptr)) {
        throw std::invalid_argument(embedding ? "embeddings need an embedding adapter pool"
                                              : "System One decisions need a decision adapter pool");
    }
    const auto& lora   = *model.lora;
    const auto adapter = static_cast<std::size_t>(options.adapter);
    if (options.adapter < 0 || adapter >= lora.kinds.size() ||
        lora.kinds[adapter] != (embedding ? LoraAdapterKind::Embedding : LoraAdapterKind::Decision)) {
        throw std::invalid_argument("the selected adapter does not serve this readout");
    }
    double temperature = 0.0;
    if (embedding) {
        if (lora.embedding_dims.size() != lora.kinds.size() || options.embedding_dimensions == 0 ||
            options.embedding_dimensions > static_cast<std::uint32_t>(lora.embedding_dims[adapter])) {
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
    if (prompt.state.token_types.size() != state || prompt.state.positions.size() != 3ULL * state ||
        prompt.state.has_media() != !prompt.state.patches.empty()) {
        throw std::invalid_argument("decision state metadata or media payload is incomplete");
    }
    if (std::ranges::any_of(prompt.state.vision_items, [](const qwen_vl::VisionItem& item) {
            return item.modality != qwen_vl::PromptModality::Image;
        })) {
        throw std::invalid_argument("decisions support image media only");
    }
    runtime::decision::validate_layout(prompt, options.readout);
    for (const auto* tokens : {&prompt.state.token_ids, &prompt.branch_tokens}) {
        for (const TokenId id : *tokens) {
            if (id < 0 || id >= Text::token_domain) {
                throw std::invalid_argument(
                    "decision prompt contains a token outside the token domain");
            }
        }
    }

    const std::uint32_t pass_columns = std::min(prefill_chunk, capacity);
    // An embedding pass reads out every item it packs, so its items are capped at the head
    // scratch's readout columns.
    auto plan = std::make_shared<runtime::decision::DecisionPlan>(
        embedding ? runtime::decision::plan_decision(
                        prompt, pass_columns,
                        static_cast<std::uint32_t>(embedding_readouts(pass_columns)))
                  : runtime::decision::plan_decision(prompt, pass_columns));
    if (runtime::decision::decision_context_tokens(prompt) > capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "decision state and its longest branch exceed Engine context capacity");
    }
    if (embedding) {
        // An embedding retains nothing: its lane clears once its last item is read out.
        plan->readout              = runtime::BranchReadout::Embedding;
        plan->embedding_dimensions = options.embedding_dimensions;
    } else {
        plan->logit_scale  = runtime::decision::pointer_logit_scale(
            Variant::DecisionConfig::pointer_dim, temperature);
        plan->retain_state = options.allow_prefix_reuse;
    }

    auto base                            = std::make_unique<RequestBasePlanImpl<Variant>>();
    base->summary.prompt_tokens          = plan->input_tokens;
    base->summary.effective_limit_reason = FinishReason::None;
    base->summary.transient_alignment    = 1;
    base->summary.transient_bytes        = 0;
    if (prompt.state.has_media()) {
        plan_vision(*base, prompt.state);
        if (static_cast<std::uint32_t>(base->vision_control->items.back().scatter_indices.back()) >=
            state) {
            throw std::invalid_argument("decision image consumer spans are invalid");
        }
        base->summary.transient_alignment = 256;
        base->summary.transient_bytes     = encoder_work ? 0U : base->vision_output_bytes;
    }
    const DecisionBranchMedia& media = prompt.branch_media;
    if (media.has_media()) {
        // Every distinct question image is encoded once, after the state, into one store that the
        // request transient (or the lease's output) holds until its last branch unit.
        if (!inputs.features.vision) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        if (media.positions.size() != 3 * prompt.branch_tokens.size() ||
            media.store.token_types.size() != media.store.token_ids.size() ||
            std::ranges::any_of(media.store.vision_items, [](const qwen_vl::VisionItem& item) {
                return item.modality != qwen_vl::PromptModality::Image;
            })) {
            throw std::invalid_argument("decision question images are incomplete");
        }
        auto control =
            std::make_shared<qwen_vl::VisionControl>(qwen_vl::build_vision_control(media.store));
        const std::size_t scratch = encoder_work ? encoder_work->capacity() : workspace.capacity();
        for (const auto& item : control->items) {
            if (VisionEncoderOf<Variant>::workspace_bytes(item) > scratch) {
                throw std::invalid_argument(
                    "decision image exceeds the Program workspace envelope");
            }
        }
        for (const DecisionBranch& branch : prompt.branches) {
            for (const DecisionBranchImage& image : branch.images) {
                if (image.item >= control->items.size() ||
                    control->items[image.item].merged_count != image.count) {
                    throw std::invalid_argument("decision question image span names no item");
                }
            }
        }
        base->branch_vision_bytes =
            VisionEncoderOf<Variant>::output_transient_bytes(media.store.token_ids.size());
        if (encoder_work && base->branch_vision_bytes > lease_layout.output.bytes) {
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                               "decision question images exceed the Vision output envelope");
        }
        base->branch_vision_control       = std::move(control);
        base->summary.transient_alignment = 256;
        base->summary.transient_bytes =
            encoder_work ? 0U : std::max(base->vision_output_bytes, base->branch_vision_bytes);
    }
    // The state plus the scratch its longest long branch writes above it.
    base->kv_page_entitlement = pages_for_tokens(state + plan->scratch_extent);
    base->kv_page_ceiling     = base->kv_page_entitlement;
    base->summary.admission   = runtime::AdmissionResources{
          .active_lanes = 1, .main_kv_pages = base->kv_page_entitlement, .backend_kv_pages = 0};
    base->summary.service_work_quanta =
        decision_detail::state_units(state, 0, plan->pass_columns, {}) +
        media.store.vision_items.size() + plan->branch_units;
    base->adapter  = options.adapter;
    base->reusable = options.allow_prefix_reuse && !embedding;
    base->decision = std::move(plan);
    return BasePlan(std::move(base));
}

// A retained decision state of the same adapter and prompt-cache partition continues: its lane
// state exists only at its own frontier, so that frontier must be a prefix of this state the
// request's cache mode lets it reuse.
template <class Variant>
RequestPlan<Variant>
ProgramImpl<Variant>::plan_decision_for_lane(std::uint32_t lane, const DecisionPrompt& prompt,
                                             const BasePlan& base_plan,
                                             std::span<const std::uint32_t> capture_depths) {
    require_lane(lane);
    if (running(lanes[lane])) {
        throw std::logic_error("cannot plan a request while the lane is active");
    }
    if (base_plan.impl_ == nullptr || !base_plan.impl_->decision) {
        throw std::logic_error("request base plan is not a decision");
    }
    const RequestBasePlanImpl<Variant>& base     = *base_plan.impl_;
    const runtime::decision::DecisionPlan& plan_ = *base.decision;
    if (prompt.state.token_ids.size() + prompt.branch_tokens.size() != plan_.input_tokens ||
        prompt.state_tokens() != plan_.state_tokens) {
        throw std::invalid_argument("decision base plan does not describe the prompt");
    }
    auto plan                   = std::make_unique<RequestPlanImpl<Variant>>();
    plan->summary               = base.summary;
    plan->kv_page_entitlement   = base.kv_page_entitlement;
    plan->kv_page_ceiling       = base.kv_page_ceiling;
    plan->reusable              = base.reusable;
    plan->adapter               = base.adapter;
    plan->decision              = base.decision;
    plan->branch_vision_control = base.branch_vision_control;

    const LaneState& state       = lanes[lane];
    const std::uint32_t frontier = state.execution_frontier;
    if (base.reusable && state.retained && state.decision_state && state.kv &&
        state.adapter == base.adapter && state.decision_partition == prompt.cache_key &&
        frontier != 0 && frontier <= plan_.state_tokens &&
        qwen_vl::prefix_matches(prompt.state, state.ledger, state.identity, frontier) &&
        (frontier != plan_.state_tokens || state.rope_delta == prompt.state.rope_delta) &&
        runtime::decision::l1_continues(prompt, frontier)) {
        plan->reuse      = PrefixReusePath::AppendAtFrontier;
        plan->reuse_base = frontier;
    }
    // A Vision lease of the KV tail needs a lane that holds none of it.
    const auto encodes_state_image = [&] {
        return base.vision_control &&
               std::ranges::any_of(base.vision_control->items, [&](const auto& item) {
                   return static_cast<std::uint32_t>(item.scatter_indices.back()) >=
                          plan->reuse_base;
               });
    };
    if (encoder_work && state.kv && state.kv->tail_page_count() != 0 &&
        (base.branch_vision_control || encodes_state_image())) {
        plan->reuse      = PrefixReusePath::FullReset;
        plan->reuse_base = 0;
    }
    plan->summary.reusable_prompt_tokens = plan->reuse_base;
    plan->capture_frontiers =
        runtime::decision::capture_frontiers(prompt, capture_depths, plan->reuse_base);
    plan->summary.transient_alignment = 1;
    plan->summary.transient_bytes     = 0;
    std::size_t transient             = 0;
    if (base.vision_control) {
        qwen_vl::VisionPrefillPlan vision;
        vision.control = base.vision_control;
        for (std::size_t index = 0; index < vision.control->items.size(); ++index) {
            const auto& item  = vision.control->items[index];
            const auto first  = static_cast<std::uint32_t>(item.scatter_indices.front());
            const auto end    = static_cast<std::uint32_t>(item.scatter_indices.back()) + 1U;
            if (end <= plan->reuse_base) { continue; }
            vision.uses.push_back(
                qwen_vl::VisionUseSpan{first, end, static_cast<std::uint32_t>(index)});
        }
        if (!vision.uses.empty()) {
            transient    = base.vision_output_bytes;
            plan->vision = std::move(vision);
        }
    }
    std::size_t branch_images = 0;
    if (base.branch_vision_control) {
        branch_images = base.branch_vision_control->items.size();
        transient     = std::max(transient, base.branch_vision_bytes);
    }
    if (plan->vision || base.branch_vision_control) {
        plan->summary.transient_alignment = 256;
        plan->summary.transient_bytes     = encoder_work ? 0U : transient;
        plan->summary.kv_tail_pages       = encoder_work ? tail.tail_pages() : 0U;
    }
    plan->summary.admission.main_kv_pages =
        plan->kv_page_entitlement + plan->summary.kv_tail_pages;
    plan->summary.service_work_quanta =
        decision_detail::state_units(plan_.state_tokens, plan->reuse_base, plan_.pass_columns,
                                     plan->capture_frontiers) +
        (plan->vision ? plan->vision->uses.size() : 0U) + branch_images + plan_.branch_units;
    return Plan(std::move(plan));
}

// ------------------------------------------------------------------------------- execution

template <class Variant>
runtime::PrefillStepResult
ProgramImpl<Variant>::start_decision_lane(std::uint32_t lane, DecisionPrompt&& prompt,
                                          Plan&& plan_in, runtime::TransientRegion transient) {
    require_lane(lane);
    if (plan_in.impl_ == nullptr || !plan_in.impl_->decision) {
        throw std::invalid_argument("request plan is not a decision");
    }
    RequestPlanImpl<Variant>& plan = *plan_in.impl_;
    LaneState& state               = lanes[lane];
    if (running(state)) { throw std::logic_error("a decision requires a free request lane"); }
    const std::shared_ptr<const runtime::decision::DecisionPlan> decision_plan = plan.decision;
    if (prompt.state.token_ids.size() + prompt.branch_tokens.size() !=
            decision_plan->input_tokens ||
        prompt.state_tokens() != decision_plan->state_tokens) {
        throw std::invalid_argument("request plan does not describe the decision");
    }
    const std::uint32_t state_tokens = decision_plan->state_tokens;
    const std::uint32_t base         = plan.reuse_base;
    if (plan.reuse != PrefixReusePath::FullReset &&
        (plan.reuse != PrefixReusePath::AppendAtFrontier || !state.retained ||
         !state.decision_state || state.adapter != plan.adapter ||
         state.execution_frontier != base || !state.kv)) {
        throw std::logic_error("planned resident decision state is no longer reusable");
    }
    try {
        // A turn-checkpoint capture of an earlier generation may still read the lane's slots and
        // write its pinned buffer, which a long branch reuses.
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint.get(), 0));
        state.capture_pending = false;
        state.checkpoint      = {};
        if (plan.reuse == PrefixReusePath::FullReset) {
            state.kv.reset();
            state.kv.emplace(kv->pool().reserve(plan.kv_page_entitlement));
            state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
            reset_lane_state(lane);
        } else {
            state.kv->trim_tokens(base);
            state.kv->set_page_entitlement(
                std::max(state.kv->mapped_page_count(), plan.kv_page_entitlement));
        }
        state.retained           = false;
        state.decision_state     = false;
        state.decision_partition = prompt.cache_key;
        if (plan.adapter >= 0) { (void)lora_residency.slot_of(plan.adapter); } // resident
        state.adapter            = plan.adapter;
        state.mtp_frontier       = 0; // the draft layer never runs on a decision lane
        LaneVision& vision       = lane_vision[lane];
        vision.reset();
        const bool branch_vision = bool(plan.branch_vision_control);
        if (plan.vision || branch_vision) {
            vision.transient = transient;
            if (encoder_work) {
                // The lease takes the KV pool's tail before the lane maps its state pages.
                vision.lease = std::make_unique<runtime::VisionLease>(
                    kv->pool(), *model.pinned_vision, lease_layout.weights.bind(tail.alias()),
                    device.stream);
                const DeviceSpan out = lease_layout.output.bind(tail.alias());
                vision.transient     = {static_cast<std::byte*>(out.data), out.bytes, 256};
            }
        }
        state.kv->materialize_tokens(state_tokens + decision_plan->scratch_extent, device.stream);
        state.ledger             = prompt.state.token_ids;
        state.identity.assign(prompt.state);
        state.rope_delta         = prompt.state.rope_delta;
        state.execution_frontier = base;
        state.ledger_frontier    = base;
        state.timings            = {};
        state.kv_page_ceiling    = plan.kv_page_ceiling;
        state.pending            = PendingKind::None;
        state.prompt_tokens      = state_tokens;
        state.reuse              = plan.reuse;
        state.reuse_base         = base;
        state.reusable           = false;
        state.capture_frontiers.clear();
        state.captured.clear();
        state.prompt.reset();

        if (!plan.vision) { prompt.state.release_media_payload(); }
        const std::uint32_t media_payloads = (plan.vision ? 1U : 0U) + (branch_vision ? 1U : 0U);
        DecisionRun& run = decisions[lane].emplace(DecisionRun{
            .prompt                      = std::move(prompt),
            .plan                        = decision_plan,
            .media_payloads              = media_payloads,
            .host_input_consumed_pending = media_payloads == 0,
            .reused_state_tokens         = base,
            .state_cursor                = base,
            .capture_frontiers           = std::move(plan.capture_frontiers),
        });
        if (branch_vision) {
            const qwen_vl::PromptData& store = run.prompt.branch_media.store;
            if (vision.transient.data == nullptr ||
                vision.transient.size <
                    VisionEncoderOf<Variant>::output_transient_bytes(store.token_ids.size())) {
                throw std::logic_error("decision question images have no output region");
            }
            run.branch_vision = plan.branch_vision_control;
            run.branch_store =
                Tensor(vision.transient.data, DType::BF16,
                       {Text::hidden, static_cast<std::int32_t>(store.token_ids.size())});
            run.branch_rows.reserve(store.vision_items.size());
            for (const qwen_vl::VisionItem& item : store.vision_items) {
                run.branch_rows.push_back(static_cast<std::uint32_t>(item.token_spans.front().begin));
            }
            run.branch_timers.reserve(store.vision_items.size());
        }
        if (plan.vision) {
            vision.plan    = std::move(plan.vision);
            vision.session = std::make_unique<VisionSessionOf<Variant>>(
                device, leased_weights ? *leased_weights : *model.vision,
                encoder_work ? *encoder_work : workspace, run.prompt.state, *vision.plan,
                vision.transient);
        }
        (decision_plan->readout == runtime::BranchReadout::Embedding ? run.outcome.embeddings
                                                                      : run.outcome.probabilities)
            .resize(run.prompt.branches.size());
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
    if (state.lifecycle != Lifecycle::Prefilling || !decisions[lane] || decisions[lane]->complete) {
        throw std::logic_error("decision step requires a decision in progress");
    }
    DecisionRun& decision                         = *decisions[lane];
    const runtime::decision::DecisionPlan& plan   = *decision.plan;
    LaneVision& vision                            = lane_vision[lane];
    const auto started                            = Clock::now();
    bool host_input_consumed = std::exchange(decision.host_input_consumed_pending, false);
    std::uint32_t processed  = 0;
    double* seconds          = &decision.outcome.branch_seconds;
    if (decision.state_cursor < plan.state_tokens) {
        processed = decision_state_unit(lane, decision, host_input_consumed);
        seconds   = &decision.outcome.state_seconds;
    } else if (decision.branch_vision && decision.next_image < decision.branch_vision->items.size()) {
        decision_image_unit(decision);
        if (decision.next_image == decision.branch_vision->items.size()) {
            decision.prompt.branch_media.store.release_media_payload();
            host_input_consumed = --decision.media_payloads == 0;
        }
    } else if (decision.next_pass < plan.passes.size()) {
        const runtime::branch_pack::Pass& pass = plan.passes[decision.next_pass];
        decision_pass_unit(lane, decision, pass);
        processed = pass.columns;
        ++decision.next_pass;
        ++decision.outcome.branch_passes;
    } else if (decision.next_long < plan.long_branches.size()) {
        processed = decision_long_unit(lane, decision);
        ++decision.outcome.long_branch_chunks;
    }
    *seconds += std::chrono::duration<double>(Clock::now() - started).count();
    // The lease lasts while a state image is still to be read or a branch unit still reads the
    // question-image store it holds.
    if (vision.lease &&
        (!vision.plan || decision.state_cursor >= vision.plan->uses.back().end) &&
        (!decision.branch_vision ||
         (decision.next_image == decision.branch_vision->items.size() &&
          !runtime::decision::images_after(decision.prompt, plan, decision.next_pass,
                                           decision.next_long)))) {
        vision.lease.reset(); // the tail returns to the KV pool
    }
    decision.complete = decision.state_cursor == plan.state_tokens &&
                        decision.next_pass == plan.passes.size() &&
                        decision.next_long == plan.long_branches.size();
    if (decision.complete) {
        for (const CudaEventTimer& timer : decision.branch_timers) {
            decision.outcome.vision_seconds += timer.elapsed_ms() / 1000.0;
        }
        decision.branch_timers.clear();
    }
    return runtime::PrefillStepResult{
        .summary =
            runtime::BeginSummary{.prompt_tokens        = plan.input_tokens,
                                  .reused_prompt_tokens = decision.reused_state_tokens,
                                  .prefix_reuse_path    = decision.reused_state_tokens != 0
                                                              ? PrefixReusePath::AppendAtFrontier
                                                              : PrefixReusePath::FullReset},
        .processed_prompt_tokens = processed,
        .complete                = decision.complete,
        .host_input_consumed     = host_input_consumed,
        .holding_kv_tail         = vision.lease != nullptr};
}

// One state chunk: it ends on the next capture frontier, whose decision-state image it then
// exports, and a Vision chunk at most at one item's run.
template <class Variant>
std::uint32_t ProgramImpl<Variant>::decision_state_unit(std::uint32_t lane, DecisionRun& decision,
                                                        bool& host_input_consumed) {
    const runtime::decision::DecisionPlan& plan = *decision.plan;
    LaneState& state                            = lanes[lane];
    LaneVision& vision                          = lane_vision[lane];
    const qwen_vl::PromptData& prompt           = decision.prompt.state;
    const std::uint32_t begin                   = decision.state_cursor;
    std::uint32_t end = begin + std::min(plan.pass_columns, plan.state_tokens - begin);
    if (!decision.capture_frontiers.empty()) {
        end = std::min(end, decision.capture_frontiers.front());
    }
    qwen_vl::VisionChunk chunk;
    if (vision.session) {
        chunk = vision.session->prepare_chunk(begin, end - begin);
        end   = begin + static_cast<std::uint32_t>(chunk.length);
    }
    if (end <= begin) { throw std::logic_error("decision state chunk made no progress"); }
    const std::uint32_t width = end - begin;
    std::vector<std::int32_t> rope(3U * width);
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
        const std::span<const std::int32_t> positions =
            prompt.position_axis(static_cast<int>(axis)).subspan(begin, width);
        std::copy(positions.begin(), positions.end(), rope.begin() + axis * width);
    }
    if (observer != nullptr && observer->every_position()) {
        observed_windows.assign(width, -1);
        observed_positions.resize(width);
        std::iota(observed_positions.begin(), observed_positions.end(),
                  static_cast<std::int32_t>(begin));
    }
    decision_span(lane, std::span<const TokenId>(prompt.token_ids).subspan(begin, width), begin,
                  rope, chunk, {}, {}, {});
    device.synchronize();
    decision.state_cursor    = end;
    state.execution_frontier = end;
    state.ledger_frontier    = end;
    if (vision.session && vision.session->release_consumed_media_payload()) {
        host_input_consumed = --decision.media_payloads == 0;
    }
    if (!decision.capture_frontiers.empty() && decision.capture_frontiers.front() == end) {
        state.captured.push_back(CapturedContinuation{
            .depth = end,
            .image = decision_state_image(lane, end, qwen_vl::decision_state_rope_delta(prompt, end),
                                          continuation_transfer, device.stream)});
        decision.capture_frontiers.erase(decision.capture_frontiers.begin());
    }
    if (end == plan.state_tokens && vision.session) {
        decision.outcome.vision_seconds += vision.session->elapsed_seconds();
        vision.session.reset();
        vision.plan.reset();
    }
    return width;
}

template <class Variant>
void ProgramImpl<Variant>::decision_image_unit(DecisionRun& decision) {
    const qwen_vl::VisionControl& control  = *decision.branch_vision;
    const qwen_vl::PromptData& store       = decision.prompt.branch_media.store;
    const std::size_t index                = decision.next_image;
    const qwen_vl::VisionItemControl& item = control.items[index];
    constexpr std::size_t patch_dim        = qwen_vl::VisionBackboneConfig::patch_dim;
    const std::size_t patch_offset         = item.patch_begin * patch_dim;
    const std::size_t patch_count          = item.patch_count * patch_dim;
    if (patch_offset > store.patches.size() || patch_count > store.patches.size() - patch_offset) {
        throw std::invalid_argument("decision question image patches exceed their payload");
    }
    Tensor output =
        decision.branch_store.slice(1, static_cast<std::int32_t>(decision.branch_rows[index]),
                                    static_cast<std::int32_t>(item.merged_count));
    WorkspaceArena& scratch = encoder_work ? *encoder_work : workspace;
    scratch.reset();
    const VisionEncoderOf<Variant> encoder(device, leased_weights ? *leased_weights : *model.vision);
    decision.branch_timers.emplace_back(device);
    decision.branch_timers.back().start();
    encoder.encode(
        qwen_vl::VisionItemView{
            std::span<const float>(store.patches).subspan(patch_offset, patch_count), &item},
        output, scratch);
    decision.branch_timers.back().record_stop();
    device.synchronize();
    scratch.reset();
    ++decision.next_image;
}

// One packed pass over the resident state [0, state): its branches' columns, their MRoPE
// positions (the branch tape's, or the text positions after the state), and its readouts.
template <class Variant>
void ProgramImpl<Variant>::decision_pass_unit(std::uint32_t lane, DecisionRun& decision,
                                              const runtime::branch_pack::Pass& pass) {
    const runtime::decision::DecisionPlan& plan = *decision.plan;
    const DecisionPrompt& prompt                = decision.prompt;
    const runtime::decision::PassReadouts readouts =
        runtime::decision::pass_readouts(prompt, pass);
    const auto columns = static_cast<std::uint32_t>(readouts.ids.size());
    if (columns != pass.columns || readouts.segments.empty()) {
        throw std::logic_error("decision pass readouts do not describe the pass");
    }
    const std::vector<std::int32_t>& tape = prompt.branch_media.positions;
    const std::size_t tape_tokens         = prompt.branch_tokens.size();
    const std::int32_t origin = static_cast<std::int32_t>(plan.state_tokens) + lanes[lane].rope_delta;
    std::vector<std::int32_t> rope(3U * columns);
    std::uint32_t column = 0;
    for (const std::uint32_t index : pass.branches) {
        const DecisionBranch& branch = prompt.branches[index];
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            for (std::uint32_t j = 0; j < branch.length; ++j) {
                rope[axis * columns + column + j] =
                    tape.empty() ? origin + static_cast<std::int32_t>(j)
                                 : tape[axis * tape_tokens + branch.begin + j];
            }
        }
        column += branch.length;
    }
    if (observer != nullptr && observer->every_position()) {
        observed_windows.clear();
        observed_positions.clear();
        for (const std::uint32_t index : pass.branches) {
            for (std::uint32_t j = 0; j < prompt.branches[index].length; ++j) {
                observed_windows.push_back(static_cast<std::int32_t>(index));
                observed_positions.push_back(static_cast<std::int32_t>(plan.state_tokens + j));
            }
        }
    }
    std::vector<std::pair<Tensor, std::int32_t>> runs;
    runs.reserve(readouts.images.size());
    for (const runtime::decision::ImageRun& run : readouts.images) {
        runs.emplace_back(decision.branch_store.slice(
                              1, static_cast<std::int32_t>(decision.branch_rows[run.item] + run.first),
                              run.count),
                          run.column);
    }

    if (plan.readout == runtime::BranchReadout::Embedding) {
        decision_span(lane, readouts.ids, plan.state_tokens, rope, {}, runs, readouts.segments,
                      [&](const SpanBuffers<Text>& span, WorkspaceArena& hc_work) {
                          store_embeddings(lane, decision, span, hc_work, pass.branches,
                                           readouts.query_columns);
                      });
        return;
    }
    const runtime::lora::DecisionHeadPlanes head_planes = model.lora->decision_head.slot(
        lora_residency.slot_of(lanes[lane].adapter), model.lora->slots);
    const auto query_count = static_cast<std::int32_t>(readouts.query_columns.size());
    const auto key_count   = static_cast<std::int32_t>(readouts.key_columns.size());
    decision_span(
        lane, readouts.ids, plan.state_tokens, rope, {}, runs, readouts.segments,
        [&](const SpanBuffers<Text>& span, WorkspaceArena& hc_work) {
            auto head = DecisionHeadBuffers<Text, Variant::DecisionConfig::pointer_dim>::alloc(
                workspace, static_cast<std::int32_t>(prefill_chunk));
            Tensor queries = head.queries.slice(1, 0, query_count);
            project_readouts(span, hc_work, head.columns, head.residual, head.hidden,
                             readouts.query_columns, head_planes.query_weight,
                             head_planes.query_bias, queries);
            Tensor keys = head.keys.slice(1, 0, key_count);
            project_readouts(span, hc_work, head.columns, head.residual, head.hidden,
                             readouts.key_columns, head_planes.key_weight, head_planes.key_bias,
                             keys);
            const Tensor table = head.questions.slice(1, 0, query_count);
            decision_detail::upload_i32(readouts.questions, table, device.stream);
            Tensor probabilities = head.probabilities.slice(0, 0, key_count);
            ops::pointer_head_score(queries, keys, table, plan.logit_scale, probabilities,
                                    device.stream);
            CUDA_CHECK(cudaMemcpyAsync(decision_host.data(), probabilities.data,
                                       probabilities.bytes(), cudaMemcpyDeviceToHost,
                                       device.stream));
        });
    device.synchronize();
    runtime::decision::store_pass_probabilities(
        pass, readouts,
        std::span<const float>(static_cast<const float*>(decision_host.data()),
                               static_cast<std::size_t>(key_count)),
        decision.outcome);
}

// One chunk of a long branch through ordinary spans at positions state + [begin, end). Before
// the first long branch the lane state at the state end is saved to the lane's pinned host
// buffer; each long branch ends by restoring it, so the next one and the retained state continue
// from exactly the state. Its KV lands above the state as scratch nothing reads afterwards.
template <class Variant>
std::uint32_t ProgramImpl<Variant>::decision_long_unit(std::uint32_t lane, DecisionRun& decision) {
    const runtime::decision::DecisionPlan& plan = *decision.plan;
    const DecisionPrompt& prompt                = decision.prompt;
    const std::uint32_t index                   = plan.long_branches[decision.next_long];
    const DecisionBranch& branch                = prompt.branches[index];
    if (decision.long_cursor == 0) {
        if (!decision.state_saved) {
            pieces_to_buffer(lane_pieces(lane), checkpoint_host[lane].data(), device.stream);
            decision.state_saved = true;
        }
        decision.long_keys = 0;
    }
    const std::uint32_t begin = decision.long_cursor;
    const std::uint32_t width = std::min(plan.pass_columns, branch.length - begin);
    const std::uint32_t end   = begin + width;
    const bool final          = end == branch.length;

    const std::vector<std::int32_t>& tape = prompt.branch_media.positions;
    const std::size_t tape_tokens         = prompt.branch_tokens.size();
    const std::int32_t origin = static_cast<std::int32_t>(plan.state_tokens) + lanes[lane].rope_delta;
    std::vector<std::int32_t> rope(3U * width);
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
        for (std::uint32_t j = 0; j < width; ++j) {
            rope[axis * width + j] = tape.empty()
                                         ? origin + static_cast<std::int32_t>(begin + j)
                                         : tape[axis * tape_tokens + branch.begin + begin + j];
        }
    }
    if (observer != nullptr && observer->every_position()) {
        observed_windows.assign(width, static_cast<std::int32_t>(index));
        observed_positions.resize(width);
        std::iota(observed_positions.begin(), observed_positions.end(),
                  static_cast<std::int32_t>(plan.state_tokens + begin));
    }
    std::vector<std::pair<Tensor, std::int32_t>> runs;
    for (const runtime::decision::ImageRun& run :
         runtime::decision::chunk_image_runs(branch, begin, end)) {
        runs.emplace_back(decision.branch_store.slice(
                              1, static_cast<std::int32_t>(decision.branch_rows[run.item] + run.first),
                              run.count),
                          run.column);
    }
    const std::vector<std::int32_t> key_columns =
        runtime::decision::chunk_option_columns(branch, begin, end);
    const auto key_first = static_cast<std::int32_t>(decision.long_keys);
    decision.long_keys += static_cast<std::uint32_t>(key_columns.size());
    const auto options = static_cast<std::int32_t>(branch.option_readouts.size());
    if (final && decision.long_keys != branch.option_readouts.size()) {
        throw std::logic_error("decision long branch did not project every option key");
    }
    const bool embedding = plan.readout == runtime::BranchReadout::Embedding;
    SpanReadout readout;
    if (embedding) {
        if (final) {
            readout = [&](const SpanBuffers<Text>& span, WorkspaceArena& hc_work) {
                const std::array<std::int32_t, 1> last{static_cast<std::int32_t>(width - 1U)};
                store_embeddings(lane, decision, span, hc_work, std::span(&index, 1), last);
            };
        }
    } else if (!key_columns.empty() || final) {
        readout = [&](const SpanBuffers<Text>& span, WorkspaceArena& hc_work) {
            const runtime::lora::DecisionHeadPlanes head_planes = model.lora->decision_head.slot(
                lora_residency.slot_of(lanes[lane].adapter), model.lora->slots);
            auto head = DecisionHeadBuffers<Text, Variant::DecisionConfig::pointer_dim>::alloc(
                workspace, static_cast<std::int32_t>(prefill_chunk));
            const Tensor lane_keys =
                decision_keys.slice(2, static_cast<std::int32_t>(lane), 1)
                    .view({Variant::DecisionConfig::pointer_dim,
                           static_cast<std::int32_t>(kMaximumDecisionOptions)});
            if (!key_columns.empty()) {
                Tensor keys = lane_keys.slice(1, key_first,
                                              static_cast<std::int32_t>(key_columns.size()));
                project_readouts(span, hc_work, head.columns, head.residual, head.hidden,
                                 key_columns, head_planes.key_weight, head_planes.key_bias, keys);
            }
            if (!final) { return; }
            Tensor query = head.queries.slice(1, 0, 1);
            const std::array<std::int32_t, 1> last{static_cast<std::int32_t>(width - 1U)};
            project_readouts(span, hc_work, head.columns, head.residual, head.hidden, last,
                             head_planes.query_weight, head_planes.query_bias, query);
            const Tensor table = head.questions.slice(1, 0, 1);
            const std::array<std::int32_t, 3> question{0, 0, options};
            decision_detail::upload_i32(question, table, device.stream);
            Tensor probabilities = head.probabilities.slice(0, 0, options);
            ops::pointer_head_score(query, lane_keys.slice(1, 0, options), table, plan.logit_scale,
                                    probabilities, device.stream);
            CUDA_CHECK(cudaMemcpyAsync(decision_host.data(), probabilities.data,
                                       probabilities.bytes(), cudaMemcpyDeviceToHost,
                                       device.stream));
        };
    }
    decision_span(lane,
                  std::span<const TokenId>(prompt.branch_tokens).subspan(branch.begin + begin, width),
                  plan.state_tokens + begin, rope, {}, runs, {}, readout);
    if (final) {
        buffer_to_pieces(lane_pieces(lane), checkpoint_host[lane].data(), device.stream);
    }
    device.synchronize();
    if (final) {
        if (!embedding) {
            const auto* host = static_cast<const float*>(decision_host.data());
            decision.outcome.probabilities[index].assign(host, host + options);
        }
        decision.long_cursor = 0;
        decision.long_keys   = 0;
        ++decision.next_long;
    } else {
        decision.long_cursor = end;
    }
    return width;
}

// One eager decision span of the lane at positions [begin, begin + W) with MRoPE `rope`: every
// layer, then `readout` over its residual. It never samples, runs the draft layer or captures a
// graph. With `segments` it is a packed pass: segment s continues the lane's resident state of
// `begin` positions on its own, through the segmented Ops, and writes no lane state or KV.
template <class Variant>
void ProgramImpl<Variant>::decision_span(
    std::uint32_t lane, std::span<const TokenId> ids, std::uint32_t begin,
    std::span<const std::int32_t> rope, const qwen_vl::VisionChunk& chunk,
    std::span<const std::pair<Tensor, std::int32_t>> image_runs,
    std::span<const runtime::branch_pack::Segment> segments, const SpanReadout& readout) {
    const auto width = static_cast<std::int32_t>(ids.size());
    if (width <= 0 || width > static_cast<std::int32_t>(prefill_chunk)) {
        throw std::logic_error("Qwen4 decision span width is outside the planned chunk");
    }
    stage_io(lane, ids, begin, rope);
    SpanControl c = prefill_control(lane, width, begin);
    workspace.reset();
    std::tie(c.visual, c.visual_columns) = visual_scatter(chunk, begin, width);
    c.visual_runs                        = image_runs;
    if (!segments.empty()) {
        const auto count  = static_cast<std::int32_t>(segments.size());
        c.branch_segments = workspace.alloc(DType::I32, {2, count});
        decision_detail::upload_i32(
            std::span<const std::int32_t>(reinterpret_cast<const std::int32_t*>(segments.data()),
                                          2U * segments.size()),
            c.branch_segments, device.stream);
        c.branch_prefix = static_cast<std::int32_t>(begin);
        std::int32_t longest = 0;
        for (const runtime::branch_pack::Segment& segment : segments) {
            longest = std::max(longest, segment.length);
        }
        c.max_context = static_cast<std::int32_t>(begin) + longest;
    }
    SpanBuffers<Text> span = SpanBuffers<Text>::alloc(workspace, width);
    WorkspaceArena hc_work(workspace.alloc_bytes(std::max<std::size_t>(stages.hc, 1)));
    run_layers(c, span, hc_work);
    if (observer != nullptr && observer->every_position()) {
        if (observed_windows.size() != static_cast<std::size_t>(width) ||
            observed_positions.size() != static_cast<std::size_t>(width)) {
            throw std::logic_error("Qwen4 decision observation does not describe the span");
        }
        for (std::int32_t first = 0; first < width; first += kReadoutBlock) {
            const std::int32_t n = std::min(kReadoutBlock, width - first);
            auto scope           = workspace.scope();
            Tensor hidden        = workspace.alloc(DType::BF16, {Text::hidden, n}, 256);
            Tensor no_weights;
            ops::gated_residual_read(span.residual.slice(1, first, n), model.final_mixer, kEps,
                                     hidden, no_weights, hc_work, hc_sync, device.stream);
            observer->decision_hidden(
                std::span<const std::int32_t>(observed_windows).subspan(first, n),
                std::span<const std::int32_t>(observed_positions).subspan(first, n), hidden);
        }
        observed_windows.clear();
        observed_positions.clear();
    }
    if (readout) {
        auto scope = workspace.scope();
        readout(span, hc_work);
    }
}

// Reads the final mixer at span columns `columns` and projects them through one head projection
// into `out` (FP32 [rows, columns]), kReadoutBlock columns at a time: the column indices land in
// `column_storage`, each block's residual and final-mixer hidden in `residual_block` and
// `hidden_block`.
template <class Variant>
void ProgramImpl<Variant>::project_readouts(const SpanBuffers<Text>& span, WorkspaceArena& hc_work,
                                            const Tensor& column_storage,
                                            const Tensor& residual_block,
                                            const Tensor& hidden_block,
                                            std::span<const std::int32_t> columns,
                                            const Tensor& weight, const Tensor& bias, Tensor& out) {
    cudaStream_t s   = device.stream;
    const auto count = static_cast<std::int32_t>(columns.size());
    if (count == 0) { return; }
    const Tensor indices = column_storage.slice(0, 0, count);
    decision_detail::upload_i32(columns, indices, s);
    for (std::int32_t first = 0; first < count; first += kReadoutBlock) {
        const std::int32_t n = std::min(kReadoutBlock, count - first);
        Tensor residual      = residual_block.slice(1, 0, n);
        ops::gather_bf16_columns(span.residual, indices.slice(0, first, n), residual, s);
        Tensor hidden = hidden_block.slice(1, 0, n);
        Tensor no_weights;
        ops::gated_residual_read(residual, model.final_mixer, kEps, hidden, no_weights, hc_work,
                                 hc_sync, s);
        Tensor projected = out.slice(1, first, n);
        ops::pointer_head_project(hidden, weight, bias, projected, s);
    }
}

template <class Variant>
void ProgramImpl<Variant>::store_embeddings(std::uint32_t lane, DecisionRun& decision,
                                            const SpanBuffers<Text>& span, WorkspaceArena& hc_work,
                                            std::span<const std::uint32_t> branches,
                                            std::span<const std::int32_t> columns) {
    const runtime::decision::DecisionPlan& plan = *decision.plan;
    const auto dimensions = static_cast<std::int32_t>(plan.embedding_dimensions);
    const auto count      = static_cast<std::int32_t>(columns.size());
    const std::int32_t readouts = embedding_readouts(std::min(prefill_chunk, capacity));
    if (columns.size() != branches.size() || count == 0 || count > readouts) {
        throw std::logic_error("embedding readouts exceed the pass head scratch");
    }
    const runtime::lora::EmbeddingHeadPlanes planes = model.lora->embedding_head.slot(
        lora_residency.slot_of(lanes[lane].adapter), model.lora->slots, dimensions);
    auto head = EmbeddingHeadBuffers<Text>::alloc(workspace, readouts,
                                                  model.lora->embedding_head.max_dim());
    Tensor vectors(head.vectors.data, DType::FP32, {dimensions, count});
    project_readouts(span, hc_work, head.columns, head.residual, head.hidden, columns,
                     planes.weight, planes.bias, vectors);
    CUDA_CHECK(cudaMemcpyAsync(embedding_host.data(), vectors.data, vectors.bytes(),
                               cudaMemcpyDeviceToHost, device.stream));
    device.synchronize();
    const auto* host  = static_cast<const float*>(embedding_host.data());
    const auto stride = static_cast<std::size_t>(dimensions);
    for (std::size_t i = 0; i < branches.size(); ++i) {
        decision.outcome.embeddings[branches[i]].assign(host + i * stride, host + (i + 1) * stride);
    }
}

template <class Variant>
DecisionOutcome ProgramImpl<Variant>::take_decision_lane(std::uint32_t lane) {
    require_lane(lane);
    LaneState& state = lanes[lane];
    if (state.lifecycle != Lifecycle::Prefilling || !decisions[lane] || !decisions[lane]->complete) {
        throw std::logic_error("lane holds no completed decision");
    }
    const std::uint32_t state_tokens = decisions[lane]->plan->state_tokens;
    const bool retain                = decisions[lane]->plan->retain_state;
    DecisionOutcome outcome          = std::move(decisions[lane]->outcome);
    if (!retain) {
        clear_lane(lane);
        state.lifecycle = Lifecycle::Complete;
        return outcome;
    }
    try {
        // Long-branch scratch above the state is never interpreted again; the lane keeps
        // [0, state) as a retained decision state.
        state.kv->trim_tokens(state_tokens);
        state.kv->cancel_unmapped_entitlement();
    } catch (...) {
        clear_lane(lane);
        state.lifecycle = Lifecycle::Complete;
        throw;
    }
    lane_vision[lane].reset();
    decisions[lane].reset();
    state.execution_frontier = state_tokens;
    state.ledger_frontier    = state_tokens;
    state.retained           = true;
    state.decision_state     = true;
    state.lifecycle          = Lifecycle::Complete;
    return outcome;
}

// ---------------------------------------------------------------------- decision-state images
//
// Image kind `decision_state` (continuation_image.h). A decision state prefix [0, d) is exactly
// the main KV [0, d) and the lane state at d: take_decision_lane leaves that for d = the state in
// the lane's slots, and a state chunk ending on a capture frontier leaves it there for an interior
// breakpoint d. A decision continuing it reads nothing else. The image is published under the
// alias of its exact prefix and serves only a decision whose state begins with that prefix, under
// the same adapter; the decision prefills the rest of its state.

template <class Variant>
std::optional<std::string>
ProgramImpl<Variant>::decision_state_alias(const DecisionPrompt& prompt, std::uint32_t depth) const {
    const std::uint32_t state = prompt.state_tokens();
    if (state == 0 || state > capacity || state != prompt.state.token_ids.size() || depth == 0 ||
        depth > state) {
        return std::nullopt;
    }
    try {
        return qwen_vl::decision_state_alias(image::kCodec, image::kDecisionStateAliasDomain,
                                             decision_key, prompt.state, depth);
    } catch (...) { return std::nullopt; }
}

// The lane's decision state prefix [0, depth): its KV and its lane state, which must be the state
// at `depth`, with `rope_delta` the prefix's decision_state_rope_delta.
template <class Variant>
cache::ContinuationImage ProgramImpl<Variant>::decision_state_image(std::uint32_t lane,
                                                                    std::uint32_t depth,
                                                                    std::int32_t rope_delta,
                                                                    PinnedTransferBuffer& transfer,
                                                                    cudaStream_t stream) const {
    const LaneState& state = lanes[lane];
    if (!state.kv || depth == 0 || depth > capacity || state.ledger.size() < depth ||
        state.identity.size() < depth || !model.lora || state.adapter < 0 ||
        static_cast<std::size_t>(state.adapter) >= model.lora->fingerprints.size()) {
        throw std::logic_error("lane holds no exportable decision state prefix");
    }
    cache::ContinuationImage out;
    out.format_version    = image::kImageVersion;
    out.compatibility_key = decision_key;
    out.frontier_tokens   = depth;
    out.prefix_identity =
        qwen_vl::decision_state_prefix(image::kCodec, state.ledger, state.identity, depth);
    out.frontier_prefix_digest = qwen_vl::decision_state_digest(out.prefix_identity, rope_delta);
    out.frontier_metadata      = qwen_vl::encode_decision_state(
        image::kCodec, image::kDecisionStateKind,
        qwen_vl::DecisionStateMetadata{
                 .state_tokens = depth,
                 .rope_delta   = rope_delta,
                 .adapter      = model.lora->fingerprints[static_cast<std::size_t>(state.adapter)]});
    image::kCodec.emit_paged(out.segments, image::kTextKvSegment,
                             export_paged_kv_logical(*state.kv, depth, transfer, stream));
    cache::Bytes lane_bytes(lane_state_bytes);
    pieces_to_bytes(lane_pieces(lane), lane_bytes, transfer, stream);
    out.segments.emplace(std::string(image::kDecisionLaneSegment), std::move(lane_bytes));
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
        decisions[lane] || !state.kv || frontier == 0 || state.ledger.size() != frontier ||
        state.identity.size() != frontier) {
        throw std::logic_error("lane holds no complete exportable decision state");
    }
    // Published right after the decision that left it, so the retained state is that whole state.
    return decision_state_image(lane, frontier, state.rope_delta, export_transfer,
                                export_stream.get());
}

template <class Variant>
std::uint32_t ProgramImpl<Variant>::preflight_decision_state_metadata(
    const cache::SessionCandidateDescriptor& candidate,
    const DecisionPrompt& prompt) const noexcept {
    try {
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
        return qwen_vl::decision_state_digest(
                   qwen_vl::decision_state_prefix(image::kCodec, prompt.state, depth),
                   qwen_vl::decision_state_rope_delta(prompt.state, depth)) ==
                       candidate.frontier_prefix_digest
                   ? depth
                   : 0;
    } catch (...) { return 0; }
}

template <class Variant>
std::uint32_t
ProgramImpl<Variant>::preflight_decision_state(const cache::ContinuationImage& candidate,
                                               const DecisionPrompt& prompt, std::int32_t adapter,
                                               std::uint32_t* divergence_tokens) const noexcept {
    if (divergence_tokens != nullptr) { *divergence_tokens = 0; }
    try {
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
        const cache::Bytes expected = qwen_vl::decision_state_prefix(image::kCodec, prompt.state, depth);
        const bool exact            = candidate.prefix_identity == expected;
        if (divergence_tokens != nullptr) {
            if (exact) {
                *divergence_tokens = depth;
            } else {
                const qwen_vl::PrefixData prefix =
                    qwen_vl::decode_prefix(image::kCodec, candidate.prefix_identity, depth);
                const std::span<const TokenId> row(prompt.state.token_ids);
                const auto agreed = std::mismatch(prefix.ledger.begin(), prefix.ledger.end(),
                                                  row.begin(), row.end());
                *divergence_tokens =
                    static_cast<std::uint32_t>(agreed.first - prefix.ledger.begin());
            }
        }
        const qwen_vl::DecisionStateMetadata metadata = qwen_vl::decode_decision_state(
            image::kCodec, image::kDecisionStateKind, candidate.frontier_metadata);
        if (!exact || metadata.state_tokens != depth ||
            metadata.rope_delta != qwen_vl::decision_state_rope_delta(prompt.state, depth) ||
            metadata.adapter != model.lora->fingerprints[static_cast<std::size_t>(adapter)] ||
            candidate.frontier_prefix_digest !=
                qwen_vl::decision_state_digest(expected, metadata.rope_delta) ||
            !image::has_inventory(candidate,
                                  image::decision_state_inventory(kv->pool().plane_count()))) {
            return 0;
        }
        return depth;
    } catch (...) { return 0; }
}

template <class Variant>
std::shared_ptr<DecodedContinuation>
ProgramImpl<Variant>::decode_decision_state(const cache::ContinuationImage& candidate) const {
    // Startup-fixed geometry only, like decode_continuation(): no lane state and no CUDA call.
    if (candidate.compatibility_key != decision_key) {
        throw std::invalid_argument("continuation image is not a decision state");
    }
    const qwen_vl::DecisionStateMetadata metadata = qwen_vl::decode_decision_state(
        image::kCodec, image::kDecisionStateKind, candidate.frontier_metadata);
    if (metadata.state_tokens == 0 || metadata.state_tokens > capacity) {
        throw std::invalid_argument("decision state image exceeds the context");
    }
    auto out     = std::make_shared<DecodedContinuation>();
    out->text_kv = image::kCodec.decode_paged(candidate.segments, image::kTextKvSegment,
                                              kv->pool(), metadata.state_tokens);
    out->lane    = lane_segment(candidate, image::kDecisionLaneSegment);
    return out;
}

template <class Variant>
ContinuationRestoreFailure ProgramImpl<Variant>::import_decision_state_lane(
    std::uint32_t lane, const cache::ContinuationImage& candidate,
    const DecodedContinuation& decoded, const DecisionPrompt& prompt, std::int32_t adapter,
    runtime::KvPageFootprint entitlement) noexcept {
    using Failure = ContinuationRestoreFailure;
    if (lane >= max_concurrency || running(lanes[lane]) || lanes[lane].retained ||
        lanes[lane].kv || decisions[lane]) {
        return Failure::LaneUnavailable;
    }
    const std::uint32_t depth = preflight_decision_state(candidate, prompt, adapter, nullptr);
    if (depth == 0) { return Failure::VerifyDepthMismatch; }
    // The payload was decoded by decode_decision_state() for this exact image, bound to it by
    // content identity at the caller. Confirm its shape before a page is reserved.
    if (decoded.text_kv.valid_tokens != depth || decoded.lane.size() != lane_state_bytes ||
        decoded.checkpoint) {
        return Failure::MetadataMismatch;
    }
    try {
        if (lora_residency.slot_of(adapter) < 0) { return Failure::MetadataMismatch; }
    } catch (...) { return Failure::MetadataMismatch; }
    // The decision's planned entitlement, long-branch scratch included, as a cold admission
    // reserves.
    const std::uint32_t pages = std::max(pages_for_tokens(depth), entitlement.text_pages);
    if (!kv_reservation_fits(pages, 0)) { return Failure::KvReservationExhausted; }
    LaneState& state = lanes[lane];
    try {
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[lane].checkpoint.get(), 0));
        state.capture_pending = false;
        state.checkpoint      = {};
        state.kv.emplace(kv->pool().reserve(pages));
        import_paged_kv_logical(*state.kv, decoded.text_kv, continuation_transfer, device.stream);
        state.kv->bind_row(static_cast<std::int32_t>(lane), device.stream);
        bytes_to_pieces(lane_pieces(lane), decoded.lane, continuation_transfer, device.stream);
        device.synchronize();

        // Exactly the lane take_decision_lane leaves for a decision state of `depth` tokens.
        state.ledger.assign(prompt.state.token_ids.begin(), prompt.state.token_ids.begin() + depth);
        state.identity.assign(prompt.state);
        state.identity.truncate(depth);
        state.rope_delta         = prompt.state.rope_delta;
        state.execution_frontier = depth;
        state.ledger_frontier    = depth;
        state.mtp_frontier       = 0;
        state.adapter            = adapter;
        state.decision_partition = prompt.cache_key;
        state.prompt.reset();
        state.pending        = PendingKind::None;
        state.timings        = {};
        state.reusable       = false;
        state.retained       = true;
        state.decision_state = true;
        state.lifecycle      = Lifecycle::Complete;
        return Failure::None;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(lane);
        return Failure::DecodeFailed;
    }
}

} // namespace ninfer::targets::qwen4::detail
