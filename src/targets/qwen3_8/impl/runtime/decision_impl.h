#include "targets/qwen3_8/impl/runtime/instance.h"
#include "targets/qwen3_8/impl/runtime/program.h"

#include "targets/qwen3_8/impl/runtime/schedule.h"

#include "runtime/decision/prompt_cache.h"
#include "runtime/embedding/embedding.h"

#include "ninfer/ops/pointer_head.h"
#include "ninfer/ops/scatter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// System One decisions (decision.h) on the family Program. A decision is a prefill-only lane: its
// state prefills like a prompt, its short branches run as packed passes over the resident state,
// its long branches run chunk by chunk over a copy of the state's GDN slot, and the pointer head
// scores every question from final-norm readouts. It never samples, drafts or checkpoints a turn.
// Included once from instantiate.h after program_impl.h and request_plan_impl.h, whose private
// helpers (Clock, pages_for_tokens) it shares.

namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS {
namespace {

// State chunks from `reuse_base`: each ends at the chunk width, the state end, the next capture
// frontier (ascending `captures`) or before a second image, as advance_decision issues them.
std::uint64_t decision_state_units(std::uint32_t state, std::uint32_t reuse_base,
                                   std::uint32_t chunk, const qwen3_8::VisionControl* vision,
                                   std::span<const std::uint32_t> captures = {}) noexcept {
    std::uint64_t units = 0;
    while (reuse_base < state) {
        std::uint32_t end = reuse_base + std::min(chunk, state - reuse_base);
        for (const std::uint32_t capture : captures) {
            if (capture > reuse_base) {
                end = std::min(end, capture);
                break;
            }
        }
        bool active = false;
        if (vision != nullptr) {
            for (const auto& item : vision->items) {
                if (static_cast<std::uint32_t>(item.scatter_indices.back()) < reuse_base) {
                    continue;
                }
                const auto begin = static_cast<std::uint32_t>(item.scatter_indices.front());
                if (begin >= end) { break; }
                if (active) {
                    end = begin;
                    break;
                }
                active = true;
            }
        }
        reuse_base = end;
        ++units;
    }
    return units;
}

bool decision_state_matches(const SequenceState& sequence, const DecisionPrompt& prompt,
                            std::uint32_t frontier) {
    return frontier != 0 && frontier <= prompt.state_tokens() &&
           prefix_matches(prompt.state, sequence.ledger, sequence.prefix_identity, frontier) &&
           (frontier != prompt.state_tokens() || sequence.rope_delta == prompt.state.rope_delta);
}

void upload_i32(const std::vector<std::int32_t>& host, const Tensor& device, cudaStream_t stream) {
    if (device.dtype != DType::I32 || device.data == nullptr ||
        device.bytes() != host.size() * sizeof(std::int32_t)) {
        throw std::logic_error("decision index upload does not match its device view");
    }
    CUDA_CHECK(cudaMemcpyAsync(device.data, host.data(), device.bytes(), cudaMemcpyHostToDevice,
                               stream));
}

// One decision unit's head scratch, in the allocation order build_workspace_plan reserves as
// WorkspacePlan::decision_head.
struct DecisionHeadScratch {
    Tensor query_columns;
    Tensor key_columns;
    Tensor questions;
    Tensor query_hidden;
    Tensor key_hidden;
    Tensor queries;
    Tensor keys;
    Tensor probabilities;
};

DecisionHeadScratch allocate_decision_head(WorkspaceArena& work, std::int32_t chunk) {
    constexpr std::int32_t pointer = Variant::DecisionConfig::pointer_dim;
    const std::int32_t keys = std::max(chunk, static_cast<std::int32_t>(kMaximumDecisionOptions));
    DecisionHeadScratch out;
    out.query_columns = work.alloc(DType::I32, {1, chunk});
    out.key_columns   = work.alloc(DType::I32, {1, keys});
    out.questions     = work.alloc(DType::I32, {3, chunk});
    out.query_hidden  = work.alloc(DType::BF16, {TextConfig::hidden, chunk});
    out.key_hidden    = work.alloc(DType::BF16, {TextConfig::hidden, keys});
    out.queries       = work.alloc(DType::FP32, {pointer, chunk});
    out.keys          = work.alloc(DType::FP32, {pointer, keys});
    out.probabilities = work.alloc(DType::FP32, {1, keys});
    return out;
}

// One embedding pass's head scratch, in the allocation order build_workspace_plan reserves as
// WorkspacePlan::embedding_head: up to `readouts` columns at the pool's largest D.
struct EmbeddingHeadScratch {
    Tensor columns;
    Tensor hidden;
    Tensor vectors;
};

EmbeddingHeadScratch allocate_embedding_head(WorkspaceArena& work, std::int32_t readouts,
                                             std::int32_t dim) {
    EmbeddingHeadScratch out;
    out.columns = work.alloc(DType::I32, {1, readouts});
    out.hidden  = work.alloc(DType::BF16, {TextConfig::hidden, readouts});
    out.vectors = work.alloc(DType::FP32, {dim, readouts});
    return out;
}

// Gathers `columns` of prefill_hidden and projects them through one head projection.
void project_readouts(const Tensor& prefill_hidden, const std::vector<std::int32_t>& columns,
                      const Tensor& index_storage, const Tensor& hidden_storage,
                      const Tensor& weight, const Tensor& bias, Tensor& out, cudaStream_t stream) {
    const auto count = static_cast<std::int32_t>(columns.size());
    const Tensor indices = index_storage.slice(1, 0, count).view({count});
    upload_i32(columns, indices, stream);
    Tensor hidden = hidden_storage.slice(1, 0, count);
    ops::gather_bf16_columns(prefill_hidden, indices, hidden, stream);
    ops::pointer_head_project(hidden, weight, bias, out, stream);
}

} // namespace

schedule::PrefillContext ProgramImplCore::decision_prefill_context(SequenceState& sequence,
                                                                   const DecisionPlan& plan,
                                                                   std::uint32_t base,
                                                                   std::int32_t current_slot,
                                                                   bool state_unit) {
    // A decision lane holds no MTP or DFlash state, samples nothing and never captures a turn
    // checkpoint, so the card's checkpoint slot is only a second slot of the lane that differs
    // from the one it runs in. A long branch runs in the checkpoint slot and names the resident
    // state there, which a chunk without a capture frontier never writes.
    const std::int32_t resident = LinearStateSlots::current_state_slot(sequence.lane,
                                                                       max_concurrency);
    const std::int32_t checkpoint =
        LinearStateSlots::turn_checkpoint_state_slot(sequence.lane, max_concurrency);
    return schedule::PrefillContext{{device, model, work, decoder->linear_attention, nullptr, io,
                                     prefill_hidden, prefill_chunk, proposal_head},
                                    text_kv_view(sequence),
                                    qwen3_8::PagedKVCacheView(),
                                    decoder->text_kv,
                                    nullptr,
                                    nullptr,
                                    base,
                                    nullptr,
                                    &sequence.turn_checkpoint_hidden,
                                    current_slot,
                                    current_slot == checkpoint ? resident : checkpoint,
                                    0,
                                    nullptr,
                                    adapter_selection(sequence.adapter),
                                    plan.readout == runtime::BranchReadout::Embedding
                                        ? qwen3_8::TextPhase::Embedding
                                    : state_unit ? qwen3_8::TextPhase::DecisionState
                                                 : qwen3_8::TextPhase::Decision,
                                    sequence.rope_delta};
}

RequestBasePlan ProgramImplCore::plan_decision_base(const DecisionPrompt& prompt,
                                                    const runtime::ResolvedDecisionOptions& options) {
    if (!Variant::supports_decisions) {
        throw std::invalid_argument("this target does not serve System One decisions");
    }
    const bool embedding = options.readout == runtime::BranchReadout::Embedding;
    if (!model.lora ||
        (embedding ? !embedding_host : (decision_keys.data == nullptr || !decision_host))) {
        throw std::invalid_argument(embedding ? "embeddings need an embedding adapter pool"
                                              : "System One decisions need the LoRA adapter pool");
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
    if (prompt.state.token_types.size() != state || prompt.state.positions.size() != 3ULL * state ||
        prompt.state.has_media() != !prompt.state.patches.empty()) {
        throw std::invalid_argument("decision state metadata or media payload is incomplete");
    }
    if (prompt.state.has_media() && (!vision_enabled || (!model.vision && !leased_weights))) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (std::any_of(
            prompt.state.vision_items.begin(), prompt.state.vision_items.end(),
            [](const VisionItem& item) { return item.modality != PromptModality::Image; })) {
        throw std::invalid_argument("decisions support image media only");
    }
    runtime::decision::validate_layout(prompt, options.readout);
    for (const auto* tokens : {&prompt.state.token_ids, &prompt.branch_tokens}) {
        for (const TokenId id : *tokens) {
            if (id < 0 || id >= TextConfig::token_domain) {
                throw std::invalid_argument(
                    "decision prompt contains a token outside the token domain");
            }
        }
    }

    const std::uint32_t pass_columns = std::min(prefill_chunk, capacity);
    auto plan                        = std::make_shared<DecisionPlan>(
        embedding ? runtime::decision::plan_decision(
                        prompt, pass_columns,
                        std::min(pass_columns, runtime::embedding::kMaxReadoutsPerPass))
                  : runtime::decision::plan_decision(prompt, pass_columns));
    if (decision_context_tokens(prompt) > capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "decision state and its longest branch exceed Engine context capacity");
    }
    if (embedding) {
        plan->readout              = runtime::BranchReadout::Embedding;
        plan->embedding_dimensions = options.embedding_dimensions;
    } else {
        plan->logit_scale = runtime::decision::pointer_logit_scale(
            Variant::DecisionConfig::pointer_dim, temperature);
        plan->retain_state = options.allow_prefix_reuse;
    }

    auto base                            = std::make_unique<RequestBasePlanImpl>();
    base->summary.prompt_tokens          = plan->input_tokens;
    base->summary.effective_limit_reason = FinishReason::None;
    base->summary.transient_alignment    = 1;
    base->summary.transient_bytes        = 0;
    if (prompt.state.has_media()) {
        auto control =
            std::make_shared<qwen3_8::VisionControl>(qwen3_8::build_vision_control(prompt.state));
        std::uint32_t previous_end = 0;
        for (const auto& item : control->items) {
            if (item.scatter_indices.empty() || item.scatter_indices.front() < 0 ||
                static_cast<std::uint32_t>(item.scatter_indices.front()) < previous_end ||
                static_cast<std::uint32_t>(item.scatter_indices.back()) >= state) {
                throw std::invalid_argument("decision image consumer spans are invalid");
            }
            if (schedule::VisionContext::workspace_bytes(item) >
                (encoder_work ? encoder_work->capacity() : work.capacity())) {
                throw std::invalid_argument(
                    "decision image exceeds the Program workspace envelope");
            }
            previous_end = static_cast<std::uint32_t>(item.scatter_indices.back()) + 1;
            base->vision_transient_bytes =
                std::max(base->vision_transient_bytes,
                         schedule::VisionContext::output_transient_bytes(item.merged_count));
        }
        base->vision_control              = std::move(control);
        base->summary.transient_alignment = 256;
        base->summary.transient_bytes     = encoder_work ? 0 : base->vision_transient_bytes;
    }
    const DecisionBranchMedia& media = prompt.branch_media;
    if (media.has_media()) {
        // Every distinct question image is encoded once, after the state, into one store that
        // the request transient (or the leased KV tail) holds until its last branch unit.
        if (!vision_enabled || (!model.vision && !leased_weights)) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        if (media.positions.size() != 3 * prompt.branch_tokens.size() ||
            media.store.token_types.size() != media.store.token_ids.size() ||
            std::ranges::any_of(media.store.vision_items, [](const VisionItem& item) {
                return item.modality != PromptModality::Image;
            })) {
            throw std::invalid_argument("decision question images are incomplete");
        }
        auto control =
            std::make_shared<qwen3_8::VisionControl>(qwen3_8::build_vision_control(media.store));
        for (const auto& item : control->items) {
            if (schedule::VisionContext::workspace_bytes(item) >
                (encoder_work ? encoder_work->capacity() : work.capacity())) {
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
            schedule::VisionContext::output_transient_bytes(media.store.token_ids.size());
        if (encoder_work && base->branch_vision_bytes > lease_layout.output.bytes) {
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                               "decision question images exceed the Vision output envelope");
        }
        base->branch_vision_control       = std::move(control);
        base->summary.transient_alignment = 256;
        base->summary.transient_bytes =
            encoder_work ? 0 : std::max(base->vision_transient_bytes, base->branch_vision_bytes);
    }
    base->text_kv_page_entitlement       = pages_for_tokens(state + plan->scratch_extent);
    base->text_kv_page_ceiling           = base->text_kv_page_entitlement;
    base->summary.admission              = runtime::AdmissionResources{
                     .active_lanes     = 1,
                     .main_kv_pages    = base->text_kv_page_entitlement,
                     .backend_kv_pages = 0,
    };
    base->summary.service_work_quanta =
        decision_state_units(state, 0, plan->pass_columns, base->vision_control.get()) +
        media.store.vision_items.size() + plan->branch_units;
    base->adapter            = options.adapter;
    base->allow_prefix_reuse = options.allow_prefix_reuse && !embedding;
    base->decision           = std::move(plan);
    return RequestBasePlan(std::move(base));
}

RequestPlan ProgramImplCore::plan_decision_for_lane(std::uint32_t lane,
                                                    const DecisionPrompt& prompt,
                                                    const RequestBasePlan& base_plan,
                                                    std::span<const std::uint32_t> capture_depths) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    const RequestControl& request = requests[lane];
    const SequenceState& sequence = sequences[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("cannot plan a request while Program is active or pending");
    }
    if (base_plan.impl_ == nullptr || !base_plan.impl_->decision) {
        throw std::logic_error("request base plan is not a decision");
    }
    const RequestBasePlanImpl& base = *base_plan.impl_;
    const DecisionPlan& decision    = *base.decision;
    if (prompt.state.token_ids.size() + prompt.branch_tokens.size() != decision.input_tokens ||
        prompt.state_tokens() != decision.state_tokens) {
        throw std::invalid_argument("decision base plan does not describe the prompt");
    }

    auto plan                         = std::make_unique<RequestPlanImpl>();
    plan->summary                     = base.summary;
    plan->sampling                    = base.sampling;
    plan->text_kv_page_entitlement    = base.text_kv_page_entitlement;
    plan->backend_kv_page_entitlement = 0;
    plan->text_kv_page_ceiling        = base.text_kv_page_ceiling;
    plan->backend_kv_page_ceiling     = 0;
    plan->adapter                     = base.adapter;
    plan->decision                    = base.decision;
    // Only a retained decision state of the same adapter and prompt-cache partition continues: its
    // GDN state exists only at its own frontier, so that frontier must be a prefix of this state
    // the request's cache mode lets it reuse.
    if (base.allow_prefix_reuse && sequence.retained && sequence.decision_state &&
        sequence.adapter == base.adapter && sequence.text_kv_valid == sequence.execution_frontier &&
        sequence.decision_partition == prompt.cache_key &&
        decision_state_matches(sequence, prompt, sequence.execution_frontier) &&
        runtime::decision::l1_continues(prompt, sequence.execution_frontier)) {
        plan->reuse      = ReusePath::AppendAtFrontier;
        plan->reuse_base = sequence.execution_frontier;
    }
    // A lease of the KV tail needs a lane that holds none of it.
    if (sequence.kv && sequence.kv->text.tail_page_count() &&
        (base.branch_vision_control ||
         (base.vision_control &&
          std::any_of(base.vision_control->items.begin(), base.vision_control->items.end(),
                      [&](const auto& item) {
                          return static_cast<std::uint32_t>(item.scatter_indices.back()) >=
                                 plan->reuse_base;
                      })))) {
        plan->reuse      = ReusePath::FullReset;
        plan->reuse_base = 0;
    }
    plan->summary.reusable_prompt_tokens = plan->reuse_base;
    plan->summary.transient_alignment    = 1;
    plan->summary.transient_bytes        = 0;
    plan->capture_frontiers =
        runtime::decision::capture_frontiers(prompt, capture_depths, plan->reuse_base);
    if (base.vision_control) {
        VisionPrefillPlan vision;
        vision.control = base.vision_control;
        for (std::size_t index = 0; index < vision.control->items.size(); ++index) {
            const auto& item = vision.control->items[index];
            const auto begin = static_cast<std::uint32_t>(item.scatter_indices.front());
            const auto end   = static_cast<std::uint32_t>(item.scatter_indices.back()) + 1;
            if (end <= plan->reuse_base) { continue; }
            vision.uses.push_back(VisionUseSpan{begin, end, static_cast<std::uint32_t>(index)});
            plan->summary.transient_bytes =
                std::max(plan->summary.transient_bytes,
                         schedule::VisionContext::output_transient_bytes(item.merged_count));
        }
        if (!vision.uses.empty()) {
            if (encoder_work) { plan->summary.transient_bytes = 0; }
            plan->summary.transient_alignment = 256;
            plan->vision                      = std::move(vision);
        }
    }
    std::size_t branch_images = 0;
    if (base.branch_vision_control) {
        branch_images                     = base.branch_vision_control->items.size();
        plan->branch_vision_control       = base.branch_vision_control;
        plan->summary.transient_alignment = 256;
        plan->summary.transient_bytes =
            encoder_work ? 0 : std::max(plan->summary.transient_bytes, base.branch_vision_bytes);
    }
    plan->summary.service_work_quanta =
        decision_state_units(decision.state_tokens, plan->reuse_base, decision.pass_columns,
                             base.vision_control.get(), plan->capture_frontiers) +
        branch_images + decision.branch_units;
    plan->summary.kv_tail_pages =
        plan->vision.has_value() || plan->branch_vision_control ? tail.tail_pages() : 0;
    plan->summary.admission.main_kv_pages =
        plan->text_kv_page_entitlement + plan->summary.kv_tail_pages;
    return RequestPlan(std::move(plan));
}

runtime::PrefillStepResult
ProgramImplCore::start_decision_lane(std::uint32_t lane, DecisionPrompt&& prompt,
                                     RequestPlan&& plan, runtime::TransientRegion transient) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (plan.impl_ == nullptr || !plan.impl_->decision) {
        throw std::invalid_argument("request plan is not a decision");
    }
    RequestPlanImpl& request_plan                           = *plan.impl_;
    const std::shared_ptr<const DecisionPlan> decision_plan = request_plan.decision;
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("a decision requires a free request lane");
    }
    if (prompt.state.token_ids.size() + prompt.branch_tokens.size() !=
            decision_plan->input_tokens ||
        prompt.state_tokens() != decision_plan->state_tokens) {
        throw std::invalid_argument("request plan does not describe the decision");
    }
    const std::uint32_t state = decision_plan->state_tokens;
    const std::uint32_t base  = request_plan.reuse_base;
    if (request_plan.reuse != ReusePath::FullReset &&
        (request_plan.reuse != ReusePath::AppendAtFrontier || !sequence.retained ||
         !sequence.decision_state || sequence.adapter != request_plan.adapter ||
         sequence.execution_frontier != base || !sequence.kv || sequence.kv->backend ||
         sequence.text_kv_valid != base || !decision_state_matches(sequence, prompt, base))) {
        throw std::logic_error("planned resident decision state is no longer reusable");
    }

    request.lifecycle           = Lifecycle::Empty;
    sequence.adapter            = request_plan.adapter;
    sequence.retained           = false;
    sequence.decision_state     = false;
    sequence.decision_partition = prompt.cache_key;
    sequence.captured_continuations.clear();
    try {
        if (checkpoint_ring_capacity != 0) {
            discard_checkpoint_staging(sequence);
            sequence.checkpoint_ring.clear();
        }
        if (request_plan.reuse == ReusePath::FullReset) {
            sequence.kv.reset();
            ordered_reset(sequence);
            sequence.ledger.clear();
            reserve_sequence_kv(sequence, request_plan.text_kv_page_entitlement, 0);
        } else {
            trim_sequence_kv(sequence, base, 0);
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement, 0);
        }
        sequence.text_kv_valid = base;
        bind_sequence_kv(sequence);
        const bool branch_vision = bool(request_plan.branch_vision_control);
        if ((request_plan.vision || branch_vision) && encoder_work) {
            request.vision_lease = std::make_unique<runtime::VisionLease>(
                decoder->text_kv.pool(), *model.pinned_vision,
                lease_layout.weights.bind(tail.alias()), device.stream);
            auto out  = lease_layout.output.bind(tail.alias());
            transient = {static_cast<std::byte*>(out.data), out.bytes, 256};
        }
        materialize_sequence_kv(sequence, state + decision_plan->scratch_extent, 0);
        sequence.rope_delta = prompt.state.rope_delta;

        sequence.execution_frontier      = base;
        sequence.ledger_frontier         = base;
        sequence.mtp_kv_valid            = 0;
        sequence.dflash_context_frontier = 0;
        sequence.mtp_draft_count         = 0;
        sequence.tail_hidden_valid       = false;
        sequence.turn_checkpoint         = {};
        sequence.user_turn_anchor        = {};
        sequence.ledger                  = prompt.state.token_ids;
        sequence.prefix_identity.assign(prompt.state);
        request.timings                 = {};
        request.pending                 = {};
        request.text_kv_page_ceiling    = request_plan.text_kv_page_ceiling;
        request.backend_kv_page_ceiling = 0;

        const std::size_t questions = prompt.branches.size();
        if (!request_plan.vision) { prompt.state.release_media_payload(); }
        const std::uint32_t media_payloads =
            (request_plan.vision ? 1U : 0U) + (branch_vision ? 1U : 0U);
        request.decision.emplace(RequestControl::Decision{
            .prompt                      = std::move(prompt),
            .plan                        = decision_plan,
            .vision_plan                 = std::move(request_plan.vision),
            .host_input_consumed_pending = media_payloads == 0,
            .reused_state_tokens         = base,
            .state_cursor                = base,
            .capture_frontiers           = std::move(request_plan.capture_frontiers),
        });
        auto& staged = *request.decision;
        staged.media_payloads = media_payloads;
        if (branch_vision) {
            const PreparedPromptData& store = staged.prompt.branch_media.store;
            if (transient.data == nullptr ||
                transient.size <
                    schedule::VisionContext::output_transient_bytes(store.token_ids.size())) {
                throw std::logic_error("decision question images have no output region");
            }
            staged.branch_vision = request_plan.branch_vision_control;
            staged.branch_store =
                Tensor(transient.data, DType::BF16,
                       {TextConfig::hidden, static_cast<std::int32_t>(store.token_ids.size())});
            staged.branch_rows.reserve(store.vision_items.size());
            for (const VisionItem& item : store.vision_items) {
                staged.branch_rows.push_back(
                    static_cast<std::uint32_t>(item.token_spans.front().begin));
            }
            staged.branch_timers.reserve(store.vision_items.size());
        }
        if (staged.vision_plan) {
            staged.vision = std::make_unique<schedule::VisionPrefillSession>(
                device, leased_weights ? *leased_weights : *model.vision,
                encoder_work ? *encoder_work : work, staged.prompt.state, *staged.vision_plan,
                transient);
        }
        (decision_plan->readout == runtime::BranchReadout::Embedding
             ? request.decision->outcome.embeddings
             : request.decision->outcome.probabilities)
            .resize(questions);
        request.decision->outcome.reused_state_tokens = base;
        request.lifecycle                             = Lifecycle::Prefilling;
        return advance_decision(sequence, request);
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        throw;
    }
}

runtime::PrefillStepResult ProgramImplCore::advance_decision(SequenceState& sequence,
                                                            RequestControl& request) {
    if (request.lifecycle != Lifecycle::Prefilling || !request.decision ||
        request.decision->complete) {
        throw std::logic_error("decision step requires a decision in progress");
    }
    RequestControl::Decision& decision = *request.decision;
    const DecisionPlan& plan           = *decision.plan;
    const runtime::BeginSummary summary{
        .prompt_tokens        = plan.input_tokens,
        .reused_prompt_tokens = decision.reused_state_tokens,
        .prefix_reuse_path    = decision.reused_state_tokens != 0 ? ReusePath::AppendAtFrontier
                                                                  : ReusePath::FullReset,
    };
    const auto started = Clock::now();
    bool host_input_consumed = std::exchange(decision.host_input_consumed_pending, false);
    try {
        select_prefill_kv_rows(sequence);
        std::uint32_t processed = 0;
        if (decision.state_cursor < plan.state_tokens) {
            // A chunk ends on the next capture frontier so the state there can be exported.
            const std::uint32_t nominal =
                std::min({plan.pass_columns, plan.state_tokens - decision.state_cursor,
                          decision.capture_frontiers.empty()
                              ? plan.state_tokens
                              : decision.capture_frontiers.front() - decision.state_cursor});
            schedule::PrefillContext context = decision_prefill_context(
                sequence, plan, decision.state_cursor,
                LinearStateSlots::current_state_slot(sequence.lane, max_concurrency), true);
            mark_workspace_usage(workspace_plan.decision_pass);
            schedule::PrefillChunkResult result;
            if (decision.prompt.state.has_media()) {
                if (decision.vision && !encoder_work) {
                    mark_workspace_usage(workspace_plan.vision_encode);
                }
                result = schedule::prefill_multimodal_chunk(context, decision.prompt.state,
                                                            decision.vision.get(), nominal,
                                                            std::nullopt, false);
            } else {
                result = schedule::prefill_text_chunk(context, decision.prompt.state.token_ids,
                                                      nominal, std::nullopt, false);
            }
            if (result.processed_tokens == 0 || result.processed_tokens > nominal) {
                throw std::logic_error("decision state chunk made invalid progress");
            }
            if (decision.vision && decision.vision->release_consumed_media_payload()) {
                host_input_consumed = --decision.media_payloads == 0;
            }
            processed = result.processed_tokens;
            decision.state_cursor += processed;
            sequence.text_kv_valid = decision.state_cursor;
            if (!decision.capture_frontiers.empty() &&
                decision.state_cursor == decision.capture_frontiers.front()) {
                sequence.captured_continuations.push_back(CapturedContinuation{
                    .depth = decision.state_cursor,
                    .image = decision_state_image(sequence, decision.state_cursor,
                                                  image::decision_state_rope_delta(
                                                      decision.prompt.state, decision.state_cursor),
                                                  continuation_transfer, device.stream)});
                decision.capture_frontiers.erase(decision.capture_frontiers.begin());
            }
            if (decision.state_cursor == plan.state_tokens && decision.vision) {
                decision.outcome.vision_seconds = decision.vision->elapsed_seconds();
                decision.vision.reset();
                decision.vision_plan.reset();
            }
            decision.outcome.state_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
        } else if (decision.branch_vision &&
                   decision.next_image < decision.branch_vision->items.size()) {
            decision_image_unit(decision);
            if (decision.next_image == decision.branch_vision->items.size()) {
                decision.prompt.branch_media.store.release_media_payload();
                host_input_consumed = --decision.media_payloads == 0;
            }
            decision.outcome.branch_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
        } else if (decision.next_pass < plan.passes.size()) {
            const runtime::branch_pack::Pass& pass = plan.passes[decision.next_pass];
            decision_pass_unit(sequence, decision, pass);
            processed = pass.columns;
            ++decision.next_pass;
            ++decision.outcome.branch_passes;
            decision.outcome.branch_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
        } else if (decision.next_long < plan.long_branches.size()) {
            processed = decision_long_unit(sequence, decision);
            ++decision.outcome.long_branch_chunks;
            decision.outcome.branch_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
        }
        // The lease lasts while a state image is still to be read or a branch unit still reads
        // the question-image store it holds.
        if (request.vision_lease &&
            (!decision.vision_plan ||
             decision.state_cursor >= decision.vision_plan->uses.back().end) &&
            (!decision.branch_vision ||
             (decision.next_image == decision.branch_vision->items.size() &&
              !runtime::decision::images_after(decision.prompt, plan, decision.next_pass,
                                               decision.next_long)))) {
            request.vision_lease.reset();
        }
        decision.complete = decision.state_cursor == plan.state_tokens &&
                            decision.next_pass == plan.passes.size() &&
                            decision.next_long == plan.long_branches.size();
        if (decision.complete && !decision.branch_timers.empty()) {
            for (const CudaEventTimer& timer : decision.branch_timers) {
                decision.outcome.vision_seconds += timer.elapsed_ms() / 1000.0;
            }
            decision.branch_timers.clear();
        }
        return runtime::PrefillStepResult{.summary                 = summary,
                                          .processed_prompt_tokens = processed,
                                          .complete                = decision.complete,
                                          .host_input_consumed     = host_input_consumed,
                                          .holding_kv_tail         = bool(request.vision_lease)};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        throw;
    }
}

void ProgramImplCore::decision_pass_unit(SequenceState& sequence,
                                         RequestControl::Decision& decision,
                                         const runtime::branch_pack::Pass& pass) {
    const DecisionPlan& plan = *decision.plan;
    const runtime::decision::PassReadouts readouts =
        runtime::decision::pass_readouts(decision.prompt, pass);
    schedule::PrefillContext context = decision_prefill_context(
        sequence, plan, plan.state_tokens,
        LinearStateSlots::current_state_slot(sequence.lane, max_concurrency), false);
    mark_workspace_usage(workspace_plan.decision_pass);
    if (readouts.images.empty()) {
        schedule::decision_pass(context, readouts.ids, readouts.segments);
    } else {
        // A pass showing a question image takes every column's MRoPE position from the branch
        // tape and the image rows from the store.
        const std::vector<std::int32_t>& tape = decision.prompt.branch_media.positions;
        const std::size_t tape_tokens         = decision.prompt.branch_tokens.size();
        const std::size_t columns             = readouts.ids.size();
        std::vector<std::int32_t> rope(3 * columns);
        std::size_t column = 0;
        for (const std::uint32_t index : pass.branches) {
            const DecisionBranch& branch = decision.prompt.branches[index];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                std::copy_n(tape.begin() +
                                static_cast<std::ptrdiff_t>(axis * tape_tokens + branch.begin),
                            branch.length,
                            rope.begin() + static_cast<std::ptrdiff_t>(axis * columns + column));
            }
            column += branch.length;
        }
        const schedule::DecisionImages images{&decision.branch_store, decision.branch_rows,
                                              readouts.images};
        schedule::decision_pass(context, readouts.ids, readouts.segments, rope, &images);
    }

    if (plan.readout == runtime::BranchReadout::Embedding) {
        store_embeddings(sequence, decision, pass.branches, readouts.query_columns);
        return;
    }
    const runtime::lora::DecisionHeadPlanes head = model.lora->decision_head.slot(
        lora_residency_.slot_of(sequence.adapter), model.lora->slots);
    const auto chunk       = static_cast<std::int32_t>(std::min(prefill_chunk, capacity));
    const auto query_count = static_cast<std::int32_t>(readouts.query_columns.size());
    const auto key_count   = static_cast<std::int32_t>(readouts.key_columns.size());
    work.reset();
    mark_workspace_usage(workspace_plan.decision_head);
    const DecisionHeadScratch scratch = allocate_decision_head(work, chunk);
    Tensor queries                    = scratch.queries.slice(1, 0, query_count);
    project_readouts(prefill_hidden, readouts.query_columns, scratch.query_columns,
                     scratch.query_hidden, head.query_weight, head.query_bias, queries,
                     device.stream);
    Tensor keys = scratch.keys.slice(1, 0, key_count);
    project_readouts(prefill_hidden, readouts.key_columns, scratch.key_columns, scratch.key_hidden,
                     head.key_weight, head.key_bias, keys, device.stream);
    const Tensor table = scratch.questions.slice(1, 0, query_count);
    upload_i32(readouts.questions, table, device.stream);
    Tensor probabilities = scratch.probabilities.slice(1, 0, key_count).view({key_count});
    ops::pointer_head_score(queries, keys, table, plan.logit_scale, probabilities, device.stream);
    CUDA_CHECK(cudaMemcpyAsync(decision_host->data(), probabilities.data, probabilities.bytes(),
                               cudaMemcpyDeviceToHost, device.stream));
    device.synchronize();
    work.reset();

    runtime::decision::store_pass_probabilities(
        pass, readouts,
        std::span<const float>(static_cast<const float*>(decision_host->data()),
                               static_cast<std::size_t>(key_count)),
        decision.outcome);
}

std::uint32_t ProgramImplCore::decision_long_unit(SequenceState& sequence,
                                                  RequestControl::Decision& decision) {
    const DecisionPlan& plan           = *decision.plan;
    const std::uint32_t branch_index   = plan.long_branches[decision.next_long];
    const DecisionBranch& branch       = decision.prompt.branches[branch_index];
    const std::int32_t current_slot    = LinearStateSlots::current_state_slot(sequence.lane,
                                                                              max_concurrency);
    const std::int32_t branch_slot     = LinearStateSlots::turn_checkpoint_state_slot(sequence.lane,
                                                                                      max_concurrency);
    if (decision.long_cursor == 0) {
        // The branch continues a copy of the state's GDN slot in the lane's otherwise unused
        // turn-checkpoint slot; its KV lands above the state like a prompt suffix.
        decoder->linear_attention.copy_slot(current_slot, branch_slot, device.stream);
        decision.long_row = decision.prompt.state.token_ids;
        const auto first =
            decision.prompt.branch_tokens.begin() + static_cast<std::ptrdiff_t>(branch.begin);
        decision.long_row.insert(decision.long_row.end(), first,
                                 first + static_cast<std::ptrdiff_t>(branch.length));
        decision.long_keys = 0;
    }

    if (decision.long_cursor == 0 && !branch.images.empty()) {
        // The row's MRoPE positions: the state's, then the branch's from the tape.
        const PreparedPromptData& state       = decision.prompt.state;
        const std::vector<std::int32_t>& tape = decision.prompt.branch_media.positions;
        const std::size_t tape_tokens         = decision.prompt.branch_tokens.size();
        const std::size_t row                 = decision.long_row.size();
        decision.long_positions.resize(3 * row);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto out =
                decision.long_positions.begin() + static_cast<std::ptrdiff_t>(axis * row);
            std::copy_n(state.positions.begin() +
                            static_cast<std::ptrdiff_t>(axis * plan.state_tokens),
                        plan.state_tokens, out);
            std::copy_n(tape.begin() +
                            static_cast<std::ptrdiff_t>(axis * tape_tokens + branch.begin),
                        branch.length, out + static_cast<std::ptrdiff_t>(plan.state_tokens));
        }
    }

    const std::uint32_t begin   = decision.long_cursor;
    const std::uint32_t nominal = std::min(plan.pass_columns, branch.length - begin);
    schedule::PrefillContext context =
        decision_prefill_context(sequence, plan, plan.state_tokens + begin, branch_slot, false);
    mark_workspace_usage(workspace_plan.decision_pass);
    const std::vector<runtime::decision::ImageRun> runs =
        runtime::decision::chunk_image_runs(branch, begin, begin + nominal);
    schedule::PrefillChunkResult result;
    if (branch.images.empty()) {
        result =
            schedule::prefill_text_chunk(context, decision.long_row, nominal, std::nullopt, false);
    } else {
        const schedule::DecisionImages images{&decision.branch_store, decision.branch_rows, runs};
        result = schedule::prefill_decision_chunk(context, decision.long_row,
                                                  decision.long_positions, nominal, images);
    }
    if (result.processed_tokens != nominal) {
        throw std::logic_error("decision long-branch chunk did not consume its planned width");
    }
    const std::uint32_t end = begin + result.processed_tokens;
    const bool final        = end == branch.length;

    if (plan.readout == runtime::BranchReadout::Embedding) {
        if (final) {
            store_embeddings(sequence, decision, std::span<const std::uint32_t>(&branch_index, 1),
                             {static_cast<std::int32_t>(branch.length - 1U - begin)});
        }
    } else {
        decision_long_readouts(sequence, decision, branch_index, begin, end);
    }
    decision.long_cursor = end;
    if (final) {
        decision.long_cursor = 0;
        decision.long_keys   = 0;
        decision.long_row.clear();
        decision.long_positions.clear();
        ++decision.next_long;
    }
    return result.processed_tokens;
}

void ProgramImplCore::decision_long_readouts(SequenceState& sequence,
                                             RequestControl::Decision& decision,
                                             std::uint32_t branch_index, std::uint32_t begin,
                                             std::uint32_t end) {
    const DecisionPlan& plan     = *decision.plan;
    const DecisionBranch& branch = decision.prompt.branches[branch_index];
    const bool final             = end == branch.length;
    const std::vector<std::int32_t> key_columns =
        runtime::decision::chunk_option_columns(branch, begin, end);
    if (!key_columns.empty() || final) {
        const runtime::lora::DecisionHeadPlanes head = model.lora->decision_head.slot(
            lora_residency_.slot_of(sequence.adapter), model.lora->slots);
        const auto chunk = static_cast<std::int32_t>(std::min(prefill_chunk, capacity));
        work.reset();
        mark_workspace_usage(workspace_plan.decision_head);
        const DecisionHeadScratch scratch = allocate_decision_head(work, chunk);
        const Tensor lane_keys =
            decision_keys.slice(2, static_cast<std::int32_t>(sequence.lane), 1)
                .view({Variant::DecisionConfig::pointer_dim,
                       static_cast<std::int32_t>(kMaximumDecisionOptions)});
        if (!key_columns.empty()) {
            const auto count = static_cast<std::int32_t>(key_columns.size());
            Tensor keys      = lane_keys.slice(1, static_cast<std::int32_t>(decision.long_keys),
                                               count);
            project_readouts(prefill_hidden, key_columns, scratch.key_columns, scratch.key_hidden,
                             head.key_weight, head.key_bias, keys, device.stream);
            decision.long_keys += static_cast<std::uint32_t>(count);
        }
        if (final) {
            const auto option_count = static_cast<std::int32_t>(branch.option_readouts.size());
            if (decision.long_keys != branch.option_readouts.size()) {
                throw std::logic_error("decision long branch did not project every option key");
            }
            Tensor queries = scratch.queries.slice(1, 0, 1);
            project_readouts(prefill_hidden,
                             {static_cast<std::int32_t>(branch.length - 1U - begin)},
                             scratch.query_columns, scratch.query_hidden, head.query_weight,
                             head.query_bias, queries, device.stream);
            const Tensor table = scratch.questions.slice(1, 0, 1);
            upload_i32({0, 0, option_count}, table, device.stream);
            Tensor probabilities =
                scratch.probabilities.slice(1, 0, option_count).view({option_count});
            ops::pointer_head_score(queries, lane_keys.slice(1, 0, option_count), table,
                                    plan.logit_scale, probabilities, device.stream);
            CUDA_CHECK(cudaMemcpyAsync(decision_host->data(), probabilities.data,
                                       probabilities.bytes(), cudaMemcpyDeviceToHost,
                                       device.stream));
            device.synchronize();
            const auto* host = static_cast<const float*>(decision_host->data());
            decision.outcome.probabilities[branch_index].assign(host, host + option_count);
        }
        work.reset();
    }
}

// Projects the hidden columns `columns` of the last pass, one per branch in `branches`, through
// the leading `embedding_dimensions` rows of the lane adapter's embedding head and stores each
// branch's raw vector.
void ProgramImplCore::store_embeddings(const SequenceState& sequence,
                                       RequestControl::Decision& decision,
                                       std::span<const std::uint32_t> branches,
                                       const std::vector<std::int32_t>& columns) {
    const DecisionPlan& plan = *decision.plan;
    const auto dimensions    = static_cast<std::int32_t>(plan.embedding_dimensions);
    const auto count         = static_cast<std::int32_t>(columns.size());
    const auto readouts      = static_cast<std::int32_t>(std::min<std::uint32_t>(
        std::min(prefill_chunk, capacity), runtime::embedding::kMaxReadoutsPerPass));
    if (columns.size() != branches.size() || count == 0 || count > readouts) {
        throw std::logic_error("embedding readouts exceed the pass head scratch");
    }
    const runtime::lora::EmbeddingHeadPlanes head = model.lora->embedding_head.slot(
        lora_residency_.slot_of(sequence.adapter), model.lora->slots, dimensions);
    work.reset();
    mark_workspace_usage(workspace_plan.embedding_head);
    const EmbeddingHeadScratch scratch =
        allocate_embedding_head(work, readouts, model.lora->embedding_head.max_dim());
    Tensor vectors(scratch.vectors.data, DType::FP32, {dimensions, count});
    project_readouts(prefill_hidden, columns, scratch.columns, scratch.hidden, head.weight,
                     head.bias, vectors, device.stream);
    CUDA_CHECK(cudaMemcpyAsync(embedding_host->data(), vectors.data, vectors.bytes(),
                               cudaMemcpyDeviceToHost, device.stream));
    device.synchronize();
    work.reset();
    const auto* host = static_cast<const float*>(embedding_host->data());
    for (std::size_t i = 0; i < branches.size(); ++i) {
        decision.outcome.embeddings[branches[i]].assign(host + i * plan.embedding_dimensions,
                                                        host + (i + 1) * plan.embedding_dimensions);
    }
}

void ProgramImplCore::decision_image_unit(RequestControl::Decision& decision) {
    const qwen3_8::VisionControl& control  = *decision.branch_vision;
    const PreparedPromptData& store        = decision.prompt.branch_media.store;
    const std::size_t index                = decision.next_image;
    const qwen3_8::VisionItemControl& item = control.items[index];
    const std::size_t patch_offset         = item.patch_begin * VisionConfig::patch_dim;
    const std::size_t patch_count          = item.patch_count * VisionConfig::patch_dim;
    if (patch_offset > store.patches.size() || patch_count > store.patches.size() - patch_offset) {
        throw std::invalid_argument("decision question image patches exceed their payload");
    }
    Tensor output =
        decision.branch_store.slice(1, static_cast<std::int32_t>(decision.branch_rows[index]),
                                    static_cast<std::int32_t>(item.merged_count));
    WorkspaceArena& workspace = encoder_work ? *encoder_work : work;
    if (!encoder_work) { mark_workspace_usage(workspace_plan.vision_encode); }
    const schedule::VisionContext encoder(device, leased_weights ? *leased_weights : *model.vision);
    decision.branch_timers.emplace_back(device);
    decision.branch_timers.back().start();
    encoder.encode(
        schedule::VisionItemView{
            std::span<const float>(store.patches).subspan(patch_offset, patch_count), &item},
        output, workspace);
    decision.branch_timers.back().record_stop();
    workspace.reset();
    ++decision.next_image;
}

DecisionOutcome ProgramImplCore::take_decision_lane(std::uint32_t lane) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.decision ||
        !request.decision->complete) {
        throw std::logic_error("lane holds no completed decision");
    }
    const std::uint32_t state = request.decision->plan->state_tokens;
    const bool retain         = request.decision->plan->retain_state;
    DecisionOutcome outcome   = std::move(request.decision->outcome);
    if (!retain) {
        clear_lane(sequence, request);
        return outcome;
    }
    try {
        // Branch scratch above the state is never interpreted again: dropping it is a host page
        // map update, and the lane keeps [0, state) as a retained decision state.
        trim_sequence_kv(sequence, state, 0);
        release_sequence_growth_entitlement(sequence);
        unbind_sequence_kv(sequence);
    } catch (...) {
        clear_lane(sequence, request);
        throw;
    }
    sequence.text_kv_valid      = state;
    sequence.execution_frontier = state;
    sequence.ledger_frontier    = state;
    sequence.retained           = true;
    sequence.decision_state     = true;
    request.decision.reset();
    request.lifecycle = Lifecycle::Complete;
    return outcome;
}

// Image kind `decision_state`. A decision state prefix [0, d) is exactly the main-text KV [0, d)
// and the GDN state at d: take_decision_lane leaves that for d = Ls in the lane's current slot,
// a state chunk ending on a capture frontier leaves it there for an interior breakpoint d, and a
// decision continuing it reads nothing else. The image is published under the alias of its exact
// prefix and serves only a decision whose state begins with that prefix, under the same adapter;
// the decision prefills the rest of its state. Alias, digest and metadata encodings are in
// continuation_image.h.

std::optional<std::string> ProgramImplCore::decision_state_alias(const DecisionPrompt& prompt,
                                                                 std::uint32_t depth) const {
    const std::uint32_t state = prompt.state_tokens();
    if (state == 0 || state > capacity || state != prompt.state.token_ids.size() || depth == 0 ||
        depth > state) {
        return std::nullopt;
    }
    try {
        return image::decision_state_alias(decision_state_compatibility_key, prompt.state, depth);
    } catch (...) { return std::nullopt; }
}

// The lane's decision state prefix [0, depth), its GDN state read from the current slot, which
// must hold the state at `depth`, with `rope_delta` the prefix's decision_state_rope_delta.
cache::ContinuationImage ProgramImplCore::decision_state_image(const SequenceState& sequence,
                                                               std::uint32_t depth,
                                                               std::int32_t rope_delta,
                                                               PinnedTransferBuffer& transfer,
                                                               cudaStream_t stream) const {
    if (!sequence.kv || sequence.kv->backend || depth == 0 || depth > capacity ||
        sequence.text_kv_valid < depth || sequence.ledger.size() < depth ||
        sequence.prefix_identity.size() < depth || !model.lora || sequence.adapter < 0 ||
        static_cast<std::size_t>(sequence.adapter) >= model.lora->fingerprints.size()) {
        throw std::logic_error("lane holds no exportable decision state prefix");
    }
    cache::ContinuationImage out;
    out.format_version    = image::kTargetImageVersion;
    out.compatibility_key = decision_state_compatibility_key;
    out.frontier_tokens   = depth;
    out.prefix_identity =
        image::decision_state_prefix(sequence.ledger, sequence.prefix_identity, depth);
    out.frontier_prefix_digest = image::decision_state_digest(out.prefix_identity, rope_delta);
    out.frontier_metadata      = image::encode_decision_state(image::DecisionStateMetadata{
             .state_tokens = depth,
             .rope_delta   = rope_delta,
             .adapter      = model.lora->fingerprints[static_cast<std::size_t>(sequence.adapter)]});
    image::emit_paged(out.segments, "main.text_kv",
                      export_paged_kv_logical(sequence.kv->text, depth, transfer, stream));
    out.segments.emplace("main.gdn",
                         image::export_linear_segment(
                             decoder->linear_attention,
                             LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                             transfer, stream));
    return out;
}

cache::ContinuationImage
ProgramImplCore::export_decision_state_background(std::uint32_t lane) const {
    if (lane >= max_concurrency) { throw std::out_of_range("continuation lane is out of range"); }
    CUDA_CHECK(cudaStreamWaitEvent(export_stream, export_fence_events[lane], 0));
    const SequenceState& sequence = sequences[lane];
    const RequestControl& request = requests[lane];
    const std::uint32_t state     = sequence.execution_frontier;
    if (!sequence.retained || !sequence.decision_state ||
        request.lifecycle != Lifecycle::Complete || request.prefill || request.decision ||
        request.pending.kind != PendingKind::None || !sequence.kv ||
        sequence.kv->text.bound_row() >= 0 || sequence.ledger_frontier != state ||
        sequence.ledger.size() != state || sequence.prefix_identity.size() != state) {
        throw std::logic_error("lane holds no complete exportable decision state");
    }
    // Published right after the decision that left it, so the retained state is that whole state.
    return decision_state_image(sequence, state, sequence.rope_delta, export_transfer,
                                export_stream);
}

std::uint32_t ProgramImplCore::preflight_decision_state_metadata(
    const cache::SessionCandidateDescriptor& candidate,
    const DecisionPrompt& prompt) const noexcept {
    try {
        const std::uint32_t state = prompt.state_tokens();
        if (candidate.status != cache::CacheLookupStatus::Hit ||
            candidate.image_format_version != image::kTargetImageVersion ||
            candidate.compatibility_key != decision_state_compatibility_key || state == 0 ||
            state > capacity || state != prompt.state.token_ids.size() ||
            candidate.frontier_tokens == 0 || candidate.frontier_tokens > state ||
            candidate.boundary_tokens != 0 || !candidate.boundary_prefix_digest.empty()) {
            return 0;
        }
        const auto depth = static_cast<std::uint32_t>(candidate.frontier_tokens);
        return image::decision_state_digest(
                   image::decision_state_prefix(prompt.state, depth),
                   image::decision_state_rope_delta(prompt.state, depth)) ==
                       candidate.frontier_prefix_digest
                   ? depth
                   : 0;
    } catch (...) { return 0; }
}

std::uint32_t
ProgramImplCore::preflight_decision_state(const cache::ContinuationImage& candidate,
                                          const DecisionPrompt& prompt, std::int32_t adapter,
                                          std::uint32_t* divergence_tokens) const noexcept {
    if (divergence_tokens != nullptr) { *divergence_tokens = 0; }
    try {
        const std::uint32_t state = prompt.state_tokens();
        if (candidate.format_version != image::kTargetImageVersion ||
            candidate.compatibility_key != decision_state_compatibility_key || state == 0 ||
            state > capacity || state != prompt.state.token_ids.size() ||
            candidate.frontier_tokens == 0 || candidate.frontier_tokens > state ||
            candidate.boundary_tokens != 0 || !candidate.boundary_prefix_digest.empty() ||
            !candidate.boundary_metadata.empty() || !model.lora || adapter < 0 ||
            static_cast<std::size_t>(adapter) >= model.lora->fingerprints.size()) {
            return 0;
        }
        const auto depth = static_cast<std::uint32_t>(candidate.frontier_tokens);
        const std::span<const TokenId> row(prompt.state.token_ids);
        const cache::Bytes expected = image::decision_state_prefix(prompt.state, depth);
        const bool exact            = candidate.prefix_identity == expected;
        if (divergence_tokens != nullptr) {
            if (exact) {
                *divergence_tokens = depth;
            } else {
                const image::PrefixData prefix =
                    image::decode_prefix(candidate.prefix_identity, depth);
                const auto agreed = std::mismatch(prefix.ledger.begin(), prefix.ledger.end(),
                                                  row.begin(), row.end());
                *divergence_tokens =
                    static_cast<std::uint32_t>(agreed.first - prefix.ledger.begin());
            }
        }
        const image::DecisionStateMetadata metadata =
            image::decode_decision_state(candidate.frontier_metadata);
        if (!exact || metadata.state_tokens != depth ||
            metadata.rope_delta != image::decision_state_rope_delta(prompt.state, depth) ||
            metadata.adapter != model.lora->fingerprints[static_cast<std::size_t>(adapter)] ||
            candidate.frontier_prefix_digest !=
                image::decision_state_digest(expected, metadata.rope_delta)) {
            return 0;
        }
        std::set<std::string> inventory{"main.gdn"};
        image::paged_segment_names("main.text_kv", decoder->text_kv.pool().plane_count(),
                                   inventory);
        if (candidate.segments.size() != inventory.size() ||
            !std::all_of(candidate.segments.begin(), candidate.segments.end(),
                         [&](const auto& segment) { return inventory.contains(segment.first); })) {
            return 0;
        }
        return depth;
    } catch (...) { return 0; }
}

std::shared_ptr<DecodedContinuation>
ProgramImplCore::decode_decision_state(const cache::ContinuationImage& candidate) const {
    // Startup-fixed geometry only, like decode_continuation(): no lane state and no CUDA call.
    if (candidate.compatibility_key != decision_state_compatibility_key) {
        throw std::invalid_argument("continuation image is not a decision state");
    }
    const image::DecisionStateMetadata metadata =
        image::decode_decision_state(candidate.frontier_metadata);
    auto out     = std::make_shared<DecodedContinuation>();
    out->text_kv = image::decode_paged(candidate.segments, "main.text_kv", decoder->text_kv.pool(),
                                       metadata.state_tokens);
    out->current_gdn =
        image::decode_linear(candidate.segments.at("main.gdn"), decoder->linear_attention);
    return out;
}

ContinuationRestoreFailure ProgramImplCore::import_decision_state_lane(
    std::uint32_t lane, const cache::ContinuationImage& candidate,
    const DecodedContinuation& decoded, const DecisionPrompt& prompt, std::int32_t adapter,
    runtime::KvPageFootprint entitlement) noexcept {
    using Failure = ContinuationRestoreFailure;
    if (lane >= max_concurrency) { return Failure::LaneUnavailable; }
    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Empty || request.prefill || request.decision ||
        request.pending.kind != PendingKind::None || sequence.retained || sequence.kv) {
        return Failure::LaneUnavailable;
    }
    const std::uint32_t depth = preflight_decision_state(candidate, prompt, adapter);
    if (depth == 0) { return Failure::VerifyDepthMismatch; }
    // The payload was decoded by decode_decision_state() for this exact image, bound to it by
    // content identity at the caller. Confirm its shape before a page is reserved.
    if (decoded.text_kv.valid_tokens != depth || !decoded.tail_hidden.empty() ||
        decoded.checkpoint_gdn || decoded.checkpoint_hidden || decoded.backend_kv ||
        decoded.dflash_local || decoded.dflash_checkpoint_local) {
        return Failure::MetadataMismatch;
    }
    // The decision's planned entitlement, long-branch scratch included, as a cold admission
    // reserves.
    const std::uint32_t text_pages = std::max(pages_for_tokens(depth), entitlement.text_pages);
    if (!kv_reservation_fits(text_pages, 0)) { return Failure::KvReservationExhausted; }
    try {
        reserve_sequence_kv(sequence, text_pages, 0);
    } catch (...) { return Failure::KvReservationExhausted; }

    try {
        import_paged_kv_logical(sequence.kv->text, decoded.text_kv, continuation_transfer,
                                device.stream);
        import_linear_attention_state(
            decoder->linear_attention,
            LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
            decoded.current_gdn, continuation_transfer, device.stream);
        device.synchronize();

        // Exactly the lane take_decision_lane leaves for a decision state of `depth` tokens.
        sequence.ledger.assign(prompt.state.token_ids.begin(),
                               prompt.state.token_ids.begin() + depth);
        sequence.prefix_identity.assign(prompt.state);
        sequence.prefix_identity.truncate(depth);
        sequence.execution_frontier      = depth;
        sequence.ledger_frontier         = depth;
        sequence.text_kv_valid           = depth;
        sequence.rope_delta              = prompt.state.rope_delta;
        sequence.mtp_kv_valid            = 0;
        sequence.dflash_context_frontier = 0;
        sequence.mtp_draft_count         = 0;
        sequence.tail_hidden_valid       = false;
        sequence.turn_checkpoint         = {};
        sequence.user_turn_anchor        = {};
        sequence.adapter                 = adapter;
        sequence.decision_partition      = prompt.cache_key;
        sequence.retained                = true;
        sequence.decision_state          = true;
        request.lifecycle                = Lifecycle::Complete;
        return Failure::None;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        return Failure::DecodeFailed;
    }
}

} // namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS
