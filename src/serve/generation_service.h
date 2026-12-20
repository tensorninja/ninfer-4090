#pragma once

// Product-side adapter between HTTP protocol requests and the public NInfer
// engine. It owns or shares one Engine and keeps protocol concerns (aliases, usage,
// streaming callbacks, and tool-call parsing) outside the target package.

#include "ninfer/engine.h"
#include "product/openai_decisions/request.h"
#include "product/openai_embeddings/request.h"
#include "serve/request.h"
#include "serve/serve_options.h"
#include "serve/tool_call_parser.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

struct RequestLifetime;
struct RequestCapacity;
struct MediaInputCapacity;

struct GenerationMetrics {
    double prepare_seconds = 0.0;
    double ttft_seconds    = 0.0;
    double vision_seconds  = 0.0;
    double vision_upload_seconds        = 0.0;
    std::uint32_t encoded_vision_tokens = 0;
    // Engine-side wait between submission and admission, and the continuation import that
    // followed it. Together with prefill they decompose TTFT into queueing, restore, and compute.
    double queue_seconds   = 0.0;
    double restore_seconds = 0.0;
    double publish_seconds = 0.0;
    // The wait for a suspended Engine before submission; TTFT and total include it.
    ninfer::SuspendedWait suspended_wait;
    double prefill_seconds = 0.0;
    double decode_seconds  = 0.0;
    double total_seconds   = 0.0;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint32_t speculative_draft_window    = 0;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    std::uint32_t prefix_cache_hit_tokens     = 0;
    ninfer::PrefixReusePath prefix_reuse_path = ninfer::PrefixReusePath::FullReset;
    ninfer::ContinuationDiagnostics continuation;
};

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<TokenLogprob> logprobs;
    // The engine's token record: prompt ids with return_token_ids, every committed id, and with
    // logprobs one score per committed id.
    std::vector<TokenId> prompt_token_ids;
    std::vector<TokenId> token_ids;
    std::vector<float> token_logprobs;
    // Calls parsed from a tool-capable request's output, each Complete or cut short Incomplete.
    std::vector<ToolCall> tool_calls;
    // Non-whitespace output the parser dropped after the first call (see ToolCallStreamResult).
    std::size_t tool_call_discarded_bytes = 0;
    int prompt_tokens                     = 0;
    int completion_tokens                 = 0;
    int reasoning_tokens                  = 0;
    ninfer::FinishReason finish_reason    = ninfer::FinishReason::OutputLimit;
    GenerationMetrics metrics;
    // Lane that served the request and the retained session's digest (empty when the lane did
    // not retain it) - the handle a client needs for /slots save operations.
    int id_slot = -1;
    std::string session_digest;
};

// Streaming callbacks, invoked on the request's consumer thread in output order. For a
// tool-capable request, content is the text outside tool calls, and each call arrives as begin
// (id and name), argument deltas that concatenate to its arguments_json, and end only once the
// model closed it; the terminal outcome carries the same content and calls.
struct StreamSink {
    using TextCallback = std::function<void(const std::string&, std::span<const TokenLogprob>)>;
    TextCallback on_content;
    TextCallback on_reasoning;
    std::function<void(std::size_t index, const ToolCall& call)> on_tool_call_begin;
    std::function<void(std::size_t index, const std::string& delta)> on_tool_call_arguments;
    std::function<void(std::size_t index, const ToolCall& call)> on_tool_call_end;
    std::function<void(const ninfer::PromptProgress& progress)> on_prompt_progress;
    std::function<bool()> is_cancelled;
};

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    ninfer::GenerationHandle generation;
    ninfer::ResolvedSamplingParameters sampling;
    double prepare_seconds                 = 0.0;
    int prompt_tokens                      = 0;
    bool include_usage                     = false;
    bool tool_capable                      = false;
    std::size_t tool_name_max_length       = 64;
    ToolParameterKinds tool_parameters;
    bool enable_thinking                   = true;
    bool preserve_thinking                 = false;
    bool preserve_thinking_semantic_change = false;
    std::optional<std::string> prompt_cache_routing_hint;
    // The submission's wait for a suspended Engine, for the request's log records.
    ninfer::SuspendedWait suspended_wait;
    std::shared_ptr<RequestLifetime> lifetime;
};

// A System One decision submitted to the Engine FIFO. Like PreparedRequest it keeps its ingress
// reservation until the HTTP response is released, and decide() consumes it exactly once.
struct PreparedDecisionRequest {
    ninfer::DecisionHandle decision;
    ninfer::DecisionSummary summary;
    // Admission to submission: the ingress reservation and the Engine's layout of the decision.
    double prepare_seconds = 0.0;
    ninfer::SuspendedWait suspended_wait;
    std::shared_ptr<RequestLifetime> lifetime;
};

// An embedding submitted to the Engine FIFO, held and consumed like PreparedDecisionRequest.
struct PreparedEmbeddingRequest {
    ninfer::EmbeddingHandle embedding;
    ninfer::EmbeddingSummary summary;
    // Admission to submission: the ingress reservation, image acquisition and the layout.
    double prepare_seconds = 0.0;
    ninfer::SuspendedWait suspended_wait;
    std::shared_ptr<RequestLifetime> lifetime;
};

// The Engine options a server with `options` runs.
[[nodiscard]] ninfer::EngineOptions engine_options(const ServeOptions& options,
                                                   LoadProgress load_progress = {});

class GenerationService {
public:
    explicit GenerationService(ServeOptions options, LoadProgress load_progress = {});
    // Serves an Engine the caller also holds, built from engine_options(options).
    GenerationService(ServeOptions options, std::shared_ptr<ninfer::Engine> engine);

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }

    [[nodiscard]] const PromptCapabilities& prompt_capabilities() const noexcept {
        return prompt_capabilities_;
    }

    [[nodiscard]] RequestLimits request_limits() const noexcept {
        return {.default_max_tokens       = options_.default_max_tokens,
                .numeric_reasoning_effort = prompt_capabilities_.reasoning_effort.numeric,
                .logprobs_supported       = logprobs_supported_};
    }

    [[nodiscard]] bool media_enabled() const noexcept {
        return (vision_mode_ != ninfer::VisionMode::Off) && prompt_capabilities_.media_input;
    }

    [[nodiscard]] ninfer::LoadSummary load_summary() const { return engine_->load_summary(); }

    [[nodiscard]] LoraAdapterInfo reload_adapter(std::string_view name) {
        return engine_->reload_adapter(name);
    }

    [[nodiscard]] ninfer::MemorySummary memory_summary() const { return engine_->memory_summary(); }

    [[nodiscard]] ninfer::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }

    [[nodiscard]] ninfer::EngineActivity activity() const { return engine_->activity(); }
    [[nodiscard]] ninfer::ExpertRouting expert_routing() const { return engine_->expert_routing(); }

    [[nodiscard]] ninfer::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    [[nodiscard]] ninfer::SlotSaveResult slot_save(std::uint32_t slot, const std::string& path,
                                                   const std::string& expected_digest = {}) {
        return engine_->save_slot(slot, path, expected_digest);
    }

    [[nodiscard]] ninfer::SlotRestoreResult slot_restore(std::uint32_t slot,
                                                         const std::string& path) {
        return engine_->restore_slot(slot, path);
    }

    std::uint32_t slot_erase(std::uint32_t slot, const std::string& expected_digest = {}) {
        return engine_->erase_slot(slot, expected_digest);
    }

    [[nodiscard]] std::vector<ninfer::SlotState> slot_states() const {
        return engine_->slot_states();
    }

    [[nodiscard]] std::vector<ninfer::AdapterSlotState> adapter_slot_states() const {
        return engine_->adapter_slot_states();
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    [[nodiscard]] PreparedDecisionRequest prepare_decision(ninfer::DecisionInput input,
                                                           std::string adapter) const;
    [[nodiscard]] PreparedDecisionRequest
    prepare_decision(product::openai_decisions::Input input, std::string adapter,
                     std::function<bool()> is_cancelled) const;
    // Consumes prepared.decision.
    ninfer::DecisionResult decide(PreparedDecisionRequest& prepared,
                                  std::function<bool()> is_cancelled = {});

    // `input.embedding.instruction` is final: serving has already substituted the adapter's
    // default. `dimensions` is validated against the adapter.
    [[nodiscard]] PreparedEmbeddingRequest
    prepare_embedding(product::openai_embeddings::Input input, std::string adapter,
                      std::uint32_t dimensions, std::function<bool()> is_cancelled) const;
    // Consumes prepared.embedding.
    ninfer::EmbeddingResult embed(PreparedEmbeddingRequest& prepared,
                                  std::function<bool()> is_cancelled = {});

    // Tokens of plain text with added-token parsing and no template (System One output usage).
    [[nodiscard]] std::uint32_t count_text_tokens(std::string_view text) const {
        return engine_->count_text_tokens(text);
    }

    void warmup();

private:
    [[nodiscard]] PreparedDecisionRequest
    submit_decision(PreparedDecisionRequest prepared, ninfer::DecisionInput input,
                    std::string adapter, HostInputLease host_input,
                    const std::function<bool()>& is_cancelled) const;

    // One place of the bounded ingress (lanes plus pending queue) that generation and decisions
    // share. Throws ninfer::RequestError(Overloaded) when every place is taken.
    [[nodiscard]] std::shared_ptr<RequestLifetime> acquire_request_lifetime() const;
    [[nodiscard]] HostInputLease
    acquire_media_input(std::chrono::steady_clock::time_point deadline,
                        const std::function<bool()>& is_cancelled) const;

    ServeOptions options_;
    std::shared_ptr<ninfer::Engine> engine_;
    ninfer::PromptCapabilities prompt_capabilities_;
    bool decision_images_supported_  = false;
    bool embedding_images_supported_ = false;
    bool logprobs_supported_         = false;
    // The Engine's startup-resolved mode; options_.vision_mode may still be Auto.
    ninfer::VisionMode vision_mode_ = ninfer::VisionMode::Off;
    std::shared_ptr<RequestCapacity> request_capacity_;
    std::shared_ptr<MediaInputCapacity> media_input_capacity_;
};

} // namespace ninfer::serve
