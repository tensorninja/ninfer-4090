#pragma once

#include "ninfer/types.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;
    // The submission's wait for a suspended Engine; zero for an empty handle.
    [[nodiscard]] SuspendedWait suspended_wait() const noexcept;

    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

// An escaped, tokenized and laid-out decision, ready to submit.
class PreparedDecision {
public:
    PreparedDecision() noexcept;
    ~PreparedDecision();

    PreparedDecision(PreparedDecision&&) noexcept;
    PreparedDecision& operator=(PreparedDecision&&) noexcept;

    PreparedDecision(const PreparedDecision&)            = delete;
    PreparedDecision& operator=(const PreparedDecision&) = delete;

    [[nodiscard]] const DecisionSummary& summary() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

    [[nodiscard]] std::span<const TokenId> state_token_ids() const noexcept;
    [[nodiscard]] std::span<const TokenId> branch_token_ids() const noexcept;
    [[nodiscard]] std::span<const DecisionBranch> branches() const noexcept;

private:
    class Impl;
    explicit PreparedDecision(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class DecisionHandle {
public:
    DecisionHandle() noexcept;
    ~DecisionHandle();

    DecisionHandle(DecisionHandle&&) noexcept;
    DecisionHandle& operator=(DecisionHandle&&) noexcept;

    DecisionHandle(const DecisionHandle&)            = delete;
    DecisionHandle& operator=(const DecisionHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    // The submission's wait for a suspended Engine; zero for an empty handle.
    [[nodiscard]] SuspendedWait suspended_wait() const noexcept;

    DecisionResult wait(const CancellationView& cancellation = {});

private:
    class Impl;
    explicit DecisionHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

// An escaped, tokenized and laid-out embedding request, ready to submit.
class PreparedEmbedding {
public:
    PreparedEmbedding() noexcept;
    ~PreparedEmbedding();

    PreparedEmbedding(PreparedEmbedding&&) noexcept;
    PreparedEmbedding& operator=(PreparedEmbedding&&) noexcept;

    PreparedEmbedding(const PreparedEmbedding&)            = delete;
    PreparedEmbedding& operator=(const PreparedEmbedding&) = delete;

    [[nodiscard]] const EmbeddingSummary& summary() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

    [[nodiscard]] std::span<const TokenId> state_token_ids() const noexcept;
    [[nodiscard]] std::span<const TokenId> item_token_ids() const noexcept;
    // Each item's branch in item_token_ids(); option_readouts are empty.
    [[nodiscard]] std::span<const DecisionBranch> items() const noexcept;

private:
    class Impl;
    explicit PreparedEmbedding(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class EmbeddingHandle {
public:
    EmbeddingHandle() noexcept;
    ~EmbeddingHandle();

    EmbeddingHandle(EmbeddingHandle&&) noexcept;
    EmbeddingHandle& operator=(EmbeddingHandle&&) noexcept;

    EmbeddingHandle(const EmbeddingHandle&)            = delete;
    EmbeddingHandle& operator=(const EmbeddingHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    // The submission's wait for a suspended Engine; zero for an empty handle.
    [[nodiscard]] SuspendedWait suspended_wait() const noexcept;

    EmbeddingResult wait(const CancellationView& cancellation = {});

private:
    class Impl;
    explicit EmbeddingHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    // Close admission, finish accepted work and discard all L1 lanes and execution storage.
    // Resume rebuilds the original capacity and graphs. On Muse Glimmer and Qwen4 the Engine keeps
    // the Program's pinned host staging across suspend, and resume sets aside, best effort, the
    // device memory each decode CUDA Graph took at startup but captures none: a graph is captured
    // by the first decode round that needs it, which delays every lane of that round once, or
    // while the Engine is idle. A capture that fails leaves its rounds eager while the CUDA context
    // still works; a fault that breaks the context fails the Engine, after which suspend still
    // returns and resume throws. MemorySummary::cuda_graphs_pending counts the graphs left. Both
    // calls are synchronous, serialized and idempotent. On allocation failure resume throws
    // std::runtime_error, leaving the Engine suspended as before; free memory and retry. Existing
    // handles remain consumable and still count against the outstanding limit. From admission
    // close through successful resume, submissions wait for resume up to
    // EngineOptions::suspended_admission_timeout_ms and then
    // throw RequestError(Unavailable) with suspended_timeout(); that wait moves a submission's
    // pending deadline later by its length, and its handle, result timings and errors report it.
    // Requests that fail validation throw before they wait. Each transition reaches
    // EngineOptions::state_listener. Slot operations throw Unavailable at once. runtime_stats,
    // memory_summary, expert_routing and adapter_slot_states report their values at suspension,
    // slot_states reports empty lanes, and reset_memory_peaks does nothing. Preparation, options,
    // load_summary and weight_table remain available throughout. The Engine never resumes itself:
    // its owner reads demand() and activity() and decides.
    // `release_weights` also frees the device memory of the releasable weights
    // (EngineOptions::releasable_weights) after waiting for all device work; it applies to an
    // Engine that is already suspended too, and throws std::invalid_argument when the Engine holds
    // none. Their addresses stay reserved, and resume uploads them again from their host copies.
    void suspend(bool release_weights = false);
    void resume();

    // True from admission close until resume succeeds.
    [[nodiscard]] bool suspended() const;
    // Submissions currently waiting for admission because the Engine is suspended.
    [[nodiscard]] std::uint32_t demand() const;
    // Blocks until demand() is positive or the timeout passes; returns whether it is positive.
    bool wait_demand(std::chrono::milliseconds timeout) const;
    [[nodiscard]] EngineActivity activity() const;
    // Fails every caller waiting for admission with RequestError(Unavailable), and fails later
    // callers at once while the Engine stays suspended, until the next successful resume. An
    // owner shutting down a server calls it so that waiting handlers return.
    void cancel_admission_waits();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;

    // Raw token input is retained for parity tools and repeatable performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Establishes queue membership synchronously. Destroying an unconsumed handle cancels its
    // request; wait() owns result consumption and may run independently from GPU execution.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           std::chrono::steady_clock::time_point pending_deadline = {},
           HostInputLease host_input                              = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    // System One decisions. prepare_decision escapes, tokenizes and lays out the rendered input
    // and throws DecisionInputError when it does not fit its budgets; submit_decision joins the
    // same bounded FIFO as generation. Both throw RequestError(Unavailable) on a target without
    // decision support; submit_decision throws RequestError(UnknownAdapter) unless the options
    // name a decision adapter.
    [[nodiscard]] PreparedDecision prepare_decision(DecisionInput input) const;
    [[nodiscard]] DecisionHandle
    submit_decision(PreparedDecision decision, DecisionOptions options,
                    std::chrono::steady_clock::time_point pending_deadline = {},
                    HostInputLease host_input                              = {});
    DecisionResult decide(PreparedDecision decision, DecisionOptions options,
                          const CancellationView& cancellation = {});

    // Embeddings, on the decision route. prepare_embedding escapes, tokenizes and lays out the
    // input and throws DecisionInputError when it does not fit its budgets; submit_embedding joins
    // the same bounded FIFO. Both throw RequestError(Unavailable) on a target without embedding
    // support; submit_embedding throws RequestError(UnknownAdapter) unless the options name an
    // embedding adapter, and std::invalid_argument for dimensions the adapter does not serve.
    [[nodiscard]] PreparedEmbedding prepare_embedding(EmbeddingInput input) const;
    [[nodiscard]] EmbeddingHandle
    submit_embedding(PreparedEmbedding embedding, EmbeddingOptions options,
                     std::chrono::steady_clock::time_point pending_deadline = {},
                     HostInputLease host_input                              = {});
    EmbeddingResult embed(PreparedEmbedding embedding, EmbeddingOptions options,
                          const CancellationView& cancellation = {});

    // Tokens of plain text encoded with added-token parsing and no template.
    [[nodiscard]] std::uint32_t count_text_tokens(std::string_view text) const;

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    // Frozen device and mapped-host objects, excluding adapters and temporary uploads. Qwen4 and
    // Muse Glimmer expose this table; other packages return an empty span. The loaded model owns
    // the table and bytes. Addresses survive suspend/resume. Never write them; finish all reads
    // (including GPU work) before destroying the Engine or calling suspend(true). Releasable
    // objects carry a host copy (WeightObject::host_copy) that stays readable while their device
    // bytes are freed.
    [[nodiscard]] std::span<const WeightObject> weight_table() const;
    // Re-read a startup pool file. It never waits for resume or counts as demand. Serving, it
    // waits for earlier submissions on this adapter to drain, then replaces its weights at a round
    // boundary. Suspended, it applies at once: the new fingerprint is live and the adapter's slot
    // is emptied, so the first request after resume, including one already waiting, stages the
    // new file. During a suspend or resume it waits for that transition. Throws
    // AdapterReloadError on rejection, including a change to an embedding adapter's Matryoshka
    // widths, default instruction or item limit (ProfileMismatch), and RequestError(Unavailable)
    // when the serving engine has failed or is stopping.
    [[nodiscard]] LoraAdapterInfo reload_adapter(std::string_view name);
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    // Cumulative routed-expert counts, refreshed by the execution thread a few times a second
    // while it works and once when it goes idle.
    [[nodiscard]] ExpertRouting expert_routing() const;
    void reset_memory_peaks() noexcept;

    // Session persistence for one Engine lane ("slot"). save_slot writes the lane's retained
    // session to `path`; restore_slot rebuilds a lane from a saved file, evicting whatever the
    // lane retained; erase_slot evicts the lane's retained session and reports its depth. A
    // busy lane raises RequestError(Overloaded); incompatible or missing files raise
    // std::invalid_argument; a non-empty expected_digest that does not match the lane's
    // resident session raises SlotSessionMismatch, checked atomically with the operation. GPU
    // work runs at a request boundary; file I/O runs outside it.
    [[nodiscard]] SlotSaveResult save_slot(std::uint32_t lane, const std::string& path,
                                           const std::string& expected_digest = {});
    [[nodiscard]] SlotRestoreResult restore_slot(std::uint32_t lane, const std::string& path);
    std::uint32_t erase_slot(std::uint32_t lane, const std::string& expected_digest = {});

    // Truthful per-lane occupancy, read at a request boundary.
    [[nodiscard]] std::vector<SlotState> slot_states() const;
    // The LoRA bank's device slots, one entry per `--lora-slots`, read at the same boundary.
    // Empty when the Engine was loaded without a LoRA pool.
    [[nodiscard]] std::vector<AdapterSlotState> adapter_slot_states() const;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer
