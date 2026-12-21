#include "ninfer/engine.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/types.h"
#include "runtime/embedding/embedding.h"
#include "runtime/engine/concurrent_executor.h"
#include "targets/registry.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer {
namespace {

const char* adapter_kind_name(LoraAdapterKind kind) noexcept {
    switch (kind) {
    case LoraAdapterKind::Decision:
        return "decision";
    case LoraAdapterKind::Embedding:
        return "embedding";
    case LoraAdapterKind::Generative:
        break;
    }
    return "generative";
}

// Resolves a requested adapter name to its pool index. Residency is not consulted: every
// discovered adapter is selectable, and the engine stages it into a slot at admission. A name
// outside the pool, or an adapter of the other kind, is a request error rather than a silent
// fall back to the base weights, because the two produce different output and the caller asked
// for one of them specifically.
std::int32_t resolve_adapter(const std::vector<LoraAdapterInfo>& pool, LoraAdapterKind kind,
                             const std::string& requested) {
    std::string known;
    for (std::size_t index = 0; index < pool.size(); ++index) {
        const LoraAdapterInfo& adapter = pool[index];
        if (adapter.name == requested) {
            if (adapter.kind == kind) { return static_cast<std::int32_t>(index); }
            throw RequestError(RequestErrorKind::UnknownAdapter,
                               "LoRA adapter '" + requested + "' is a " +
                                   adapter_kind_name(adapter.kind) + " adapter, not a " +
                                   adapter_kind_name(kind) + " one");
        }
        if (adapter.kind != kind) { continue; }
        known += known.empty() ? "" : ", ";
        known += adapter.name;
    }
    throw RequestError(RequestErrorKind::UnknownAdapter,
                       "LoRA adapter '" + requested + "' is not in this engine's pool; " +
                           (known.empty() ? std::string("this engine discovered no ") +
                                                adapter_kind_name(kind) + " adapters"
                                          : "available " + std::string(adapter_kind_name(kind)) +
                                                " adapters are: " + known));
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options,
                                                        const std::vector<LoraAdapterInfo>& adapters) {
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.adapter =
        options.execution.adapter.has_value()
            ? resolve_adapter(adapters, LoraAdapterKind::Generative, *options.execution.adapter)
            : -1;
    resolved.execution.allow_prefix_reuse =
        options.execution.allow_prefix_reuse && !options.execution.return_routes;
    if (options.execution.return_routes) {
        resolved.execution.routes = std::make_shared<RouteTrace>();
    }
    if (options.execution.logprobs) {
        resolved.execution.logprobs = runtime::LogprobScoring{
            .top = options.execution.top_logprobs, .mode = options.execution.logprob_mode};
    }
    resolved.execution.return_token_ids        = options.execution.return_token_ids;
    resolved.routing_hint                      = std::move(options.execution.routing_hint);
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    return resolved;
}

// Runs `f` on the active target's instance.
template <class R, class Active, class F>
R visit_target(Active& active, F&& f) {
    return std::visit(
        [&](auto& target_ptr) -> R {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return f(*target_ptr);
        },
        active);
}

} // namespace

class PreparedPrompt::Impl {
public:
    template <class FamilyPrompt>
    Impl(PromptSummary prompt_summary, double frontend_seconds, SamplingMode mode,
         FamilyPrompt prepared)
        : summary(std::move(prompt_summary)), prepare_seconds(frontend_seconds),
          sampling_mode(mode), value(std::in_place_type<FamilyPrompt>, std::move(prepared)) {}

    PromptSummary summary;
    double prepare_seconds     = 0.0;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    targets::PreparedPromptValue value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class PreparedDecision::Impl {
public:
    template <class FamilyDecision>
    explicit Impl(FamilyDecision prepared)
        : value(std::in_place_type<FamilyDecision>, std::move(prepared)) {}

    // `f` of the held family decision, or `empty` when the build has no decision family.
    template <class R, class F>
    R read(R empty, F&& f) const {
        return std::visit(
            [&](const auto& prepared) -> R {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(prepared)>,
                                             std::monostate>) {
                    return empty;
                } else {
                    return f(prepared);
                }
            },
            value);
    }

    targets::DecisionPromptValue value;
};

PreparedDecision::PreparedDecision() noexcept                              = default;
PreparedDecision::~PreparedDecision()                                      = default;
PreparedDecision::PreparedDecision(PreparedDecision&&) noexcept            = default;
PreparedDecision& PreparedDecision::operator=(PreparedDecision&&) noexcept = default;

PreparedDecision::PreparedDecision(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const DecisionSummary& PreparedDecision::summary() const noexcept {
    static const DecisionSummary empty;
    if (impl_ == nullptr) { return empty; }
    return *impl_->read(&empty, [](const auto& prepared) { return &prepared.summary; });
}

PreparedDecision::operator bool() const noexcept { return impl_ != nullptr; }

std::span<const TokenId> PreparedDecision::state_token_ids() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->read(std::span<const TokenId>(), [](const auto& prepared) {
        return std::span<const TokenId>(prepared.state.token_ids);
    });
}

std::span<const TokenId> PreparedDecision::branch_token_ids() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->read(std::span<const TokenId>(), [](const auto& prepared) {
        return std::span<const TokenId>(prepared.branch_tokens);
    });
}

std::span<const DecisionBranch> PreparedDecision::branches() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->read(std::span<const DecisionBranch>(), [](const auto& prepared) {
        return std::span<const DecisionBranch>(prepared.branches);
    });
}

// A prepared embedding is a decision-route prompt whose branches are the items.
class PreparedEmbedding::Impl {
public:
    template <class FamilyDecision>
    Impl(FamilyDecision prepared, EmbeddingSummary embedding_summary)
        : summary(embedding_summary),
          value(std::in_place_type<FamilyDecision>, std::move(prepared)) {}

    template <class R, class F>
    R read(R empty, F&& f) const {
        return std::visit(
            [&](const auto& prepared) -> R {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(prepared)>,
                                             std::monostate>) {
                    return empty;
                } else {
                    return f(prepared);
                }
            },
            value);
    }

    EmbeddingSummary summary;
    targets::DecisionPromptValue value;
};

PreparedEmbedding::PreparedEmbedding() noexcept                               = default;
PreparedEmbedding::~PreparedEmbedding()                                       = default;
PreparedEmbedding::PreparedEmbedding(PreparedEmbedding&&) noexcept            = default;
PreparedEmbedding& PreparedEmbedding::operator=(PreparedEmbedding&&) noexcept = default;

PreparedEmbedding::PreparedEmbedding(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

const EmbeddingSummary& PreparedEmbedding::summary() const noexcept {
    static const EmbeddingSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

PreparedEmbedding::operator bool() const noexcept { return impl_ != nullptr; }

std::span<const TokenId> PreparedEmbedding::state_token_ids() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->read(std::span<const TokenId>(), [](const auto& prepared) {
        return std::span<const TokenId>(prepared.state.token_ids);
    });
}

std::span<const TokenId> PreparedEmbedding::item_token_ids() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->read(std::span<const TokenId>(), [](const auto& prepared) {
        return std::span<const TokenId>(prepared.branch_tokens);
    });
}

std::span<const DecisionBranch> PreparedEmbedding::items() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return impl_->read(std::span<const DecisionBranch>(), [](const auto& prepared) {
        return std::span<const DecisionBranch>(prepared.branches);
    });
}

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling, SuspendedWait suspended_wait)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling), suspended_wait_(suspended_wait) {}

    // The executor times the request from its submission; the wait for resume came before it.
    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        GenerationResult result  = state_->wait(sink, cancellation);
        GenerationTimings& times = result.timings;
        times.suspended_wait     = suspended_wait_;
        if (times.first_token_seconds > 0.0) {
            times.first_token_seconds += suspended_wait_.seconds();
        }
        times.total_seconds += suspended_wait_.seconds();
        return result;
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

    [[nodiscard]] SuspendedWait suspended_wait() const noexcept { return suspended_wait_; }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
    SuspendedWait suspended_wait_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

SuspendedWait GenerationHandle::suspended_wait() const noexcept {
    return impl_ != nullptr ? impl_->suspended_wait() : SuspendedWait{};
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

namespace engine_detail {

// The waiting half of a decision-route handle: the executor's submission, which keeps the Engine
// alive until it is consumed.
template <class Result>
class RouteWaiter {
public:
    template <class Submission>
    RouteWaiter(std::shared_ptr<void> keep_alive, Submission submission,
                SuspendedWait suspended_wait)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          suspended_wait_(suspended_wait) {}

    // The executor times the request from its submission; the wait for resume came before it.
    Result wait(const CancellationView& cancellation) {
        Result result                 = state_->wait(cancellation);
        result.timings.suspended_wait = suspended_wait_;
        result.timings.total_seconds += suspended_wait_.seconds();
        return result;
    }

    [[nodiscard]] SuspendedWait suspended_wait() const noexcept { return suspended_wait_; }

private:
    class Concept {
    public:
        virtual ~Concept()                                        = default;
        virtual Result wait(const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        Result wait(const CancellationView& cancellation) override {
            return submission_.wait(cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    std::unique_ptr<Concept> state_;
    SuspendedWait suspended_wait_;
};

} // namespace engine_detail

class DecisionHandle::Impl : public engine_detail::RouteWaiter<DecisionResult> {
public:
    using RouteWaiter::RouteWaiter;
};

class EmbeddingHandle::Impl : public engine_detail::RouteWaiter<EmbeddingResult> {
public:
    using RouteWaiter::RouteWaiter;
};

DecisionHandle::DecisionHandle() noexcept                            = default;
DecisionHandle::~DecisionHandle()                                    = default;
DecisionHandle::DecisionHandle(DecisionHandle&&) noexcept            = default;
DecisionHandle& DecisionHandle::operator=(DecisionHandle&&) noexcept = default;

DecisionHandle::DecisionHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

DecisionHandle::operator bool() const noexcept { return impl_ != nullptr; }

SuspendedWait DecisionHandle::suspended_wait() const noexcept {
    return impl_ != nullptr ? impl_->suspended_wait() : SuspendedWait{};
}

DecisionResult DecisionHandle::wait(const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("DecisionHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(cancellation);
}

EmbeddingHandle::EmbeddingHandle() noexcept                             = default;
EmbeddingHandle::~EmbeddingHandle()                                     = default;
EmbeddingHandle::EmbeddingHandle(EmbeddingHandle&&) noexcept            = default;
EmbeddingHandle& EmbeddingHandle::operator=(EmbeddingHandle&&) noexcept = default;

EmbeddingHandle::EmbeddingHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

EmbeddingHandle::operator bool() const noexcept { return impl_ != nullptr; }

SuspendedWait EmbeddingHandle::suspended_wait() const noexcept {
    return impl_ != nullptr ? impl_->suspended_wait() : SuspendedWait{};
}

EmbeddingResult EmbeddingHandle::wait(const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("EmbeddingHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(cancellation);
}

namespace {

std::string slot_model_binding(const LoadSummary& load) {
    // The base fingerprint pins the exact weights that produced the state. Adapter identity is
    // carried separately in snapshot v4 by its own fingerprint, so changing unrelated pool names
    // or order must not invalidate an otherwise compatible image.
    static constexpr char hex[] = "0123456789abcdef";
    std::string binding = load.target + '\n' + load.model_id + '\n' + load.weights_id + "\nsha256:";
    binding.reserve(binding.size() + load.artifact_fingerprint.size() * 2U);
    for (const std::uint8_t byte : load.artifact_fingerprint) {
        binding.push_back(hex[byte >> 4U]);
        binding.push_back(hex[byte & 0x0fU]);
    }
    return binding;
}

} // namespace

// std::variant<std::monostate, std::unique_ptr<ConcurrentExecutor<I>>...> over the executable
// registered instances.
template <class List>
struct ExecutorVariant;

template <class... Instances>
struct ExecutorVariant<targets::InstanceList<Instances...>> {
    using type =
        std::variant<std::monostate, std::unique_ptr<runtime::ConcurrentExecutor<Instances>>...>;
};

class Engine::Impl {
public:
    using Executor = typename ExecutorVariant<targets::RegisteredInstances>::type;

    explicit Impl(EngineOptions engine_options)
        : options(std::move(engine_options)), device(std::in_place, options.device) {
        auto constructed  = targets::construct_target(options, *device);
        active            = std::move(constructed.active);
        load              = std::move(constructed.load);
        sampling_defaults = constructed.sampling_defaults;
        options.vision_mode = load.vision_mode;
        routes              = load.lora_adapters;
        adapter_gates.resize(routes.size());
        cache = runtime::make_continuation_cache(options.continuation_cache);
        bind_executor();
        state_since = {std::chrono::steady_clock::now(), std::chrono::system_clock::now()};
    }

    void bind_executor() {
        std::unique_lock readers(executor_mutex);
        executor = visit_target<Executor>(active, [&](auto& instance) -> Executor {
            using Instance = std::remove_cvref_t<decltype(instance)>;
            // The sink is set before the worker starts, so neither waits on the other.
            runtime::EvictionSink sink;
            if (options.auto_save_evicted) {
                sink.model_binding = slot_model_binding(load);
                sink.write = [this](std::string path, runtime::RetainedSessionSnapshot&& snapshot) {
                    enqueue_write(std::move(path), std::move(snapshot));
                };
            }
            return std::make_unique<runtime::ConcurrentExecutor<Instance>>(
                instance, options, routes, ingress, cache.get(), std::move(sink));
        });
    }

    // Only calls borrowing the executor take a lease. A handle waits on its own request.
    std::shared_lock<std::shared_mutex> borrow_executor() {
        auto lease = try_borrow_executor();
        if (!lease) { throw suspended_error("inference engine is suspended"); }
        return lease;
    }

    std::shared_lock<std::shared_mutex> try_borrow_executor() {
        if (!admitting) { return {}; }
        std::shared_lock lease(admission_mutex);
        if (!admitting) { return {}; }
        return lease;
    }

    static RequestError suspended_error(std::string message, SuspendedWait wait = {},
                                        bool timed_out = false) {
        return RequestError(RequestErrorKind::Unavailable, std::move(message), wait, timed_out);
    }

    // A former waiter's place at the head of the admission order. It is held until the caller's
    // submission has entered the FIFO, so waiters enter it in arrival order.
    class Turn {
    public:
        Turn() = default;

        explicit Turn(Impl& impl) noexcept : impl_(&impl) {}

        Turn(Turn&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)) {}

        Turn& operator=(Turn&&) = delete;

        ~Turn() { reset(); }

        void reset() noexcept {
            if (impl_ != nullptr) { std::exchange(impl_, nullptr)->end_turn(); }
        }

    private:
        Impl* impl_ = nullptr;
    };

    struct Admission {
        Turn turn;
        std::shared_lock<std::shared_mutex> lease;
        // Time spent waiting for resume, which a pending deadline does not count.
        SuspendedWait wait;

        void extend(std::chrono::steady_clock::time_point& pending_deadline) const {
            if (pending_deadline != std::chrono::steady_clock::time_point{}) {
                pending_deadline += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(wait.seconds()));
            }
        }

        // Rethrows a request error raised after the wait with the wait attached.
        [[noreturn]] void rethrow(const RequestError& error) const {
            throw RequestError(error.kind(), error.what(), wait, error.suspended_timeout());
        }
    };

    // The lease of a submission, which claims a request place. While the Engine is suspended the
    // caller waits for resume up to suspended_admission_timeout_ms, as demand.
    Admission admit() {
        using Clock        = std::chrono::steady_clock;
        const auto timeout = std::chrono::milliseconds(options.suspended_admission_timeout_ms);
        std::unique_lock lock(wait_mutex);
        if (timeout.count() == 0 || (waiters.empty() && !turn_taken)) {
            lock.unlock();
            if (auto lease = try_borrow_executor()) { return {Turn(), std::move(lease)}; }
            if (timeout.count() == 0) {
                throw suspended_error("inference engine is suspended", {}, true);
            }
            lock.lock();
        }
        if (waits_cancelled) { throw suspended_error("inference engine is suspended"); }
        {
            std::lock_guard places(ingress.mutex);
            if (ingress.outstanding + waiting_submissions >=
                static_cast<std::size_t>(options.max_concurrency) + options.max_pending_requests) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
        }
        const std::uint64_t ticket = next_ticket++;
        auto position              = waiters.insert(waiters.end(), ticket);
        ++waiting_submissions;
        demand_cv.notify_all();
        const auto leave = [&] {
            waiters.erase(position);
            --waiting_submissions;
        };
        const Clock::time_point arrived  = Clock::now();
        const Clock::time_point deadline = arrived + timeout;
        const Clock::duration resuming_at_arrival = resuming_clock(arrived);
        // Called under wait_mutex: the time not spent resuming is the owner's pass.
        const auto waited = [&](Clock::time_point now) {
            const Clock::duration resume = resuming_clock(now) - resuming_at_arrival;
            return SuspendedWait{.pass_seconds =
                                     std::chrono::duration<double>(now - arrived - resume).count(),
                                 .resume_seconds = std::chrono::duration<double>(resume).count()};
        };
        while (true) {
            const bool ready = admission_cv.wait_until(lock, deadline, [&] {
                return waits_cancelled || (admitting && !turn_taken && waiters.front() == ticket);
            });
            if (!ready || waits_cancelled) {
                leave();
                last_abandon             = Clock::now();
                const SuspendedWait wait = waited(*last_abandon);
                const bool timed_out     = !waits_cancelled;
                lock.unlock();
                admission_cv.notify_all();
                throw suspended_error(timed_out ? "inference engine stayed suspended past the "
                                                  "admission wait"
                                                : "inference engine is suspended",
                                      wait, timed_out);
            }
            leave();
            turn_taken               = true;
            const SuspendedWait wait = waited(Clock::now());
            lock.unlock();
            if (auto lease = try_borrow_executor()) {
                return {Turn(*this), std::move(lease), wait};
            }
            // Suspended again before this caller entered: it keeps the head of the order.
            lock.lock();
            turn_taken = false;
            position   = waiters.insert(waiters.begin(), ticket);
            ++waiting_submissions;
        }
    }

    void end_turn() noexcept {
        {
            std::lock_guard lock(wait_mutex);
            turn_taken = false;
        }
        admission_cv.notify_all();
    }

    void cancel_admission_waits() {
        {
            std::lock_guard lock(wait_mutex);
            waits_cancelled = true;
        }
        admission_cv.notify_all();
    }

    // A moment on both clocks: steady for durations, system for the reported time.
    struct Instant {
        std::chrono::steady_clock::time_point steady;
        std::chrono::system_clock::time_point wall;

        static Instant now() {
            return {std::chrono::steady_clock::now(), std::chrono::system_clock::now()};
        }
    };

    // Time spent resuming since construction, up to `now` (under wait_mutex). A waiter's resume
    // wait is the difference of two readings.
    std::chrono::steady_clock::duration
    resuming_clock(std::chrono::steady_clock::time_point now) const {
        return state == EngineState::Resuming ? resuming_total + (now - state_since.steady)
                                              : resuming_total;
    }

    // Enters `next` at `at` (under wait_mutex) and describes the transition.
    EngineStateEvent enter(EngineState next, Instant at) {
        EngineStateEvent event;
        event.previous = state;
        event.state    = next;
        event.entered  = at.wall;
        event.previous_seconds =
            std::chrono::duration<double>(at.steady - state_since.steady).count();
        if (state == EngineState::Resuming) { resuming_total += at.steady - state_since.steady; }
        state         = next;
        state_since   = at;
        event.waiters = static_cast<std::uint32_t>(waiters.size());
        event.resumes = resumes;
        return event;
    }

    void notify(const EngineStateEvent& event) const noexcept {
        if (!options.state_listener) { return; }
        try {
            options.state_listener(event);
        } catch (...) {}
    }

    EngineActivity activity() {
        using Clock = std::chrono::steady_clock;
        EngineActivity facts;
        std::lock_guard lock(wait_mutex);
        facts.state       = state;
        facts.state_since = state_since.wall;
        facts.pending     = static_cast<std::uint32_t>(waiters.size());
        facts.resumes    = resumes;
        auto last_finish = last_abandon;
        {
            std::lock_guard places(ingress.mutex);
            facts.in_flight =
                static_cast<std::uint32_t>(ingress.outstanding) + (turn_taken ? 1U : 0U);
            if (ingress.last_finish && (!last_finish || *ingress.last_finish > *last_finish)) {
                last_finish = ingress.last_finish;
            }
        }
        if (last_finish) {
            facts.seconds_since_last_finish =
                std::chrono::duration<double>(Clock::now() - *last_finish).count();
        }
        return facts;
    }

    // Runtime queries read the live executor, or the readings it left at suspension.
    template <class Result>
    Result read_executor(auto read, auto suspended) {
        std::shared_lock lock(executor_mutex);
        return std::visit(
            [&](const auto& worker) -> Result {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(worker)>,
                                             std::monostate>) {
                    return suspended(readings);
                } else {
                    return read(*worker);
                }
            },
            executor);
    }

    // The executor's last values, with the lanes it is about to evict and every running count
    // emptied, since a drained executor runs nothing.
    void capture_readings() {
        std::visit(
            [&](const auto& worker) {
                if constexpr (!std::is_same_v<std::remove_cvref_t<decltype(worker)>,
                                              std::monostate>) {
                    readings.stats         = worker->runtime_stats();
                    readings.memory        = worker->memory_summary();
                    readings.routing       = worker->expert_routing();
                    readings.adapter_slots = worker->adapter_slot_states();
                    readings.lanes         = worker->slot_states().size();
                }
            },
            executor);
        RuntimeStats& stats         = readings.stats;
        stats.running_requests      = 0;
        stats.prefilling_requests   = 0;
        stats.decode_ready_requests = 0;
        stats.waiting_requests      = 0;
        stats.l1_resident_entries   = 0;
        stats.l1_resident_bytes     = 0;
        for (AdapterSlotState& slot : readings.adapter_slots) { slot.pinned = false; }
    }

    void suspend(bool release_weights) {
        std::lock_guard transition(transition_mutex);
        if (release_weights && load.releasable_weight_bytes == 0) {
            throw std::invalid_argument(
                "the Engine holds no releasable weights (EngineOptions::releasable_weights)");
        }
        CUDA_CHECK(cudaSetDevice(options.device));
        const Instant closed = Instant::now();
        std::optional<EngineStateEvent> entered;
        if (admitting) {
            {
                std::lock_guard lock(wait_mutex);
                admitting = false;
                entered   = enter(EngineState::Suspended, closed);
            }
            // Wait for in-flight submissions, reloads and slot operations before draining.
            { std::unique_lock barrier(admission_mutex); }
            std::visit(
                [](auto& worker) {
                    if constexpr (requires { worker->drain(); }) { worker->drain(); }
                },
                executor);
            {
                std::unique_lock readers(executor_mutex);
                capture_readings();
                executor.emplace<std::monostate>();
            }
            drain_writes();
            // After a sticky fault failed the executor, this and the release below log instead of
            // aborting; the next resume then fails.
            device->synchronize_for_cleanup();
            release_execution();
        }
        if (release_weights && !weights_released) {
            // In-process callers may still read the weights on their own streams.
            if (const cudaError_t err = cudaDeviceSynchronize(); err != cudaSuccess) {
                (void)cudaGetLastError();
                throw CudaError(err,
                                std::string("cudaDeviceSynchronize before releasing weights: ") +
                                    cudaGetErrorName(err));
            }
            visit_target<void>(active, [](auto& instance) {
                if constexpr (requires { instance.model->release_weights(); }) {
                    instance.model->release_weights();
                }
            });
            weights_released = true;
        }
        if (entered) {
            entered->transition_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - closed.steady)
                    .count();
            entered->release_weights = weights_released;
            notify(*entered);
        }
    }

    // A reload on a suspended Engine (under transition_mutex and reload_mutex). No Program exists,
    // so the bank adopts the validated file and empties the adapter's slot; the first request
    // after resume stages the new bytes. L1 lanes were evicted at suspend, and L2/L3 state is
    // scoped by the new fingerprint.
    LoraAdapterInfo reload_suspended(std::size_t index) {
        return visit_target<LoraAdapterInfo>(active, [&](auto& instance) -> LoraAdapterInfo {
            using Target = typename std::remove_cvref_t<decltype(instance)>::Package;
            if constexpr (!Target::supports_lora) {
                throw std::logic_error("target has no LoRA bank");
            } else {
                runtime::lora::Bank& bank = *Target::lora_bank(*instance.model);
                auto replacement          = bank.prepare_reload(index);
                auto info                 = bank.describe(replacement.entry);
                if (replacement.entry.fingerprint == bank.pool()[index].fingerprint) {
                    return info;
                }
                bank.replace_idle(index, replacement);
                {
                    std::unique_lock readers(executor_mutex);
                    for (AdapterSlotState& slot : readings.adapter_slots) {
                        if (slot.adapter == info.name) { slot.adapter.clear(); }
                    }
                }
                std::lock_guard lock(summary_mutex);
                load.lora_adapters[index] = info;
                load.lora_file_bytes      = bank.pool_file_bytes();
                return info;
            }
        });
    }

    void release_execution() noexcept {
        visit_target<void>(active, [](auto& instance) { instance.release(); });
        if (options.use_cuda_graph) { trim_graph_launch_cache(*device); }
        device.reset();
    }

    void resume() {
        std::lock_guard transition(transition_mutex);
        if (admitting) { return; }
        const bool restore_weights = weights_released;
        EngineStateEvent resuming;
        {
            std::lock_guard lock(wait_mutex);
            resuming = enter(EngineState::Resuming, Instant::now());
        }
        notify(resuming);
        try {
            // Any failed CUDA call throws, so resume fails and leaves the Engine suspended, also
            // after a sticky fault failed the previous Program.
            const CudaErrorScope throwing;
            device.emplace(options.device);
            if (restore_weights) {
                visit_target<void>(active, [&](auto& instance) {
                    if constexpr (requires { instance.model->restore_weights(*device); }) {
                        instance.model->restore_weights(*device);
                    }
                });
                weights_released = false;
            }
            visit_target<void>(active, [&](auto& instance) {
                using Target = typename std::remove_cvref_t<decltype(instance)>::Package;
                instance.build(Target::make_sequence_planner(
                                   *device, options, instance.weights_profile, instance.lora),
                               *device, load, runtime::GraphCapture::Deferred);
            });
            bind_executor();
        } catch (...) {
            if (device) { release_execution(); }
            if (restore_weights && !weights_released) {
                visit_target<void>(active, [](auto& instance) {
                    if constexpr (requires { instance.model->release_weights(); }) {
                        instance.model->release_weights();
                    }
                });
                weights_released = true;
            }
            // A failed cudaMalloc also sets this thread's last launch error.
            (void)cudaGetLastError();
            EngineStateEvent failed;
            {
                std::lock_guard lock(wait_mutex);
                failed = enter(EngineState::Suspended, Instant::now());
            }
            failed.release_weights = weights_released;
            notify(failed);
            throw;
        }
        EngineStateEvent serving;
        {
            std::lock_guard lock(wait_mutex);
            admitting       = true;
            waits_cancelled = false;
            ++resumes;
            serving = enter(EngineState::Serving, Instant::now());
        }
        admission_cv.notify_all();
        serving.transition_seconds = serving.previous_seconds;
        notify(serving);
    }

    ~Impl() noexcept {
        executor.emplace<std::monostate>();
        stop_writer();
        if (device) { device->synchronize_for_cleanup(); }
    }

    // Auto-save writer: eviction spills enqueue (path, snapshot) here; one background thread
    // publishes each file with the same write-then-rename discipline as an explicit save.
    struct PendingWrite {
        std::string path;
        runtime::RetainedSessionSnapshot snapshot;
    };

    void enqueue_write(std::string path, runtime::RetainedSessionSnapshot&& snapshot) {
        std::unique_lock lock(writer_mutex);
        if (!writer.joinable()) { writer = std::thread([this] { writer_loop(); }); }
        pending_writes.push_back(PendingWrite{std::move(path), std::move(snapshot)});
        lock.unlock();
        writer_cv.notify_one();
    }

    // Blocks until every enqueued auto-save has been published. Explicit slot operations call
    // this before touching files so a pending write can never be read stale or interleave with
    // a client save of the same path.
    void drain_writes() {
        std::unique_lock lock(writer_mutex);
        writer_cv.wait(lock, [this] { return pending_writes.empty() && !write_in_flight; });
    }

    EngineOptions options;
    std::optional<DeviceContext> device;
    targets::ActiveTarget active;

    // Routing names and kinds never change. The gate covers alias construction through enqueue,
    // not execution. Other adapters and the base remain available while a reload drains.
    std::unique_lock<std::mutex> gate(std::int32_t adapter) {
        if (adapter < 0) { return {}; }
        return std::unique_lock(adapter_gates.at(static_cast<std::size_t>(adapter)));
    }

    std::deque<std::mutex> adapter_gates;
    // The startup adapters, never written: names, kinds and the request-shaping metadata a reload
    // may not change. Their fingerprints are the startup ones; `load` has the current ones.
    std::vector<LoraAdapterInfo> routes;
    std::mutex reload_mutex;
    // Guards load.lora_adapters and load.lora_file_bytes, which reloads rewrite.
    std::mutex summary_mutex;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    std::mutex transition_mutex;
    std::shared_mutex admission_mutex;
    std::atomic<bool> admitting{true};
    bool weights_released = false; // guarded by transition_mutex
    runtime::Ingress ingress;
    std::unique_ptr<cache::ContinuationCache> cache;
    // Suspend and resume replace the executor under the unique lock; runtime queries share it.
    std::shared_mutex executor_mutex;
    Executor executor;

    struct Readings {
        RuntimeStats stats;
        MemorySummary memory;
        ExpertRouting routing;
        std::vector<AdapterSlotState> adapter_slots;
        std::size_t lanes = 0;
    };

    Readings readings; // guarded by executor_mutex

    // Callers waiting for admission while suspended, in arrival order (guarded by wait_mutex).
    std::mutex wait_mutex;
    std::condition_variable admission_cv;
    std::condition_variable demand_cv;
    std::list<std::uint64_t> waiters;
    std::uint64_t next_ticket       = 0;
    std::size_t waiting_submissions = 0;
    bool turn_taken                 = false;
    bool waits_cancelled            = false;
    std::uint64_t resumes           = 0;
    std::optional<std::chrono::steady_clock::time_point> last_abandon;
    // The current state, when it was entered, and the total time spent resuming before it.
    EngineState state = EngineState::Serving;
    Instant state_since;
    std::chrono::steady_clock::duration resuming_total{};

    std::mutex writer_mutex;
    std::condition_variable writer_cv;
    std::deque<PendingWrite> pending_writes;
    bool write_in_flight = false;
    bool writer_stop     = false;
    std::thread writer;

private:
    void writer_loop() {
        std::unique_lock lock(writer_mutex);
        while (true) {
            writer_cv.wait(lock, [this] { return writer_stop || !pending_writes.empty(); });
            if (pending_writes.empty()) { break; }
            PendingWrite item = std::move(pending_writes.front());
            pending_writes.pop_front();
            write_in_flight = true;
            lock.unlock();

            SlotAutoSaveEvent event;
            event.path         = item.path;
            event.tokens       = item.snapshot.tokens;
            event.bytes        = item.snapshot.bytes.size();
            const auto started = std::chrono::steady_clock::now();
            try {
                write_snapshot_file(item.path, item.snapshot.bytes);
            } catch (const std::exception& error) {
                event.error = error.what();
            } catch (...) {
                event.error = "unknown auto-save failure";
            }
            event.seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (options.auto_save_listener) {
                try {
                    options.auto_save_listener(event);
                } catch (...) {}
            }

            lock.lock();
            write_in_flight = false;
            writer_cv.notify_all();
        }
    }

    void stop_writer() noexcept {
        {
            std::scoped_lock lock(writer_mutex);
            writer_stop = true;
        }
        writer_cv.notify_all();
        if (writer.joinable()) {
            try {
                writer.join();
            } catch (...) {}
        }
    }

public:
    static void write_snapshot_file(const std::string& path,
                                    const std::vector<std::uint8_t>& bytes);
};

Engine::Engine(EngineOptions options) {
    try {
        impl_ = std::make_shared<Impl>(std::move(options));
    } catch (...) {
        // A failed load (a startup capture, an allocation) may leave this thread's last error
        // set, and the caller may construct again on the same thread.
        (void)cudaGetLastError();
        throw;
    }
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

void Engine::suspend(bool release_weights) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    impl_->suspend(release_weights);
}

void Engine::resume() {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    impl_->resume();
}

bool Engine::suspended() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return !impl_->admitting;
}

std::uint32_t Engine::demand() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::lock_guard lock(impl_->wait_mutex);
    return static_cast<std::uint32_t>(impl_->waiters.size());
}

bool Engine::wait_demand(std::chrono::milliseconds timeout) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::unique_lock lock(impl_->wait_mutex);
    return impl_->demand_cv.wait_for(lock, timeout, [&] { return !impl_->waiters.empty(); });
}

EngineActivity Engine::activity() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->activity();
}

void Engine::cancel_admission_waits() {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    impl_->cancel_admission_waits();
}

PreparedPrompt Engine::prepare(PromptInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    SamplingMode sampling_mode =
        input.options.enable_thinking ? SamplingMode::Thinking : SamplingMode::NonThinking;
    return visit_target<PreparedPrompt>(
        impl_->active, [&](auto& target) -> PreparedPrompt {
            auto prepared = target.frontend.prepare(std::move(input));
            // A frontend that resolves the thinking mode from more than the switch (Qwen4 maps
            // efforts none and minimal to its non-thinking turn) reports the mode it rendered.
            if constexpr (requires { prepared.sampling_mode(); }) {
                sampling_mode = prepared.sampling_mode();
            }
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target.capacity) {
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   "prepared prompt exceeds Engine context capacity");
            }
            const double seconds = prepared.prepare_seconds();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, seconds, sampling_mode, std::move(prepared)));
        });
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return visit_target<PreparedPrompt>(
        impl_->active, [&](auto& target) -> PreparedPrompt {
            auto prepared =
                target.frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target.capacity) {
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   "prepared prompt exceeds Engine context capacity");
            }
            const double seconds = prepared.prepare_seconds();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, seconds, SamplingMode::Thinking, std::move(prepared)));
        });
}

std::uint32_t Engine::count_tokens(PromptInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return visit_target<std::uint32_t>(impl_->active, [&](auto& target) {
        return target.frontend.count_tokens(std::move(input));
    });
}

PreparedDecision Engine::prepare_decision(DecisionInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (!impl_->load.decisions_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "target '" + impl_->load.target + "' does not serve decisions");
    }
    const auto has_image = [](const std::vector<ContentPart>& parts) {
        return std::ranges::any_of(
            parts, [](const ContentPart& part) { return part.kind == ContentPartKind::Image; });
    };
    if (!impl_->load.decision_images_supported &&
        (std::ranges::any_of(input.state,
                             [&](const DecisionItem& item) { return has_image(item.parts); }) ||
         std::ranges::any_of(input.questions, [&](const DecisionQuestion& question) {
             return has_image(question.instructions);
         }))) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "image decisions are unavailable for this Engine");
    }
    return visit_target<PreparedDecision>(impl_->active, [&](auto& target) -> PreparedDecision {
        using Package = typename std::remove_cvref_t<decltype(target)>::Package;
        if constexpr (!Package::supports_decisions) {
            throw std::logic_error("decision target does not declare decisions");
        } else {
            typename Package::FamilyTypes::DecisionPrompt prepared =
                target.frontend.prepare_decision(input);
            const std::uint32_t capacity = target.capacity;
            const std::uint64_t context  = decision_context_tokens(prepared);
            if (context > capacity) {
                throw DecisionInputError(
                    "decision needs " + std::to_string(context) + " tokens of context (a " +
                    std::to_string(prepared.state_tokens()) + "-token state and its longest " +
                    "question); this server's lanes hold " + std::to_string(capacity));
            }
            return PreparedDecision(std::make_unique<PreparedDecision::Impl>(std::move(prepared)));
        }
    });
}

std::uint32_t Engine::count_text_tokens(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return visit_target<std::uint32_t>(
        impl_->active, [&](auto& target) { return target.frontend.count_text_tokens(text); });
}

PromptCapabilities Engine::prompt_capabilities() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return visit_target<PromptCapabilities>(
        impl_->active, [](auto& target) { return target.frontend.prompt_capabilities(); });
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                std::chrono::steady_clock::time_point pending_deadline,
                                HostInputLease host_input) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }

    struct HostInputGuard {
        PreparedPrompt* prompt;
        HostInputLease* lease;

        ~HostInputGuard() {
            if (static_cast<bool>(*lease)) {
                prompt->impl_.reset();
                lease->reset();
            }
        }
    } host_input_guard{&prompt, &host_input};

    if (options.execution.top_logprobs > kMaxTopLogprobs) {
        throw std::invalid_argument("top_logprobs must be in [0," +
                                    std::to_string(kMaxTopLogprobs) + "]");
    }
    if (options.execution.top_logprobs != 0 && !options.execution.logprobs) {
        throw std::invalid_argument("top_logprobs requires logprobs");
    }
    if (options.execution.logprob_mode != LogprobMode::Model && !options.execution.logprobs) {
        throw std::invalid_argument("a logprob mode requires logprobs");
    }
    if (options.execution.logprobs && !impl_->load.logprobs_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "target '" + impl_->load.target +
                               "' does not publish token log probabilities");
    }
    if (options.execution.return_routes) {
        if (!impl_->load.routes_supported) {
            throw RequestError(RequestErrorKind::Unavailable,
                               "target does not publish expert routes");
        }
        if (options.execution.requested_output_tokens == 0 ||
            prompt.impl_->summary.prompt_tokens >= impl_->options.max_context) {
            throw RequestError(RequestErrorKind::IncompatibleOptions,
                               "return_routes needs at least one output position in context");
        }
    }
    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options), impl_->routes);
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;
    // A sampler-mode score reproduces the draw from the round's logits alone; the token counts a
    // penalty reads at each draw are not part of that, so penalized sampling has no exact score.
    if (resolved_options.execution.logprobs &&
        resolved_options.execution.logprobs->mode == LogprobMode::Sampler &&
        resolved_sampling.temperature > 0.0F &&
        (resolved_sampling.presence_penalty != 0.0F ||
         resolved_sampling.frequency_penalty != 0.0F)) {
        std::ostringstream message;
        message << "sampler-mode logprobs cannot score a request sampled with a presence or "
                   "frequency penalty (resolved presence_penalty "
                << resolved_sampling.presence_penalty << ", frequency_penalty "
                << resolved_sampling.frequency_penalty << "); set both to 0";
        throw RequestError(RequestErrorKind::IncompatibleOptions, message.str());
    }

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prepared prompt exceeds Engine context capacity");
    }
    const double prepare_seconds = prompt.impl_->prepare_seconds;

    auto admission = impl_->admit();
    admission.extend(pending_deadline);
    auto gate = impl_->gate(resolved_options.execution.adapter);
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;

            GenerationResult wait(OutputSink*, const CancellationView& cancellation) {
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate;

        immediate.result.prompt                  = prompt_summary;
        immediate.result.finish_reason           = FinishReason::OutputLimit;
        immediate.result.timings.prepare_seconds = prepare_seconds;
        immediate.result.timings.total_seconds   = prepare_seconds;
        prompt.impl_.reset();
        host_input.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling, admission.wait));
    }

    try {
        return std::visit(
            [&](auto& executor) -> GenerationHandle {
                using Executor = std::remove_cvref_t<decltype(executor)>;
                if constexpr (std::is_same_v<Executor, std::monostate>) {
                    throw std::logic_error("concurrent Engine executor is unavailable");
                } else {
                    using FamilyPrompt =
                        typename std::remove_cvref_t<decltype(*executor)>::PreparedPrompt;
                    auto submission = executor->submit(
                        std::get<FamilyPrompt>(std::move(prompt.impl_->value)), prompt_summary,
                        prepare_seconds, std::move(resolved_options), pending_deadline,
                        std::move(host_input));
                    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                        impl_, std::move(submission), resolved_sampling, admission.wait));
                }
            },
            impl_->executor);
    } catch (const RequestError& error) { admission.rethrow(error); }
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    return submit(std::move(prompt), std::move(options)).wait(sink, cancellation);
}

DecisionHandle Engine::submit_decision(PreparedDecision decision, DecisionOptions options,
                                       std::chrono::steady_clock::time_point pending_deadline,
                                       HostInputLease host_input) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (decision.impl_ == nullptr) { throw std::invalid_argument("PreparedDecision is empty"); }
    if (!impl_->load.decisions_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "target '" + impl_->load.target + "' does not serve decisions");
    }
    if (decision.impl_->read(false,
                             [](const auto& prepared) { return prepared.state.has_media(); }) &&
        !impl_->load.decision_images_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "image decisions are unavailable for this Engine");
    }
    const runtime::ResolvedDecisionOptions resolved{
        .adapter = resolve_adapter(impl_->routes, LoraAdapterKind::Decision, options.adapter),
        .allow_prefix_reuse = options.allow_prefix_reuse,
    };
    auto admission = impl_->admit();
    admission.extend(pending_deadline);
    auto gate = impl_->gate(resolved.adapter);
    try {
        return std::visit(
            [&](auto& executor) -> DecisionHandle {
                using Executor = std::remove_cvref_t<decltype(executor)>;
                if constexpr (std::is_same_v<Executor, std::monostate>) {
                    throw std::logic_error("concurrent Engine executor is unavailable");
                } else {
                    using TargetExecutor = std::remove_cvref_t<decltype(*executor)>;
                    if constexpr (!TargetExecutor::kDecisions) {
                        throw std::logic_error("decision target does not declare decisions");
                    } else {
                        auto submission = executor->submit_decision(
                            std::get<typename TargetExecutor::DecisionPrompt>(
                                std::move(decision.impl_->value)),
                            resolved, std::move(options.adapter), pending_deadline,
                            std::move(host_input));
                        return DecisionHandle(std::make_unique<DecisionHandle::Impl>(
                            impl_, std::move(submission), admission.wait));
                    }
                }
            },
            impl_->executor);
    } catch (const RequestError& error) { admission.rethrow(error); }
}

DecisionResult Engine::decide(PreparedDecision decision, DecisionOptions options,
                              const CancellationView& cancellation) {
    return submit_decision(std::move(decision), std::move(options)).wait(cancellation);
}

PreparedEmbedding Engine::prepare_embedding(EmbeddingInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (!impl_->load.embeddings_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "target '" + impl_->load.target + "' does not serve embeddings");
    }
    if (!impl_->load.embedding_images_supported && runtime::embedding::count_images(input) != 0) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "image embeddings are unavailable for this Engine");
    }
    return visit_target<PreparedEmbedding>(impl_->active, [&](auto& target) -> PreparedEmbedding {
        using Package = typename std::remove_cvref_t<decltype(target)>::Package;
        if constexpr (!Package::supports_embeddings) {
            throw std::logic_error("embedding target does not declare embeddings");
        } else {
            typename Package::FamilyTypes::DecisionPrompt prepared =
                target.frontend.prepare_embedding(input);
            const std::uint32_t capacity = target.capacity;
            const std::uint64_t context  = decision_context_tokens(prepared);
            if (context > capacity) {
                throw DecisionInputError(
                    "embedding needs " + std::to_string(context) + " tokens of context (a " +
                    std::to_string(prepared.state_tokens()) + "-token state and its longest " +
                    "item); this server's lanes hold " + std::to_string(capacity));
            }
            const EmbeddingSummary summary = runtime::embedding::summarize(prepared);
            return PreparedEmbedding(
                std::make_unique<PreparedEmbedding::Impl>(std::move(prepared), summary));
        }
    });
}

EmbeddingHandle Engine::submit_embedding(PreparedEmbedding embedding, EmbeddingOptions options,
                                         std::chrono::steady_clock::time_point pending_deadline,
                                         HostInputLease host_input) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (embedding.impl_ == nullptr) { throw std::invalid_argument("PreparedEmbedding is empty"); }
    if (!impl_->load.embeddings_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "target '" + impl_->load.target + "' does not serve embeddings");
    }
    const EmbeddingSummary summary = embedding.impl_->summary;
    if (summary.images != 0 && !impl_->load.embedding_images_supported) {
        throw RequestError(RequestErrorKind::Unavailable,
                           "image embeddings are unavailable for this Engine");
    }
    const std::int32_t adapter =
        resolve_adapter(impl_->routes, LoraAdapterKind::Embedding, options.adapter);
    // Startup metadata: a reload may not change what shapes a request (Bank::require_reload_fit).
    const LoraAdapterInfo& info = impl_->routes[static_cast<std::size_t>(adapter)];
    const std::uint32_t dimensions =
        runtime::embedding::resolve_dimensions(info, options.dimensions);
    if (summary.longest_item > info.max_item_tokens) {
        throw DecisionInputError("item too long: " + std::to_string(summary.longest_item) +
                                 " tokens (adapter '" + info.name + "' accepts at most " +
                                 std::to_string(info.max_item_tokens) + ")");
    }
    const runtime::ResolvedDecisionOptions resolved{
        .adapter              = adapter,
        .allow_prefix_reuse   = false,
        .readout              = runtime::BranchReadout::Embedding,
        .embedding_dimensions = dimensions,
    };
    auto admission = impl_->admit();
    admission.extend(pending_deadline);
    auto gate = impl_->gate(adapter);
    try {
        return std::visit(
            [&](auto& executor) -> EmbeddingHandle {
                using Executor = std::remove_cvref_t<decltype(executor)>;
                if constexpr (std::is_same_v<Executor, std::monostate>) {
                    throw std::logic_error("concurrent Engine executor is unavailable");
                } else {
                    using TargetExecutor = std::remove_cvref_t<decltype(*executor)>;
                    if constexpr (!TargetExecutor::kEmbeddings) {
                        throw std::logic_error("embedding target does not declare embeddings");
                    } else {
                        auto submission = executor->submit_embedding(
                            std::get<typename TargetExecutor::DecisionPrompt>(
                                std::move(embedding.impl_->value)),
                            resolved, summary, std::move(options.adapter), pending_deadline,
                            std::move(host_input));
                        return EmbeddingHandle(std::make_unique<EmbeddingHandle::Impl>(
                            impl_, std::move(submission), admission.wait));
                    }
                }
            },
            impl_->executor);
    } catch (const RequestError& error) { admission.rethrow(error); }
}

EmbeddingResult Engine::embed(PreparedEmbedding embedding, EmbeddingOptions options,
                              const CancellationView& cancellation) {
    return submit_embedding(std::move(embedding), std::move(options)).wait(cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::lock_guard lock(impl_->summary_mutex);
    return impl_->load;
}

std::span<const WeightObject> Engine::weight_table() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return visit_target<std::span<const WeightObject>>(impl_->active, [](const auto& target) {
        if constexpr (requires { target.model->weight_table(); }) {
            return target.model->weight_table();
        } else {
            return std::span<const WeightObject>{};
        }
    });
}

LoraAdapterInfo Engine::reload_adapter(std::string_view name) {
    if (!impl_) { throw std::logic_error("Engine is moved from"); }
    const auto found = std::ranges::find(impl_->routes, name, &LoraAdapterInfo::name);
    if (found == impl_->routes.end()) {
        throw AdapterReloadError(AdapterReloadFailure::UnknownAdapter,
                                 "unknown LoRA adapter '" + std::string(name) + "'");
    }
    const auto index = static_cast<std::size_t>(found - impl_->routes.begin());
    // A reload never waits for resume. Under transition_mutex the state cannot change: suspended,
    // nothing runs or starts until resume, so it applies at once and the submissions waiting for
    // resume see the new version; serving, the executor lease taken here holds off a suspend
    // until the reload has swapped the weights.
    std::shared_lock<std::shared_mutex> lease;
    {
        std::lock_guard transition(impl_->transition_mutex);
        if (!impl_->admitting) {
            std::lock_guard serialize(impl_->reload_mutex);
            return impl_->reload_suspended(index);
        }
        lease = impl_->try_borrow_executor();
    }
    if (!lease) { throw std::logic_error("serving Engine lent no executor lease"); }
    std::lock_guard serialize(impl_->reload_mutex);
    return std::visit(
        [&](auto& executor) -> LoraAdapterInfo {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(executor)>, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                const auto& bank = executor->lora_bank();
                auto replacement = bank.prepare_reload(index);
                auto info        = bank.describe(replacement.entry);
                if (replacement.entry.fingerprint == bank.pool()[index].fingerprint) {
                    return info;
                }
                auto published = info;
                auto gate      = impl_->gate(static_cast<std::int32_t>(index));
                executor->reload_adapter(static_cast<std::int32_t>(index), replacement);
                std::lock_guard lock(impl_->summary_mutex);
                impl_->load.lora_adapters[index] = std::move(published);
                impl_->load.lora_file_bytes      = bank.pool_file_bytes();
                return info;
            }
        },
        impl_->executor);
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->read_executor<MemorySummary>(
        [](const auto& executor) { return executor.memory_summary(); },
        [](const auto& readings) { return readings.memory; });
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->read_executor<RuntimeStats>(
        [](const auto& executor) { return executor.runtime_stats(); },
        [](const auto& readings) { return readings.stats; });
}

ExpertRouting Engine::expert_routing() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->read_executor<ExpertRouting>(
        [](const auto& executor) { return executor.expert_routing(); },
        [](const auto& readings) { return readings.routing; });
}

// Write-then-rename keeps a torn write from ever shadowing a good snapshot at `path`. The
// staging name embeds the thread id so a concurrent auto-save of the same path never shares a
// temporary file.
void Engine::Impl::write_snapshot_file(const std::string& path,
                                       const std::vector<std::uint8_t>& bytes) {
    std::ostringstream staging_name;
    staging_name << path << ".tmp." << std::this_thread::get_id();
    const std::string staging = staging_name.str();
    {
        std::ofstream file(staging, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        if (!file.good()) {
            file.close();
            (void)std::remove(staging.c_str());
            throw std::invalid_argument("failed to write session snapshot file");
        }
    }
    std::error_code rename_error;
    std::filesystem::rename(staging, path, rename_error);
    if (rename_error) {
        (void)std::remove(staging.c_str());
        throw std::invalid_argument("failed to publish session snapshot file: " +
                                    rename_error.message());
    }
}

SlotSaveResult Engine::save_slot(std::uint32_t lane, const std::string& path,
                                 const std::string& expected_digest) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    auto lease         = impl_->borrow_executor();
    const auto started = std::chrono::steady_clock::now();
    // A pending auto-save of the same path must not land after this explicit save.
    impl_->drain_writes();
    const std::string binding = slot_model_binding(impl_->load);
    runtime::RetainedSessionSnapshot snapshot = std::visit(
        [&](auto& executor) -> runtime::RetainedSessionSnapshot {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->save_retained_lane(lane, binding, expected_digest, path);
            }
        },
        impl_->executor);

    Impl::write_snapshot_file(path, snapshot.bytes);

    SlotSaveResult result;
    result.tokens         = snapshot.tokens;
    result.bytes          = snapshot.bytes.size();
    result.session_digest = std::move(snapshot.session_digest);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

SlotRestoreResult Engine::restore_slot(std::uint32_t lane, const std::string& path) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    auto lease         = impl_->borrow_executor();
    const auto started = std::chrono::steady_clock::now();
    // A restore must read the newest state, including a spill still in the writer queue.
    impl_->drain_writes();

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::invalid_argument("session snapshot file is unavailable");
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) { throw std::invalid_argument("session snapshot file is empty"); }
    std::vector<std::uint8_t> snapshot(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(snapshot.data()), size);
    if (!file.good()) { throw std::invalid_argument("failed to read session snapshot file"); }
    file.close();

    const std::string binding = slot_model_binding(impl_->load);
    auto restored = std::visit(
        [&](auto& executor) -> std::pair<std::uint32_t, std::string> {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->restore_retained_lane(
                    lane, std::span<const std::uint8_t>(snapshot.data(), snapshot.size()),
                    binding, path);
            }
        },
        impl_->executor);

    SlotRestoreResult result;
    result.tokens         = restored.first;
    result.bytes          = snapshot.size();
    result.session_digest = std::move(restored.second);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

std::uint32_t Engine::erase_slot(std::uint32_t lane, const std::string& expected_digest) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    auto lease = impl_->borrow_executor();
    return std::visit(
        [&](auto& executor) -> std::uint32_t {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->erase_retained_lane(lane, expected_digest);
            }
        },
        impl_->executor);
}

std::vector<SlotState> Engine::slot_states() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->read_executor<std::vector<SlotState>>(
        [](const auto& executor) { return executor.slot_states(); },
        [](const auto& readings) { return std::vector<SlotState>(readings.lanes); });
}

std::vector<AdapterSlotState> Engine::adapter_slot_states() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->read_executor<std::vector<AdapterSlotState>>(
        [](const auto& executor) { return executor.adapter_slot_states(); },
        [](const auto& readings) { return readings.adapter_slots; });
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    auto lease = impl_->try_borrow_executor();
    if (!lease) { return; }
    std::visit(
        [](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (!std::is_same_v<Executor, std::monostate>) {
                executor->reset_memory_peaks();
            }
        },
        impl_->executor);
}

} // namespace ninfer
