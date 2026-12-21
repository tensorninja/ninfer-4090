#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include "serve/console_log.h"
#include "serve/inkling_tool_call_parser.h"
#include "serve/tool_call_parser.h"
#include "serve/translate.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

struct MediaInputCapacity {
    std::mutex mutex;
    std::condition_variable cv;
    bool occupied = false;
};

struct MediaInputPermit {
    explicit MediaInputPermit(std::shared_ptr<MediaInputCapacity> owner)
        : capacity(std::move(owner)) {}

    ~MediaInputPermit() {
        {
            std::lock_guard lock(capacity->mutex);
            capacity->occupied = false;
        }
        capacity->cv.notify_one();
    }

    std::shared_ptr<MediaInputCapacity> capacity;
};

namespace {

using Clock                              = std::chrono::steady_clock;
constexpr std::size_t kMaximumMediaItems = 16;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninfer::product::media_acquire::Error& exception,
                                    std::string_view param = "messages") {
    ApiError error;
    error.param   = param;
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 413;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception,
                                      const char* code = "invalid_media") {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

std::size_t media_item_count(const GenerationRequest& request) {
    std::size_t count = 0;
    for (const ChatTurn& message : request.messages) {
        for (const ContentPart& part : message.content) {
            if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) { ++count; }
        }
    }
    return count;
}

// The serving fetch policy shared by every endpoint: data URLs and public HTTP(S) URLs (never a
// private network), within the request deadline and its remaining aggregate media bytes. Errors
// name `param`.
std::vector<std::uint8_t> fetch_media(const ninfer::product::media_acquire::Source& source,
                                      Clock::time_point deadline,
                                      const std::function<bool()>& is_cancelled,
                                      std::size_t& remaining_bytes, std::string_view param) {
    namespace acquire = ninfer::product::media_acquire;
    if (remaining_bytes == 0) {
        throw_media_error(acquire::Error(acquire::ErrorKind::BudgetExceeded,
                                         "request media exceeds aggregate byte limit"),
                          param);
    }
    acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> bytes;
    try {
        bytes = acquire::acquire_bytes(source, policy);
    } catch (const acquire::Error& exception) {
        throw_media_error(exception, param);
    } catch (const std::invalid_argument& exception) {
        throw ApiException({.status  = 400,
                            .type    = "invalid_request_error",
                            .message = exception.what(),
                            .param   = std::string(param),
                            .code    = "invalid_media"});
    }
    remaining_bytes -= bytes.size();
    return bytes;
}

std::string media_source_name(const ninfer::product::media_acquire::Source& source) {
    switch (source.kind) {
    case ninfer::product::media_acquire::SourceKind::Path:
    case ninfer::product::media_acquire::SourceKind::Url:
        return source.value;
    case ninfer::product::media_acquire::SourceKind::Data:
        return "inline-data";
    case ninfer::product::media_acquire::SourceKind::Bytes:
        return "inline-bytes";
    }
    return {};
}

ninfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    ninfer::OwnedMedia media;
    media.bytes = fetch_media(part.source, deadline, is_cancelled, remaining_bytes, "messages");
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.media_type  = part.source.media_type;
    media.source_name = media_source_name(part.source);
    return media;
}

// An OpenAI request's image, acquired under the same policy; errors name its wire path.
ninfer::OwnedMedia acquire_image(const ninfer::product::openai_request::ImageSource& image,
                                 Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    ninfer::OwnedMedia media;
    media.bytes = fetch_media(image.source, deadline, is_cancelled, remaining_bytes, image.param);
    media.kind  = ninfer::MediaKind::Image;
    media.media_type  = image.source.media_type;
    media.source_name = media_source_name(image.source);
    return media;
}

// Throws the Engine's own RequestError for a client gone or a deadline passed before submission
// on the decision route, so its callers map it with their protocol's errors.
void check_submission_control(Clock::time_point deadline,
                              const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) {
        throw ninfer::RequestError(RequestErrorKind::Cancelled,
                                   "client disconnected during preparation");
    }
    if (Clock::now() >= deadline) {
        throw ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired during preparation");
    }
}

[[noreturn]] void throw_request_error(const ninfer::RequestError& exception) {
    ApiError error;
    error.param          = "messages";
    error.message        = exception.what();
    error.reason         = request_error_reason(exception);
    error.suspended_wait = exception.suspended_wait();
    switch (exception.kind()) {
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 413;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    case ninfer::RequestErrorKind::UnknownAdapter:
        error.param  = "model";
        error.status = 404;
        error.code   = "model_not_found";
        break;
    case ninfer::RequestErrorKind::AdapterUnavailable:
        error.param  = "model";
        error.status = 409;
        error.code   = "adapter_unavailable";
        break;
    case ninfer::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case ninfer::RequestErrorKind::IncompatibleOptions:
        error.param  = "logprobs_mode";
        error.status = 400;
        error.code   = "incompatible_options";
        break;
    }
    throw ApiException(std::move(error));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

using ToolParser = std::variant<QwenToolCallStream, InklingToolCallStream, NativeToolCallStream>;

ToolParser make_tool_parser(ToolCallFormat format, const PreparedRequest& prepared,
                            ToolCallEvents* events = nullptr) {
    switch (format) {
    case ToolCallFormat::Qwen:
        return ToolParser(std::in_place_type<QwenToolCallStream>, prepared.tool_parameters,
                          prepared.tool_name_max_length, events);
    case ToolCallFormat::Inkling:
        return ToolParser(std::in_place_type<InklingToolCallStream>, prepared.tool_name_max_length,
                          events);
    case ToolCallFormat::Native:
        return ToolParser(std::in_place_type<NativeToolCallStream>, events);
    }
    throw std::logic_error("unknown tool call format");
}

// Whether a request's output runs through a tool-call stream. A native target publishes parsed
// calls whether or not the request declared tools, so its stream always runs.
bool parses_tool_calls(ToolCallFormat format, const PreparedRequest& prepared) {
    return prepared.tool_capable || format == ToolCallFormat::Native;
}

// Forwards engine output to a StreamSink. A tool-capable request's content runs through the
// incremental tool-call parser, so calls reach the client while the model is still writing them.
class ServiceOutputSink final : public ninfer::OutputSink, private ToolCallEvents {
public:
    ServiceOutputSink(const StreamSink& sink, const PreparedRequest& prepared,
                      ToolCallFormat format)
        : sink_(&sink) {
        if (parses_tool_calls(format, prepared)) {
            tool_stream_.emplace(make_tool_parser(format, prepared, this));
        }
    }

    void publish(ninfer::OutputDelta delta) override {
        if (delta.channel == ninfer::OutputChannel::ToolCall) {
            auto* native =
                tool_stream_ ? std::get_if<NativeToolCallStream>(&*tool_stream_) : nullptr;
            if (native == nullptr) {
                throw std::logic_error("a tool call was published without a native tool format");
            }
            native->call(delta.tool_call);
            return;
        }
        if (delta.text.empty() && delta.logprobs.empty()) { return; }
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text, delta.logprobs); }
        } else if (tool_stream_) {
            std::visit([&](auto& parser) { parser.feed(delta.text, delta.logprobs); },
                       *tool_stream_);
        } else if (sink_->on_content) {
            sink_->on_content(delta.text, delta.logprobs);
        }
    }

    void publish_prompt_progress(ninfer::PromptProgress progress) override {
        if (sink_->on_prompt_progress) { sink_->on_prompt_progress(progress); }
    }

    // Ends the parse of a tool-capable request, publishing whatever the end of output decides.
    ToolCallStreamResult finish_tool_calls() {
        return std::visit([](auto& parser) { return parser.finish(); }, *tool_stream_);
    }

private:
    void content(std::string_view text, std::span<const TokenLogprob> scores) override {
        if (sink_->on_content) { sink_->on_content(std::string(text), scores); }
    }

    void tool_call_begin(std::size_t index, const ToolCall& call) override {
        if (sink_->on_tool_call_begin) { sink_->on_tool_call_begin(index, call); }
    }

    void tool_call_arguments(std::size_t index, std::string_view delta) override {
        if (sink_->on_tool_call_arguments) {
            sink_->on_tool_call_arguments(index, std::string(delta));
        }
    }

    void tool_call_end(std::size_t index, const ToolCall& call) override {
        if (sink_->on_tool_call_end) { sink_->on_tool_call_end(index, call); }
    }

    const StreamSink* sink_ = nullptr;
    std::optional<ToolParser> tool_stream_;
};

} // namespace

ninfer::EngineOptions engine_options(const ServeOptions& options, LoadProgress load_progress) {
    ninfer::EngineOptions result;
    result.artifact_path          = options.artifact_path;
    result.device                 = options.device;
    result.max_context            = options.max_context;
    result.kv_capacity            = options.kv_capacity;
    result.max_concurrency        = options.max_concurrency;
    result.max_pending_requests   = options.max_pending_requests;
    result.pending_timeout_ms     = options.pending_timeout_ms;
    result.merging                = options.merging;
    result.prefill_chunk          = options.prefill_chunk;
    result.prefill_decode_balance = options.prefill_decode_balance;
    result.turn_checkpoint_ring   = options.turn_checkpoint_ring;
    result.auto_save_evicted      = options.auto_save_evicted;
    if (options.auto_save_evicted) {
        result.auto_save_listener = [](const ninfer::SlotAutoSaveEvent& event) {
            if (event.error.empty()) {
                write_console_log(ConsoleLogLevel::Info,
                                  "slot auto-save file=" + event.path +
                                      " n_saved=" + std::to_string(event.tokens) +
                                      " bytes=" + std::to_string(event.bytes));
            } else {
                write_console_log(ConsoleLogLevel::Warning,
                                  "slot auto-save FAILED file=" + event.path + ": " + event.error);
            }
        };
    }
    result.kv_cache                       = options.kv_cache;
    result.prefix_checkpoint_policy       = options.prefix_checkpoint_policy;
    result.continuation_cache             = options.continuation_cache;
    result.vision_mode                    = options.vision_mode;
    result.vision_max_tokens              = options.vision_max_tokens;
    result.use_cuda_graph                 = options.use_cuda_graph;
    result.releasable_weights             = options.releasable_weights;
    result.suspended_admission_timeout_ms = options.suspended_admission_timeout_ms;
    result.lora                           = options.lora;
    result.speculative                    = options.speculative;
    result.repetition_guard               = options.repetition_guard;
    result.load_progress                  = std::move(load_progress);
    return result;
}

GenerationService::GenerationService(ServeOptions options, LoadProgress load_progress)
    : GenerationService(options, std::make_shared<ninfer::Engine>(
                                     engine_options(options, std::move(load_progress)))) {}

GenerationService::GenerationService(ServeOptions options, std::shared_ptr<ninfer::Engine> engine)
    : options_(std::move(options)), engine_(std::move(engine)) {
    if (engine_ == nullptr) { throw std::invalid_argument("GenerationService needs an Engine"); }
    prompt_capabilities_ = engine_->prompt_capabilities();
    const ninfer::LoadSummary load = engine_->load_summary();
    decision_images_supported_     = load.decision_images_supported;
    embedding_images_supported_    = load.embedding_images_supported;
    logprobs_supported_            = load.logprobs_supported;
    vision_mode_                   = load.vision_mode;
    request_capacity_    = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
    media_input_capacity_ = std::make_shared<MediaInputCapacity>();
}

std::shared_ptr<RequestLifetime> GenerationService::acquire_request_lifetime() const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw ninfer::RequestError(RequestErrorKind::Overloaded,
                                       "inference request queue is full");
        }
        ++request_capacity_->active;
    }
    try {
        return std::make_shared<RequestLifetime>(
            request_capacity_, started,
            started + std::chrono::milliseconds(options_.pending_timeout_ms));
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

HostInputLease
GenerationService::acquire_media_input(Clock::time_point deadline,
                                       const std::function<bool()>& is_cancelled) const {
    std::unique_lock lock(media_input_capacity_->mutex);
    while (media_input_capacity_->occupied) {
        if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
        const Clock::time_point now = Clock::now();
        if (now >= deadline) {
            throw_request_error(ninfer::RequestError(
                RequestErrorKind::QueueTimeout,
                "inference request expired while waiting for media preparation"));
        }
        media_input_capacity_->cv.wait_until(
            lock, std::min(deadline, now + std::chrono::milliseconds(10)));
    }
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(
            ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                 "inference request expired while waiting for media preparation"));
    }

    media_input_capacity_->occupied = true;
    lock.unlock();
    try {
        auto permit = std::make_shared<MediaInputPermit>(media_input_capacity_);
        return HostInputLease(std::static_pointer_cast<void>(std::move(permit)));
    } catch (...) {
        {
            std::lock_guard capacity_lock(media_input_capacity_->mutex);
            media_input_capacity_->occupied = false;
        }
        media_input_capacity_->cv.notify_one();
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    PreparedRequest prepared;
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    ninfer::RequestOptions request_options = to_request_options(request, options_, semantics);
    prepared.include_usage                 = request.include_usage;
    prepared.tool_capable                  = request.uses_tools() || request.has_tool_history();
    prepared.tool_name_max_length          = request.tool_name_max_length;
    if (prepared.tool_capable && prompt_capabilities_.tool_call_format == ToolCallFormat::Qwen) {
        prepared.tool_parameters = ToolParameterKinds::from_tools(request.tools);
    }
    prepared.enable_thinking                   = semantics.enable_thinking;
    prepared.preserve_thinking                 = semantics.preserve_thinking;
    prepared.preserve_thinking_semantic_change = request.preserve_thinking_semantic_change;
    prepared.prompt_cache_routing_hint         = request.prompt_cache_routing_hint;
    const std::size_t media_items              = media_item_count(request);
    const bool request_has_media               = media_items != 0;
    if (request_has_media && !media_enabled()) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    if (media_items > kMaximumMediaItems) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::MediaBudgetExceeded,
                                                 "request exceeds the 16-item media limit"));
    }
    HostInputLease host_input;
    try {
        prepared.lifetime = acquire_request_lifetime();
        if (request_has_media) {
            host_input = acquire_media_input(prepared.lifetime->deadline, is_cancelled);
        }
        std::size_t remaining_media_bytes = options_.max_request_bytes;
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                     remaining_media_bytes);
            });
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        ninfer::PreparedPrompt prompt = engine_->prepare(std::move(input));
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              prepared.lifetime->deadline, std::move(host_input));
        prepared.sampling       = prepared.generation.resolved_sampling();
        prepared.suspended_wait = prepared.generation.suspended_wait();
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const std::size_t media_items = media_item_count(request);
    const bool request_has_media  = media_items != 0;
    if (request_has_media && !media_enabled()) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    if (media_items > kMaximumMediaItems) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::MediaBudgetExceeded,
                                                 "request exceeds the 16-item media limit"));
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    HostInputLease host_input;
    if (request_has_media) { host_input = acquire_media_input(deadline, is_cancelled); }
    try {
        std::size_t remaining_media_bytes = options_.max_request_bytes;
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            });
        check_preparation_control(deadline, is_cancelled);
        const int prompt_tokens = static_cast<int>(engine_->count_tokens(std::move(input)));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) {
        output_sink = std::make_unique<ServiceOutputSink>(*sink, prepared,
                                                          prompt_capabilities_.tool_call_format);
    }
    ninfer::OutputSink* public_sink = output_sink.get();
    ninfer::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = ninfer::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }

    ninfer::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const ninfer::RequestError& exception) { throw_request_error(exception); }
    GenerationOutcome outcome;
    outcome.text              = std::move(result.content);
    outcome.reasoning         = std::move(result.reasoning);
    outcome.logprobs          = std::move(result.logprobs);
    outcome.prompt_tokens     = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens = static_cast<int>(result.generated_token_ids.size());
    outcome.reasoning_tokens  = static_cast<int>(result.reasoning_tokens);
    outcome.finish_reason     = result.finish_reason;
    outcome.prompt_token_ids  = std::move(result.prompt_token_ids);
    outcome.token_ids         = std::move(result.generated_token_ids);
    outcome.token_logprobs    = std::move(result.generated_token_logprobs);
    outcome.id_slot           = result.slot;
    outcome.session_digest    = std::move(result.session_digest);

    outcome.metrics.prepare_seconds = prepared.prepare_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds  = result.timings.vision_seconds;
    outcome.metrics.vision_upload_seconds = result.timings.vision_upload_seconds;
    outcome.metrics.encoded_vision_tokens = result.timings.encoded_vision_tokens;
    outcome.metrics.queue_seconds   = result.timings.queue_seconds;
    outcome.metrics.suspended_wait  = result.timings.suspended_wait;
    outcome.metrics.restore_seconds = result.timings.restore_seconds;
    outcome.metrics.publish_seconds = result.timings.publish_seconds;
    outcome.metrics.prefill_seconds = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds  = result.timings.decode_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.continuation                = result.continuation;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);

    if (parses_tool_calls(prompt_capabilities_.tool_call_format, prepared)) {
        // A streamed request was parsed as it was published; the engine's terminal content is
        // the concatenation of those deltas, so a buffered request parses it in one feed. A
        // native target's calls follow all of its content.
        ToolCallStreamResult parsed;
        if (output_sink) {
            parsed = output_sink->finish_tool_calls();
        } else {
            ToolParser parser = make_tool_parser(prompt_capabilities_.tool_call_format, prepared);
            parsed            = std::visit(
                [&](auto& stream) {
                    stream.feed(outcome.text, outcome.logprobs);
                    if constexpr (std::is_same_v<std::decay_t<decltype(stream)>,
                                                 NativeToolCallStream>) {
                        for (const ninfer::ToolCall& call : result.tool_calls) {
                            stream.call(call);
                        }
                    }
                    return stream.finish();
                },
                parser);
        }
        outcome.text                      = std::move(parsed.content);
        std::erase_if(outcome.logprobs,
                      [](const auto& entry) { return entry.channel == OutputChannel::Content; });
        outcome.logprobs.insert(outcome.logprobs.end(),
                                std::make_move_iterator(parsed.logprobs.begin()),
                                std::make_move_iterator(parsed.logprobs.end()));
        outcome.tool_calls                = std::move(parsed.tool_calls);
        outcome.tool_call_discarded_bytes = parsed.discarded_bytes;
    }
    return outcome;
}

PreparedDecisionRequest GenerationService::prepare_decision(ninfer::DecisionInput input,
                                                            std::string adapter) const {
    PreparedDecisionRequest prepared;
    prepared.lifetime = acquire_request_lifetime();
    return submit_decision(std::move(prepared), std::move(input), std::move(adapter), {}, {});
}

PreparedDecisionRequest
GenerationService::prepare_decision(product::openai_decisions::Input input, std::string adapter,
                                    std::function<bool()> is_cancelled) const {
    if (!input.images.empty() && !decision_images_supported_) {
        throw ApiException({.status  = 400,
                            .type    = "invalid_request_error",
                            .message = "Vision is disabled for decisions on this server",
                            .param   = "input",
                            .code    = "vision_disabled"});
    }
    PreparedDecisionRequest prepared;
    prepared.lifetime = acquire_request_lifetime();
    HostInputLease host_input;
    if (!input.images.empty()) {
        host_input = acquire_media_input(prepared.lifetime->deadline, is_cancelled);
    }
    std::size_t remaining_bytes = options_.max_request_bytes;
    DecisionInput owned         = product::openai_decisions::to_decision_input(
        std::move(input), [&](const product::openai_request::ImageSource& image) {
            return acquire_image(image, prepared.lifetime->deadline, is_cancelled, remaining_bytes);
        });
    return submit_decision(std::move(prepared), std::move(owned), std::move(adapter),
                           std::move(host_input), is_cancelled);
}

PreparedDecisionRequest
GenerationService::submit_decision(PreparedDecisionRequest prepared, ninfer::DecisionInput input,
                                   std::string adapter, HostInputLease host_input,
                                   const std::function<bool()>& is_cancelled) const {
    check_submission_control(prepared.lifetime->deadline, is_cancelled);
    ninfer::PreparedDecision decision = engine_->prepare_decision(std::move(input));
    check_submission_control(prepared.lifetime->deadline, is_cancelled);
    prepared.summary = decision.summary();
    prepared.prepare_seconds =
        std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
    prepared.decision = engine_->submit_decision(
        std::move(decision),
        ninfer::DecisionOptions{.adapter            = std::move(adapter),
                                .allow_prefix_reuse = options_.allow_prefix_reuse},
        prepared.lifetime->deadline, std::move(host_input));
    prepared.suspended_wait = prepared.decision.suspended_wait();
    return prepared;
}

ninfer::DecisionResult GenerationService::decide(PreparedDecisionRequest& prepared,
                                                 std::function<bool()> is_cancelled) {
    ninfer::CancellationView cancellation;
    if (is_cancelled) { cancellation = ninfer::CancellationView(std::move(is_cancelled)); }
    return prepared.decision.wait(cancellation);
}

PreparedEmbeddingRequest
GenerationService::prepare_embedding(product::openai_embeddings::Input input, std::string adapter,
                                     std::uint32_t dimensions,
                                     std::function<bool()> is_cancelled) const {
    if (!input.images.empty() && !embedding_images_supported_) {
        throw ApiException({.status  = 400,
                            .type    = "invalid_request_error",
                            .message = "Vision is disabled for embeddings on this server",
                            .param   = "input",
                            .code    = "vision_disabled"});
    }
    PreparedEmbeddingRequest prepared;
    prepared.lifetime                = acquire_request_lifetime();
    const Clock::time_point deadline = prepared.lifetime->deadline;
    HostInputLease host_input;
    if (!input.images.empty()) { host_input = acquire_media_input(deadline, is_cancelled); }
    std::size_t remaining_bytes = options_.max_request_bytes;
    EmbeddingInput owned        = product::openai_embeddings::to_embedding_input(
        std::move(input), [&](const product::openai_request::ImageSource& image) {
            return acquire_image(image, deadline, is_cancelled, remaining_bytes);
        });
    check_submission_control(deadline, is_cancelled);
    ninfer::PreparedEmbedding embedding = engine_->prepare_embedding(std::move(owned));
    check_submission_control(deadline, is_cancelled);
    prepared.summary = embedding.summary();
    prepared.prepare_seconds =
        std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
    prepared.embedding = engine_->submit_embedding(
        std::move(embedding),
        ninfer::EmbeddingOptions{.adapter = std::move(adapter), .dimensions = dimensions}, deadline,
        std::move(host_input));
    prepared.suspended_wait = prepared.embedding.suspended_wait();
    return prepared;
}

ninfer::EmbeddingResult GenerationService::embed(PreparedEmbeddingRequest& prepared,
                                                 std::function<bool()> is_cancelled) {
    ninfer::CancellationView cancellation;
    if (is_cancelled) { cancellation = ninfer::CancellationView(std::move(is_cancelled)); }
    return prepared.embedding.wait(cancellation);
}

void GenerationService::warmup() {
    try {
        GenerationRequest request;
        ChatTurn turn;
        turn.role = "user";
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = "hi";
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens       = 4;
        request.max_tokens_set   = true;
        PreparedRequest prepared = prepare(request);
        run(prepared, nullptr);
    } catch (const std::exception& exception) {
        write_console_log(ConsoleLogLevel::Warning,
                          std::string("warmup failed (continuing): ") + exception.what());
    }

    // A decision's branch passes reach prefill routes the short chat warmup never does: one pass
    // per GEMM width class (up to 128, 129 to 256, and from 257 columns) plus the segmented
    // mixers and the pointer head. One cold decision per class loads those modules here instead
    // of inside the first request. The kernels do not depend on the adapter, so one suffices.
    const ninfer::LoadSummary summary = load_summary();
    const auto& adapters              = summary.lora_adapters;
    const auto first                  = [&](ninfer::LoraAdapterKind kind) {
        return std::find_if(adapters.begin(), adapters.end(),
                                             [&](const auto& adapter) { return adapter.kind == kind; });
    };
    const auto words = [](std::size_t count) {
        std::string text;
        text.reserve(2 * count);
        for (std::size_t word = 0; word < count; ++word) { text += " a"; }
        return text;
    };
    // Embeddings run the same width classes, then the embedding head.
    const auto embedding = first(ninfer::LoraAdapterKind::Embedding);
    if (embedding != adapters.end()) {
        try {
            for (const std::size_t count : {56U, 184U, 504U}) {
                if (count + 8 > embedding->max_item_tokens) { break; }
                ninfer::EmbeddingInput input;
                input.instruction = embedding->default_instruction;
                input.items.push_back({.parts = {{.text = words(count)}}});
                std::optional<ninfer::PreparedEmbedding> prepared;
                try {
                    prepared.emplace(engine_->prepare_embedding(std::move(input)));
                } catch (const ninfer::DecisionInputError&) { break; }
                (void)engine_->embed(std::move(*prepared),
                                     ninfer::EmbeddingOptions{.adapter = embedding->name});
            }
        } catch (const std::exception& exception) {
            write_console_log(ConsoleLogLevel::Warning,
                              std::string("embedding warmup failed (continuing): ") +
                                  exception.what());
        }
    }
    const auto decision = first(ninfer::LoraAdapterKind::Decision);
    if (decision == adapters.end()) { return; }
    try {
        for (const std::size_t count : {56U, 184U, 504U}) {
            ninfer::DecisionInput input;
            input.state.push_back(
                {.kind = ninfer::DecisionItemKind::User, .parts = {{.text = "warmup"}}});
            ninfer::DecisionQuestion question;
            question.instructions.push_back({.text = words(count)});
            question.options = {"yes", "no"};
            input.questions.push_back(std::move(question));
            (void)engine_->decide(engine_->prepare_decision(std::move(input)),
                                  ninfer::DecisionOptions{.adapter            = decision->name,
                                                          .allow_prefix_reuse = false});
        }
    } catch (const std::exception& exception) {
        write_console_log(ConsoleLogLevel::Warning,
                          std::string("decision warmup failed (continuing): ") + exception.what());
    }
}

} // namespace ninfer::serve
