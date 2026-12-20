#include "serve/http_server.h"

#include "product/systemone/answers.h"
#include "product/systemone/request.h"
#include "serve/anthropic_schema.h"
#include "serve/console_log.h"
#include "serve/openai_schema.h"
#include "serve/request_log.h"
#include "serve/responses_schema.h"
#include "serve/slot_files.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

// Records retained for replay to a newly connected /events reader. At the default 5s reporting
// interval this is roughly the last forty minutes of throughput samples interleaved with the
// request records from the same window - enough for a dashboard opened mid-run to draw a
// populated chart immediately rather than starting blank.
constexpr std::size_t kEventReplayCapacity = 512;

// SSE keepalive period. Also bounds how long a writer blocks before re-testing that its socket is
// still writable, which is how a closed browser tab is noticed on an idle server.
constexpr std::chrono::milliseconds kEventKeepalive{15000};

std::string format_seconds(double seconds) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f", seconds);
    return text;
}

nlohmann::json arena_json(const ninfer::ArenaMemorySummary& arena) {
    return {{"capacity_bytes", arena.capacity_bytes},
            {"used_bytes", arena.used_bytes},
            {"peak_used_bytes", arena.peak_used_bytes}};
}

const char* slot_work_name(ninfer::SlotWork work) {
    switch (work) {
    case ninfer::SlotWork::None:
        return "none";
    case ninfer::SlotWork::Generation:
        return "generation";
    case ninfer::SlotWork::Decision:
        return "decision";
    case ninfer::SlotWork::Embedding:
        return "embedding";
    }
    return "unknown";
}

nlohmann::json gpu_json(const GpuTelemetry& gpu, const ServerEnergyTotals& energy) {
    if (!gpu.available) { return {{"available", false}, {"error", gpu.error}}; }
    // Null where the board implements no cumulative energy counter. Many GeForce parts do not, and
    // a zero there would be indistinguishable from a board that drew nothing.
    nlohmann::json energy_joules_total = nlohmann::json(nullptr);
    nlohmann::json server_energy       = nlohmann::json(nullptr);
    nlohmann::json idle_watts          = nlohmann::json(nullptr);
    if (gpu.energy_available) { energy_joules_total = gpu.energy_joules_total; }
    if (energy.available) {
        server_energy = energy.board_joules_total;
        idle_watts    = energy.idle_watts;
    }
    return {{"available", true},
            {"name", gpu.name},
            {"uuid", gpu.uuid},
            {"driver_version", gpu.driver_version},
            {"temperature_c", gpu.temperature_c},
            {"fan_percent", gpu.fan_percent},
            {"power_watts", gpu.power_watts},
            {"power_limit_watts", gpu.power_limit_watts},
            {"energy_available", gpu.energy_available},
            {"energy_joules_total", energy_joules_total},
            {"server_energy_joules", server_energy},
            {"idle_watts", idle_watts},
            {"utilization_gpu_percent", gpu.utilization_gpu_percent},
            {"utilization_memory_percent", gpu.utilization_memory_percent},
            {"sm_clock_mhz", gpu.sm_clock_mhz},
            {"sm_clock_max_mhz", gpu.sm_clock_max_mhz},
            {"memory_clock_mhz", gpu.memory_clock_mhz},
            {"memory_used_bytes", gpu.memory_used_bytes},
            {"memory_total_bytes", gpu.memory_total_bytes},
            {"pcie_rx_bytes_per_second", gpu.pcie_rx_bytes_per_second},
            {"pcie_tx_bytes_per_second", gpu.pcie_tx_bytes_per_second},
            {"throttle_reasons", gpu.throttle_reasons}};
}

// One SSE frame carrying a complete request-log record. The record's own `event` field names the
// frame so a browser can attach one listener per record type.
std::string event_frame(std::string_view event, std::string_view payload) {
    std::string frame;
    frame.reserve(payload.size() + event.size() + 16);
    frame += "event: ";
    frame += event;
    frame += "\ndata: ";
    frame += payload;
    frame += "\n\n";
    return frame;
}

// The `model` a request body names, for the record of a request whose submission failed before
// its service returned the parsed request; empty when the body names none.
std::string body_model(const std::string& body) {
    const nlohmann::json parsed = nlohmann::json::parse(body, nullptr, false);
    if (!parsed.is_object()) { return {}; }
    const auto model = parsed.find("model");
    return model != parsed.end() && model->is_string() ? model->get<std::string>() : std::string();
}

bool waited_for_resume(const ninfer::SuspendedWait& wait, const std::string& reason) {
    return wait.seconds() > 0.0 || !reason.empty();
}

nlohmann::json engine_json(const ninfer::EngineActivity& activity) {
    return {{"state", engine_state_name(activity.state)},
            {"state_since_unix_ms", unix_ms(activity.state_since)},
            {"in_flight", activity.in_flight},
            {"pending", activity.pending},
            {"seconds_since_last_finish", activity.seconds_since_last_finish
                                              ? nlohmann::json(*activity.seconds_since_last_finish)
                                              : nlohmann::json(nullptr)},
            {"resumes", activity.resumes}};
}

// Paths owned by the API. Everything else, under --web-dir, belongs to the dashboard's own
// client-side router and resolves to the application shell.
bool is_api_path(const std::string& path) {
    static constexpr std::string_view kPrefixes[] = {"/v1/",      "/typesafe/", "/slots",
                                                     "/metrics",  "/health",    "/telemetry",
                                                     "/experts", "/events"};
    for (const std::string_view prefix : kPrefixes) {
        if (path.rfind(prefix, 0) == 0) { return true; }
    }
    return false;
}

// The TypeSafe API's base path, where the System One routes live. Every response under it, errors
// included, speaks FastAPI's {"detail": ...} shape and carries x-typesafe-request-id.
bool is_typesafe_path(const std::string& path) { return path.rfind("/typesafe/", 0) == 0; }

void ensure_typesafe_request_id(const httplib::Request& req, httplib::Response& res) {
    if (!is_typesafe_path(req.path) || res.has_header("x-typesafe-request-id")) { return; }
    const std::string incoming = req.get_header_value("x-typesafe-request-id");
    res.set_header("x-typesafe-request-id",
                   incoming.empty() ? new_typesafe_request_id() : incoming);
}

// A System One failure as FastAPI renders an HTTPException. The TypeSafe SDK retries 408, 429 and
// 5xx and reads retry-after-ms and retry-after.
void write_systemone_error(httplib::Response& res, int status,
                           const nlohmann::ordered_json& detail) {
    std::string body;
    try {
        body = product::systemone::error_body(detail);
    } catch (const std::exception&) {
        // A validation error echoing a non-finite number: FastAPI fails rendering it too.
        status = 500;
        body   = product::systemone::error_body("Internal Server Error");
    }
    res.status = status;
    if (status == 429 || status == 503) {
        res.set_header("Retry-After", "1");
        res.set_header("retry-after-ms", "1000");
    }
    res.set_content(std::move(body), "application/json");
}

// The detail of a status the server answers without a route, as Starlette words it ("Not Found"
// for an unknown path).
std::string systemone_status_detail(int status) {
    if (status == 413) { return "request body exceeds the configured payload limit"; }
    return httplib::status_message(status);
}

std::string_view record_event_name(const std::string& record) {
    // The formatters emit sorted keys, so `"event":"<name>"` is a stable substring. Parsing the
    // whole record again only to recover its type would double the cost of every frame.
    const std::size_t key = record.find("\"event\":\"");
    if (key == std::string::npos) { return "message"; }
    const std::size_t begin = key + 9;
    const std::size_t end   = record.find('"', begin);
    if (end == std::string::npos) { return "message"; }
    return std::string_view(record).substr(begin, end - begin);
}

struct StreamingRequest {
    explicit StreamingRequest(PreparedRequest request) : prepared(std::move(request)) {}

    PreparedRequest prepared;
    std::atomic<bool> cancelled{false};
    bool started = false;
};

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

void write_stream_item(httplib::DataSink& sink, StreamingRequest& request,
                       const std::string& item) {
    if (request.cancelled.load(std::memory_order_acquire) ||
        (sink.is_writable && !sink.is_writable()) || !sink.write(item.data(), item.size())) {
        request.cancelled.store(true, std::memory_order_release);
        throw ClientDisconnected();
    }
}

void write_stream_items(httplib::DataSink& sink, StreamingRequest& request,
                        const std::vector<std::string>& items) {
    for (const std::string& item : items) { write_stream_item(sink, request, item); }
}

void set_owned_content(httplib::Response& response, std::string body,
                       std::shared_ptr<RequestLifetime> lifetime) {
    response.set_content(std::move(body), "application/json");
    response.hold_resource(std::move(lifetime));
}

ApiError public_internal_error() {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = "Internal server error.";
    return error;
}

ApiError public_error(ApiError error) {
    return error.status == 500 ? public_internal_error() : std::move(error);
}

// CompletionUsage carrying the engine's measured phase timings, so the OpenAI
// schema layer can emit the llama.cpp-compatible `timings` block (llama-swap
// derives Prefill/Decode rates and draft stats from it).
CompletionUsage usage_with_timings(const GenerationOutcome& outcome) {
    CompletionUsage usage;
    usage.prompt_tokens     = outcome.prompt_tokens;
    usage.completion_tokens = outcome.completion_tokens;
    usage.has_timings       = true;
    usage.prefill_seconds   = outcome.metrics.prefill_seconds;
    usage.decode_seconds    = outcome.metrics.decode_seconds;
    usage.ttft_seconds      = outcome.metrics.ttft_seconds;
    usage.cache_hit_tokens  = outcome.metrics.prefix_cache_hit_tokens;
    usage.cache_write_tokens = outcome.metrics.continuation.cache_write_tokens;
    usage.draft_tokens      = outcome.metrics.speculative_draft_tokens;
    usage.accepted_tokens   = outcome.metrics.speculative_accepted_tokens;
    usage.id_slot           = outcome.id_slot;
    usage.session_digest    = outcome.session_digest;
    return usage;
}

void write_error(httplib::Response& res, const ApiError& error) {
    const ApiError rendered = public_error(error);
    res.status              = rendered.status;
    if (rendered.status == 429 || rendered.status == 503) {
        res.set_header("Retry-After", "1");
        res.set_header("retry-after-ms", "1000");
    }
    res.set_content(make_error_body(rendered), "application/json");
}

// Anthropic-shaped error body ({"type":"error","error":{...}}), used by the
// /v1/messages endpoints so Claude clients see the error format they expect.
void write_messages_error(httplib::Response& res, const ApiError& error) {
    const ApiError rendered = public_error(error);
    res.status              = rendered.status;
    if (rendered.status == 429 || rendered.status == 503) { res.set_header("Retry-After", "1"); }
    res.set_content(make_messages_error_body(rendered), "application/json");
}

void write_exception(httplib::Response& res) { write_error(res, public_internal_error()); }

void ensure_request_id(httplib::Response& response) {
    if (!response.has_header("x-request-id")) {
        static const std::string process_prefix = new_response_item_id("req");
        static std::atomic<std::uint64_t> sequence{0};
        response.set_header("x-request-id", process_prefix + "_" + std::to_string(++sequence));
    }
}

std::string sse_error_event(const ApiError& error) {
    return "data: " + make_error_body(error) + "\n\n";
}

// Reconcile the executor's per-unit power integration against the board's own energy counter.
//
// The counter is exact; the split is not, because the board refreshes power at roughly 50 Hz and a
// decode round is shorter than that. Time no execution unit claimed is priced at the measured idle
// baseline, and whatever remains is reported as a residual so a consumer can decide whether the
// split is trustworthy instead of being handed a number with its error hidden inside it.
IntervalEnergy reconcile_interval_energy(const ninfer::RuntimeStats& previous,
                                         const ninfer::RuntimeStats& current,
                                         double interval_seconds,
                                         const BoardEnergySample& board_energy) {
    IntervalEnergy energy;
    if (!board_energy.available || interval_seconds <= 0.0) { return energy; }
    const auto monotonic_double = [](double before, double after) {
        return after >= before ? after - before : after;
    };
    energy.available        = true;
    energy.board_joules     = board_energy.joules;
    energy.prefill_joules   = monotonic_double(previous.prefill_energy_joules,
                                               current.prefill_energy_joules);
    energy.decode_joules    = monotonic_double(previous.decode_energy_joules,
                                               current.decode_energy_joules);
    energy.accounted_seconds = monotonic_double(previous.energy_accounted_seconds,
                                                current.energy_accounted_seconds);
    energy.idle_watts        = board_energy.idle_watts;

    const double unaccounted_seconds =
        std::max(0.0, interval_seconds - energy.accounted_seconds);
    energy.idle_joules = energy.idle_watts * unaccounted_seconds;
    energy.residual_joules =
        energy.board_joules - energy.prefill_joules - energy.decode_joules - energy.idle_joules;
    energy.residual_fraction =
        energy.board_joules > 0.0 ? energy.residual_joules / energy.board_joules : 0.0;
    return energy;
}

ThroughputReport make_throughput_report_impl(const ninfer::RuntimeStats& previous,
                                              const ninfer::RuntimeStats& current,
                                              double interval_seconds,
                                              const BoardEnergySample& board_energy) {
    ninfer::RuntimeStats delta;
    const auto monotonic_delta = [](std::uint64_t before, std::uint64_t after) {
        return after >= before ? after - before : after;
    };
#define NINFER_DELTA(field) delta.field = monotonic_delta(previous.field, current.field)
    NINFER_DELTA(continuation_lookup_hits);
    NINFER_DELTA(continuation_lookup_misses);
    NINFER_DELTA(continuation_preflight_rejections);
    NINFER_DELTA(continuation_restore_failures);
    NINFER_DELTA(continuation_restore_deferrals);
    NINFER_DELTA(continuation_l1_restore_successes);
    NINFER_DELTA(continuation_l2_restore_successes);
    NINFER_DELTA(continuation_l3_restore_successes);
    NINFER_DELTA(continuation_l1_restored_tokens);
    NINFER_DELTA(continuation_l2_restored_tokens);
    NINFER_DELTA(continuation_l3_restored_tokens);
    NINFER_DELTA(continuation_l1_restored_bytes);
    NINFER_DELTA(continuation_l2_restored_bytes);
    NINFER_DELTA(continuation_l3_restored_bytes);
    NINFER_DELTA(continuation_l2_evictions);
    NINFER_DELTA(continuation_l2_evicted_bytes);
    NINFER_DELTA(continuation_l3_evictions);
    NINFER_DELTA(continuation_l3_evicted_bytes);
    NINFER_DELTA(continuation_session_restores);
    NINFER_DELTA(continuation_stable_prefix_restores);
    NINFER_DELTA(continuation_miss_disabled);
    NINFER_DELTA(continuation_miss_no_alias);
    NINFER_DELTA(continuation_miss_not_attempted);
    NINFER_DELTA(continuation_miss_entry_unavailable_or_corrupt);
    NINFER_DELTA(continuation_miss_not_deeper);
    NINFER_DELTA(continuation_miss_preflight_rejected);
    NINFER_DELTA(continuation_miss_rollback_conflict);
    NINFER_DELTA(continuation_miss_no_lane);
    NINFER_DELTA(continuation_miss_restore_failed);
    NINFER_DELTA(continuation_l2_lookup_microseconds);
    NINFER_DELTA(continuation_l2_lookup_operations);
    NINFER_DELTA(continuation_l3_lookup_microseconds);
    NINFER_DELTA(continuation_l3_lookup_operations);
    NINFER_DELTA(continuation_preflight_microseconds);
    NINFER_DELTA(continuation_preflight_operations);
    NINFER_DELTA(continuation_l2_restore_microseconds);
    NINFER_DELTA(continuation_l2_restore_operations);
    NINFER_DELTA(continuation_l3_restore_microseconds);
    NINFER_DELTA(continuation_l3_restore_operations);
    NINFER_DELTA(continuation_l2_admission_microseconds);
    NINFER_DELTA(continuation_l2_admission_operations);
    NINFER_DELTA(continuation_export_microseconds);
    NINFER_DELTA(continuation_export_operations);
    NINFER_DELTA(continuation_l3_persistence_microseconds);
    NINFER_DELTA(continuation_l3_persistence_operations);
    NINFER_DELTA(continuation_publication_successes);
    NINFER_DELTA(continuation_publication_failures);
    NINFER_DELTA(continuation_publication_superseded);
    NINFER_DELTA(continuation_publication_coalesced);
    NINFER_DELTA(continuation_publication_failed_capacity);
    NINFER_DELTA(continuation_publication_failed_evicted);
    NINFER_DELTA(continuation_publication_failed_alias_moved);
    NINFER_DELTA(continuation_publication_failed_lineage);
    NINFER_DELTA(continuation_publication_failed_error);
    NINFER_DELTA(continuation_persistence_queued);
    NINFER_DELTA(continuation_persistence_coalesced);
    NINFER_DELTA(continuation_persistence_successes);
    NINFER_DELTA(continuation_persistence_failures);
    NINFER_DELTA(l1_evictions);
    NINFER_DELTA(l1_demotions);
    NINFER_DELTA(kv_restore_reclaimed_lanes);
    NINFER_DELTA(kv_growth_attempts);
    NINFER_DELTA(kv_growth_forced_spills);
    NINFER_DELTA(kv_growth_curtailed);
    NINFER_DELTA(continuation_restore_failed_kv_reservation);
    NINFER_DELTA(continuation_restore_failed_verify_depth);
    NINFER_DELTA(continuation_restore_failed_inventory);
    NINFER_DELTA(continuation_restore_failed_metadata);
    NINFER_DELTA(continuation_restore_failed_decode);
    NINFER_DELTA(continuation_restore_failed_lane);
    NINFER_DELTA(admission_rejected_overloaded);
    NINFER_DELTA(admission_rejected_queue_timeout);
    NINFER_DELTA(admitted_requests);
    NINFER_DELTA(lora_stages);
    NINFER_DELTA(lora_slot_waits);
#undef NINFER_DELTA
    delta.queue_seconds_total = current.queue_seconds_total >= previous.queue_seconds_total
                                    ? current.queue_seconds_total - previous.queue_seconds_total
                                    : current.queue_seconds_total;
    delta.continuation_restore_successes = delta.continuation_l1_restore_successes +
                                             delta.continuation_l2_restore_successes +
                                             delta.continuation_l3_restore_successes;
    delta.continuation_restored_tokens = delta.continuation_l1_restored_tokens +
                                          delta.continuation_l2_restored_tokens +
                                          delta.continuation_l3_restored_tokens;
    delta.continuation_restored_bytes = delta.continuation_l1_restored_bytes +
                                         delta.continuation_l2_restored_bytes +
                                         delta.continuation_l3_restored_bytes;
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            monotonic_delta(previous.computed_prefill_tokens, current.computed_prefill_tokens),
        .decision_prefill_tokens =
            monotonic_delta(previous.decision_prefill_tokens, current.decision_prefill_tokens),
        .embedding_prefill_tokens =
            monotonic_delta(previous.embedding_prefill_tokens, current.embedding_prefill_tokens),
        .committed_decode_tokens =
            monotonic_delta(previous.committed_decode_tokens, current.committed_decode_tokens),
        .decode_rounds     = monotonic_delta(previous.decode_rounds, current.decode_rounds),
        .decode_row_rounds = monotonic_delta(previous.decode_row_rounds, current.decode_row_rounds),
        .energy    = reconcile_interval_energy(previous, current, interval_seconds, board_energy),
        .scheduler = current,
        .continuation_delta = delta,
    };
}

bool report_has_activity_impl(const ThroughputReport& report) noexcept {
    const auto& delta = report.continuation_delta;
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
            report.decode_rounds != 0 || report.scheduler.running_requests != 0 ||
            report.scheduler.waiting_requests != 0 ||
            delta.continuation_l1_restore_successes != 0 ||
            delta.continuation_l2_restore_successes != 0 ||
            delta.continuation_l3_restore_successes != 0 ||
            delta.continuation_lookup_hits != 0 || delta.continuation_lookup_misses != 0 ||
            delta.continuation_preflight_rejections != 0 ||
            delta.continuation_restore_failures != 0 ||
            delta.continuation_miss_disabled != 0 || delta.continuation_miss_no_alias != 0 ||
            delta.continuation_miss_not_attempted != 0 || delta.admitted_requests != 0 ||
            delta.admission_rejected_overloaded != 0 ||
            delta.admission_rejected_queue_timeout != 0 ||
            delta.continuation_miss_entry_unavailable_or_corrupt != 0 ||
            delta.continuation_miss_not_deeper != 0 ||
            delta.continuation_miss_preflight_rejected != 0 ||
            delta.continuation_miss_rollback_conflict != 0 ||
            delta.continuation_miss_no_lane != 0 ||
            delta.continuation_miss_restore_failed != 0 ||
            delta.continuation_l2_lookup_operations != 0 ||
            delta.continuation_l3_lookup_operations != 0 ||
            delta.continuation_preflight_operations != 0 ||
            delta.continuation_l2_restore_operations != 0 ||
            delta.continuation_l3_restore_operations != 0 ||
            delta.continuation_l2_admission_operations != 0 ||
            delta.continuation_export_operations != 0 ||
            delta.continuation_l3_persistence_operations != 0 ||
            delta.continuation_publication_successes != 0 ||
            delta.continuation_publication_failures != 0 ||
            delta.continuation_publication_superseded != 0 ||
            delta.continuation_persistence_queued != 0 ||
            delta.continuation_persistence_coalesced != 0 ||
            delta.continuation_persistence_successes != 0 ||
            delta.continuation_persistence_failures != 0 || delta.l1_evictions != 0 ||
            delta.l1_demotions != 0 || delta.kv_growth_forced_spills != 0 ||
            delta.kv_growth_curtailed != 0;
}

TokenTrace token_trace(const GenerationOutcome& outcome, bool scored) {
    return {.prompt_token_ids = outcome.prompt_token_ids,
            .token_ids        = outcome.token_ids,
            .scored           = scored,
            .token_logprobs   = outcome.token_logprobs};
}

// A turn hands control to the client only when every call it announced completed; a call the
// output cut short reports the engine's reason ("length"), as OpenAI does.
const char* chat_finish_reason(const GenerationOutcome& outcome) {
    return tool_calls_completed(outcome.tool_calls) ? "tool_calls"
                                                    : finish_reason_wire(outcome.finish_reason);
}

} // namespace

ThroughputReport make_throughput_report(const ninfer::RuntimeStats& previous,
                                        const ninfer::RuntimeStats& current,
                                        double interval_seconds,
                                        const BoardEnergySample& board_energy) {
    return make_throughput_report_impl(previous, current, interval_seconds, board_energy);
}

bool throughput_report_has_activity(const ThroughputReport& report) noexcept {
    return report_has_activity_impl(report);
}

HttpServer::HttpServer(ServeOptions options)
    : options_(std::move(options)),
      response_store_(options_.response_store_max_records, options_.response_store_max_bytes),
      events_(options_.request_log_jsonl, options_.artifact_path, kEventReplayCapacity),
      gpu_(options_.device) {
    const std::size_t queued_requests =
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1;
    server_.new_task_queue         = [queued_requests, worker_count] {
        return new httplib::ThreadPool(worker_count, queued_requests);
    };
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

void HttpServer::log_line(const std::string& line) {
    write_console_log(ConsoleLogLevel::Info, line);
}

void HttpServer::log_request_start(const RequestLogContext& context) {
    log_line(format_request_start(context));
    events_.emit_request_start(context);
    metrics_.begin_request(context.id, context.prompt_tokens);
}

void HttpServer::log_request_done(const RequestLogContext& context,
                                  const GenerationOutcome& outcome) {
    log_line(format_request_done(context, outcome));
    events_.emit_request_done(context, outcome);
    metrics_.end_request(context.id);
    metrics_.record(outcome);
}

void HttpServer::log_request_error(const RequestLogContext& context, const std::string& message) {
    log_line(format_request_error(context, message));
    events_.emit_request_error(context, message, std::nullopt, {});
    metrics_.end_request(context.id);
}

void HttpServer::log_request_error(const RequestLogContext& context, const ApiError& error) {
    log_line(format_request_error(context, error.message));
    events_.emit_request_error(context, error.message, error.status, error.reason);
    metrics_.end_request(context.id);
}

void HttpServer::log_submission_error(const GenerationRequest& request, std::string protocol,
                                      const httplib::Response& res, const ApiError& error) {
    if (!waited_for_resume(error.suspended_wait, error.reason)) { return; }
    RequestLogContext context =
        make_request_log_context(++request_seq_, res.get_header_value("x-request-id"),
                                 std::move(protocol), request, PreparedRequest{});
    context.suspended_wait = error.suspended_wait;
    log_request_error(context, error);
}

void HttpServer::publish_engine_state(const ninfer::EngineStateEvent& event) {
    log_line(format_engine_state(event));
    events_.emit_engine_state(event);
}

void HttpServer::set_owner_status(std::string_view status_json) {
    nlohmann::json status = nlohmann::json::parse(status_json, nullptr, false);
    if (status.is_discarded() || !status.is_object()) {
        throw std::invalid_argument("owner status must be a JSON object");
    }
    // One lock keeps /telemetry and the record order of concurrent calls the same.
    std::lock_guard lock(owner_mutex_);
    const std::uint64_t now = unix_time_ms();
    events_.emit_owner(now, status);
    status["updated_unix_ms"] = now;
    owner_status_             = std::move(status);
}

void HttpServer::log_decision_start(const DecisionLogContext& context) {
    log_line(format_decision_start(context));
    events_.emit_decision_start(context);
    metrics_.begin_request(context.id, static_cast<int>(context.summary.input_tokens()));
}

void HttpServer::log_decision_done(const DecisionLogContext& context,
                                   const ninfer::DecisionResult& result,
                                   std::uint32_t output_tokens) {
    log_line(format_decision_done(context, result, output_tokens));
    events_.emit_decision_done(context, result, output_tokens);
    metrics_.end_request(context.id);
    metrics_.record_decision(context.adapter, result);
}

void HttpServer::log_decision_error(const DecisionLogContext& context, int status,
                                    const std::string& message, std::string_view reason) {
    log_line(format_decision_error(context, status, message));
    events_.emit_decision_error(context, status, message, reason);
    metrics_.end_request(context.id);
    metrics_.record_decision_error(context.adapter);
}

void HttpServer::log_embedding_start(const EmbeddingLogContext& context) {
    log_line(format_embedding_start(context));
    events_.emit_embedding_start(context);
    metrics_.begin_request(context.id, static_cast<int>(context.summary.input_tokens()));
}

void HttpServer::log_embedding_done(const EmbeddingLogContext& context,
                                    const ninfer::EmbeddingResult& result) {
    log_line(format_embedding_done(context, result));
    events_.emit_embedding_done(context, result);
    metrics_.end_request(context.id);
    metrics_.record_embedding(context.adapter, result);
}

void HttpServer::log_embedding_error(const EmbeddingLogContext& context, int status,
                                     const std::string& message, std::string_view reason) {
    log_line(format_embedding_error(context, status, message));
    events_.emit_embedding_error(context, status, message, reason);
    metrics_.end_request(context.id);
    metrics_.record_embedding_error(context.adapter);
}

void HttpServer::log_throughput(const ThroughputReport& report) {
    log_line(format_throughput(report));
    events_.emit_throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock                     = std::chrono::steady_clock;
    ninfer::EngineActivity activity = service_->activity();
    ninfer::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);

    // Energy is differenced across every tick, including the idle ticks a throughput report skips,
    // because an idle tick is the only place the idle baseline can be measured rather than assumed.
    // The board counter costs milliseconds to read and is quantized to about 100 ms, so this thread
    // is the right place for it: an execution thread could not afford the call, and a window
    // shorter than a second or two would not resolve the counter's own step size.
    std::optional<double> previous_energy   = read_board_energy_joules();
    ninfer::RuntimeStats energy_anchor      = previous;
    Clock::time_point energy_anchor_time    = previous_time;
    double carried_joules                   = 0.0;

    // A tick measures the idle draw only while the Engine served throughout it: a suspended
    // Engine lends the device to its owner, whose work is not idle.
    const auto tick = [&](const ninfer::RuntimeStats& current, Clock::time_point now,
                          bool serving) {
        BoardEnergySample sample;
        const std::optional<double> energy_now = read_board_energy_joules();
        if (previous_energy && energy_now && *energy_now >= *previous_energy) {
            const double consumed = *energy_now - *previous_energy;
            carried_joules += consumed;
            if (serving) {
                observe_idle_power(energy_anchor, current,
                                   std::chrono::duration<double>(now - energy_anchor_time).count(),
                                   consumed);
            }
            sample.available = true;
            board_energy_joules_total_.store(
                board_energy_joules_total_.load(std::memory_order_relaxed) + consumed,
                std::memory_order_relaxed);
            published_idle_watts_.store(idle_watts_, std::memory_order_relaxed);
            energy_available_.store(true, std::memory_order_relaxed);
        }
        // A driver reload resets the counter. Dropping that one difference is correct; carrying a
        // negative or restarted value into an interval would fabricate energy that was not used.
        if (energy_now) { previous_energy = energy_now; }
        energy_anchor      = current;
        energy_anchor_time = now;
        sample.joules      = carried_joules;
        sample.idle_watts  = idle_watts_;
        return sample;
    };

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_for(lock, interval, [this] { return stats_stopping_; })) { break; }
        }

        const ninfer::EngineActivity now_activity = service_->activity();
        const ninfer::RuntimeStats current        = service_->runtime_stats();
        const Clock::time_point now               = Clock::now();
        const bool serving = activity.state == ninfer::EngineState::Serving &&
                             now_activity.state == ninfer::EngineState::Serving &&
                             activity.resumes == now_activity.resumes;
        const BoardEnergySample board = tick(current, now, serving);
        // Runtime counters restart at each resume; the interval since the last report spans the
        // owner's use of the device, so it starts again rather than reporting either.
        if (now_activity.resumes != activity.resumes) {
            activity       = now_activity;
            previous       = current;
            previous_time  = now;
            carried_joules = 0.0;
            continue;
        }
        activity                      = now_activity;
        const ThroughputReport report = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count(), board);
        if (throughput_report_has_activity(report)) {
            log_throughput(report);
            previous       = current;
            previous_time  = now;
            carried_joules = 0.0;
        }
    }

    const ninfer::EngineActivity now_activity = service_->activity();
    if (now_activity.resumes != activity.resumes) { return; }
    const ninfer::RuntimeStats current = service_->runtime_stats();
    const Clock::time_point now        = Clock::now();
    const BoardEnergySample board      = tick(current, now, false);
    const ThroughputReport tail        = make_throughput_report(
        previous, current, std::chrono::duration<double>(now - previous_time).count(), board);
    if (throughput_report_has_activity(tail)) { log_throughput(tail); }
}

std::optional<double> HttpServer::read_board_energy_joules() const {
    return gpu_.power().energy_joules();
}

void HttpServer::observe_idle_power(const ninfer::RuntimeStats& before,
                                    const ninfer::RuntimeStats& after, double seconds,
                                    double joules) {
    // Only a tick during which no execution unit ran at all, with nothing running or queued,
    // measures the idle draw. Anything else mixes execution into the baseline and would inflate it,
    // which would then be subtracted from the phases and understate their cost.
    if (seconds <= 0.0 || joules <= 0.0) { return; }
    if (after.energy_accounted_seconds != before.energy_accounted_seconds) { return; }
    if (after.running_requests != 0 || after.waiting_requests != 0) { return; }
    const double observed = joules / seconds;
    idle_watts_ = idle_watts_ == 0.0 ? observed : 0.75 * idle_watts_ + 0.25 * observed;
}

ServerEnergyTotals HttpServer::energy_totals() const {
    ServerEnergyTotals totals;
    totals.available = energy_available_.load(std::memory_order_relaxed);
    totals.board_joules_total = board_energy_joules_total_.load(std::memory_order_relaxed);
    totals.idle_watts         = published_idle_watts_.load(std::memory_order_relaxed);
    return totals;
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_request_id(res);
        ensure_typesafe_request_id(req, res);
        // A status no System One route answered itself (an unknown path, an oversized body).
        if (is_typesafe_path(req.path)) {
            if (res.body.empty()) {
                write_systemone_error(res, res.status, systemone_status_detail(res.status));
            }
            return;
        }
        // Single-page dashboard fallback. Registered API routes are matched before mount points,
        // so a 404 on a GET that is not an API path is a client-side route: serve the shell and
        // let the app resolve it. Reached only when --web-dir is configured.
        if (res.status == 404 && req.method == "GET" && !options_.web_dir.empty() &&
            !is_api_path(req.path)) {
            std::ifstream shell(std::filesystem::path(options_.web_dir) / "index.html",
                                std::ios::binary);
            if (shell) {
                std::ostringstream body;
                body << shell.rdbuf();
                res.status = 200;
                res.set_content(body.str(), "text/html");
                return;
            }
        }
        // httplib invokes this for EVERY status >= 400, including 413s that
        // route handlers already answered with a specific error body (e.g.
        // media_budget_exceeded). Only synthesize the generic payload-limit
        // error for the bare 413 httplib itself produces on oversized bodies.
        if (res.status != 413 || !res.body.empty()) { return; }
        ApiError error;
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit";
        if (req.path.rfind("/v1/messages", 0) == 0) {
            write_messages_error(res, error);
        } else {
            write_error(res, error);
        }
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Allow-Headers",
              "Authorization, Content-Type, OpenAI-Organization, OpenAI-Project, X-API-Key, "
              "Anthropic-Version, Anthropic-Beta, X-Stainless-Arch, X-Stainless-Lang, "
              "X-Stainless-OS, X-Stainless-Package-Version, X-Stainless-Retry-Count, "
              "X-Stainless-Runtime, X-Stainless-Runtime-Version"},
             {"Access-Control-Allow-Methods", "GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS"},
             {"Access-Control-Expose-Headers",
              "x-request-id, x-typesafe-request-id, Retry-After, retry-after-ms"},
             {"Access-Control-Max-Age", "86400"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_request_id(res);
        ensure_typesafe_request_id(req, res);
        if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        // Accept both the OpenAI-style bearer token and the Anthropic-style
        // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
        // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
        const bool bearer_ok =
            req.get_header_value("Authorization") == ("Bearer " + options_.api_key);
        const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
        if (!bearer_ok && !x_api_key_ok) {
            if (is_typesafe_path(req.path)) {
                res.set_header("www-authenticate", "Bearer");
                write_systemone_error(
                    res, 401, "missing or invalid API key; send Authorization: Bearer <key>");
                return httplib::Server::HandlerResponse::Handled;
            }
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            // Render the 401 in the shape the target endpoint speaks.
            if (req.path.rfind("/v1/messages", 0) == 0) {
                write_messages_error(res, error);
            } else {
                write_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server_.set_post_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        ensure_request_id(res);
        ensure_typesafe_request_id(req, res);
    });

    server_.set_exception_handler(
        [](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_request_id(res);
            ensure_typesafe_request_id(req, res);
            if (is_typesafe_path(req.path)) {
                try {
                    std::rethrow_exception(ep);
                } catch (const std::exception& e) {
                    write_console_log(ConsoleLogLevel::Error,
                                      "unhandled System One exception: " + std::string(e.what()));
                } catch (...) {
                    write_console_log(ConsoleLogLevel::Error,
                                      "unhandled non-standard System One exception");
                }
                write_systemone_error(res, 500, systemone_status_detail(500));
                return;
            }
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status == 500) {
                    write_console_log(ConsoleLogLevel::Error,
                                      "unhandled HTTP API exception: " + e.error().message);
                }
                write_error(res, e.error());
            } catch (const std::exception& e) {
                write_console_log(ConsoleLogLevel::Error,
                                  "unhandled HTTP exception: " + std::string(e.what()));
                write_exception(res);
            } catch (...) {
                write_console_log(ConsoleLogLevel::Error, "unhandled non-standard HTTP exception");
                write_exception(res);
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json health = {{"status", "ok"}};
        if (service_ != nullptr) {
            health["state"] = engine_state_name(service_->activity().state);
        }
        res.set_content(health.dump(), "application/json");
    });
    // One complete live snapshot for the dashboard: board telemetry, the scheduler's own
    // occupancy view, the VRAM budget, and continuation-cache occupancy against its configured
    // capacity. Every field here is either absent from /metrics or only derivable there by
    // differencing counters; the capacity denominators exist nowhere else on the wire.
    server_.Get("/telemetry", [this](const httplib::Request& req, httplib::Response& res) {
        handle_telemetry(req, res);
    });
    // Tokens routed to each expert since startup, per layer visit, prefill and decode apart. Kept
    // apart from /telemetry because the matrix is large and only the expert map reads it.
    server_.Get("/experts", [this](const httplib::Request& req, httplib::Response& res) {
        handle_experts(req, res);
    });
    // The request-log record stream, identical to what --request-log-jsonl appends, as named SSE
    // events. A new reader is replayed the retained server_start record, the latest owner record
    // and the recent ring before live delivery begins.
    server_.Get("/events", [this](const httplib::Request& req, httplib::Response& res) {
        handle_events(req, res);
    });
    server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        res.set_content(
            metrics_.render(options_.max_concurrency,
                            service_ != nullptr ? service_->runtime_stats()
                                                : ninfer::RuntimeStats{},
                            energy_totals(),
                            service_ != nullptr ? service_->activity() : ninfer::EngineActivity{}),
            "text/plain; version=0.0.4");
    });
    // llama.cpp-shaped slot detail, read from the Engine's real lane table: a busy lane
    // reports its request's prompt and reused-prefix sizes; an idle retained lane reports
    // the resident session's depth (as both tokens and cache, matching llama.cpp's retained
    // slot) plus its identifying `session_digest`. Before the service attaches (model still
    // loading) every slot reads idle.
    server_.Get("/slots", [this](const httplib::Request&, httplib::Response& res) {
        const bool speculative =
            options_.speculative.backend != ninfer::SpeculativeBackend::None;
        std::vector<ninfer::SlotState> states;
        if (service_ != nullptr) { states = service_->slot_states(); }
        nlohmann::json slots = nlohmann::json::array();
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            const ninfer::SlotState state =
                i < states.size() ? states[i] : ninfer::SlotState{};
            nlohmann::json checkpoints = nlohmann::json::array();
            for (const ninfer::SlotCheckpoint& checkpoint : state.checkpoints) {
                checkpoints.push_back({{"frontier", checkpoint.frontier},
                                       {"session_digest", checkpoint.session_digest}});
            }
            slots.push_back({{"id", i},
                             {"is_processing", state.processing},
                             {"retained", state.retained},
                             {"session_digest", state.session_digest},
                             {"checkpoints", std::move(checkpoints)},
                             {"n_ctx", options_.max_context},
                             {"n_prompt_tokens", state.prompt_tokens},
                             {"n_prompt_tokens_cache", state.cached_tokens},
                             {"speculative", speculative}});
        }
        res.set_content(slots.dump(), "application/json");
    });
    // llama.cpp-shaped session persistence: POST /slots/{id}?action=save|restore|erase with
    // {"filename": NAME}. Enabled only by --slot-save-path.
    server_.Post(R"(/slots/(\d+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_slot_action(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post(
        R"(/v1/adapters/(.+)/reload)", [this](const httplib::Request& req, httplib::Response& res) {
            const std::string model = req.matches[1].str();
            const bool embedding    = embedding_models_->find(model) != nullptr;
            const auto name         = resolve_model(model);
            try {
                if ((!name || name->empty()) && !embedding && !decision_models_->find(model)) {
                    throw AdapterReloadError(AdapterReloadFailure::UnknownAdapter,
                                             "unknown adapter model '" + model + "'");
                }
                std::unique_lock lock(embedding_versions_, std::defer_lock);
                if (embedding) { lock.lock(); }
                const auto info = service_->reload_adapter(name.value_or(model));
                res.set_content(make_adapter_reload(model, info), "application/json");
            } catch (const AdapterReloadError& error) {
                write_error(res, adapter_reload_error(error));
            } catch (const ninfer::RequestError& error) {
                if (error.kind() != ninfer::RequestErrorKind::Unavailable) { throw; }
                ApiError unavailable;
                unavailable.status  = 503;
                unavailable.type    = "server_error";
                unavailable.code    = "service_unavailable";
                unavailable.message = error.what();
                write_error(res, unavailable);
            }
        });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/decisions", [this](const httplib::Request& req, httplib::Response& res) {
        handle_decisions(req, res);
    });
    server_.Post("/v1/embeddings", [this](const httplib::Request& req, httplib::Response& res) {
        handle_embeddings(req, res);
    });
    server_.Post("/v1/responses/input_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post("/v1/responses/compact",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        handle_messages(req, res);
    });
    // System One under /typesafe, where Vercel AI Gateway also mounts TypeSafe's API beside the
    // OpenAI and Anthropic ones: SDK clients set base_url=http://host:port/typesafe. TypeSafe's
    // GET /v1/models body is not OpenAI's, so the root /v1/models stays OpenAI's.
    server_.Get("/typesafe/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_systemone_models(req, res);
    });
    server_.Post("/typesafe/v1/systemone",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_systemone(req, res);
                 });

    // Mount points are consulted only after every route above misses, so serving the dashboard
    // cannot shadow an API path. Hashed asset filenames are immutable; the shell is not.
    if (!options_.web_dir.empty()) {
        server_.set_file_extension_and_mimetype_mapping("webmanifest", "application/manifest+json");
        server_.set_mount_point("/", options_.web_dir);
        server_.set_file_request_handler([](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Cache-Control", req.path.rfind("/assets/", 0) == 0
                                                ? "public, max-age=31536000, immutable"
                                                : "no-cache");
        });
    }
}

std::optional<std::string> HttpServer::resolve_model(const std::string& model) const {
    if (model == public_model_id_) { return std::string(); }
    for (std::size_t index = 0; index < adapter_model_ids_.size(); ++index) {
        if (model == adapter_model_ids_[index]) { return adapter_names_[index]; }
    }
    return std::nullopt;
}

std::string HttpServer::require_model(const std::string& model) const {
    if (const std::optional<std::string> selected = resolve_model(model)) { return *selected; }
    ApiError error;
    error.status  = 404;
    error.type    = "invalid_request_error";
    error.param   = "model";
    error.code    = "model_not_found";
    error.message = "model '" + model + "' not found";
    throw ApiException(std::move(error));
}

std::string HttpServer::resolve_messages_model(const std::string& model) const {
    const auto reject = [&](std::string_view endpoint) {
        throw ApiException({.status  = 404,
                            .type    = "invalid_request_error",
                            .message = "model '" + model + "' supports " + std::string(endpoint) +
                                       ", not generation",
                            .param = "model",
                            .code  = "model_not_found"});
    };
    if (decision_models_ && decision_models_->find(model) != nullptr) { reject("decisions"); }
    if (embedding_models_ && embedding_models_->find(model) != nullptr) { reject("embeddings"); }
    return resolve_model(model).value_or(std::string());
}

void HttpServer::handle_telemetry(const httplib::Request&, httplib::Response& res) const {
    const ninfer::RuntimeStats stats =
        service_ != nullptr ? service_->runtime_stats() : ninfer::RuntimeStats{};
    const ninfer::MemorySummary memory =
        service_ != nullptr ? service_->memory_summary() : ninfer::MemorySummary{};

    nlohmann::json scheduler = {
        {"running", stats.running_requests},
        {"prefilling", stats.prefilling_requests},
        {"decode_ready", stats.decode_ready_requests},
        {"waiting", stats.waiting_requests},
        {"max_concurrency", options_.max_concurrency},
        {"max_pending_requests", options_.max_pending_requests},
        {"admitted_requests", stats.admitted_requests},
        {"queue_seconds_total", stats.queue_seconds_total},
        {"rejected_overloaded", stats.admission_rejected_overloaded},
        {"rejected_queue_timeout", stats.admission_rejected_queue_timeout},
        {"decode_rounds", stats.decode_rounds},
        {"decode_row_rounds", stats.decode_row_rounds},
        {"decode_rounds_abandoned", stats.decode_rounds_abandoned},
        {"worker_seconds",
         {{"decode", stats.worker_decode_seconds},
          {"prefill", stats.worker_prefill_seconds},
          {"admission", stats.worker_admission_seconds},
          {"publish", stats.worker_publish_seconds},
          {"upkeep", stats.worker_upkeep_seconds}}},
        // Admission is the one unit whose cost is not self-explanatory: it can be planning,
        // continuation import, or commit. Most scheduler iterations that enter admission admit
        // nothing, so `calls` is what turns these seconds into a per-call cost.
        {"worker_admission",
         {{"calls", stats.worker_admission_calls},
          {"plan_seconds", stats.worker_admission_plan_seconds},
          {"restore_seconds", stats.worker_admission_restore_seconds},
          {"commit_seconds", stats.worker_admission_commit_seconds}}},
        {"worker_decode_rounds", stats.worker_decode_rounds},
        {"worker_prefill_steps", stats.worker_prefill_steps}};

    // Occupancy paired with the capacity it is measured against. A tier's byte count alone cannot
    // say whether the cache is healthy or saturated, and the configured budget reaches the wire
    // nowhere else.
    const std::size_t mib = 1024ULL * 1024ULL;
    nlohmann::json cache  = {
        {"l1",
          {{"entries", stats.l1_resident_entries},
           {"bytes", stats.l1_resident_bytes},
           {"capacity_bytes", options_.continuation_cache.l1_capacity_mib * mib},
           {"evictions", stats.l1_evictions},
           {"demotions", stats.l1_demotions}}},
        {"l2",
          {{"entries", stats.continuation_l2_entries},
           {"bytes", stats.continuation_l2_bytes},
           {"capacity_bytes", options_.continuation_cache.l2_capacity_mib * mib},
           {"evictions", stats.continuation_l2_evictions},
           {"evicted_bytes", stats.continuation_l2_evicted_bytes}}},
        {"l3",
          {{"entries", stats.continuation_l3_entries},
           {"bytes", stats.continuation_l3_bytes},
           {"capacity_bytes", options_.continuation_cache.l3_capacity_mib * mib},
           {"evictions", stats.continuation_l3_evictions},
           {"evicted_bytes", stats.continuation_l3_evicted_bytes}}},
        {"kv_restore_reclaimed_lanes", stats.kv_restore_reclaimed_lanes},
        {"kv_growth",
          {{"attempts", stats.kv_growth_attempts},
           {"forced_spills", stats.kv_growth_forced_spills},
           {"curtailed", stats.kv_growth_curtailed}}},
        {"restore_successes", stats.continuation_restore_successes},
        {"restore_failures", stats.continuation_restore_failures},
        {"restore_deferrals", stats.continuation_restore_deferrals},
        {"lookup_hits", stats.continuation_lookup_hits},
        {"lookup_misses", stats.continuation_lookup_misses},
        {"publication_successes", stats.continuation_publication_successes},
        {"publication_failures", stats.continuation_publication_failures},
        {"persistence_successes", stats.continuation_persistence_successes},
        {"persistence_failures", stats.continuation_persistence_failures}};

    // `work` is what a lane runs, or the kind of state it retains; `adapter` is empty for the base
    // weights.
    nlohmann::json slots = nlohmann::json::array();
    if (service_ != nullptr) {
        for (const ninfer::SlotState& state : service_->slot_states()) {
            slots.push_back({{"processing", state.processing},
                             {"retained", state.retained},
                             {"prompt_tokens", state.prompt_tokens},
                             {"cached_tokens", state.cached_tokens},
                             {"session_digest", state.session_digest},
                             {"checkpoints", state.checkpoints.size()},
                             {"work", slot_work_name(state.work)},
                             {"adapter", state.adapter}});
        }
    }

    // The whole discovered pool from the load summary, so an adapter that has taken no traffic is
    // still reported, then the bank's live residency: which adapter each device slot holds and
    // whether a running lane pins it, the swaps so far and their cost, and the requests that
    // waited because every slot was pinned.
    const ninfer::LoadSummary load =
        service_ != nullptr ? service_->load_summary() : ninfer::LoadSummary{};
    nlohmann::json adapters = adapter_inventory_json(load, public_model_id_);
    {
        nlohmann::json resident = nlohmann::json::array();
        if (service_ != nullptr) {
            for (const ninfer::AdapterSlotState& slot : service_->adapter_slot_states()) {
                resident.push_back({{"adapter", slot.adapter}, {"pinned", slot.pinned}});
            }
        }
        adapters["resident"]      = std::move(resident);
        adapters["stages"]        = stats.lora_stages;
        adapters["stage_seconds"] = stats.lora_stage_seconds;
        adapters["slot_waits"]    = stats.lora_slot_waits;
    }

    // Lifetime decision counts. The /events stream replays only a bounded ring, so these are the
    // only totals a dashboard opened mid-run can show.
    const DecisionTotals totals = metrics_.decision_totals();
    nlohmann::json by_adapter   = nlohmann::json::array();
    for (const auto& [name, adapter] : totals.by_adapter) {
        by_adapter.push_back({{"adapter", name},
                              {"decisions", adapter.decisions},
                              {"questions", adapter.questions},
                              {"errors", adapter.errors}});
    }
    nlohmann::json decisions = {{"total", totals.decisions},
                                {"questions", totals.questions},
                                {"images", totals.images},
                                {"vision_tokens", totals.vision_tokens},
                                {"errors", totals.errors},
                                {"state_tokens", totals.state_tokens},
                                {"reused_state_tokens", totals.reused_state_tokens},
                                {"by_adapter", std::move(by_adapter)}};
    const EmbeddingTotals embedding_totals = metrics_.embedding_totals();
    nlohmann::json embedding_adapters      = nlohmann::json::array();
    for (const auto& [name, adapter] : embedding_totals.by_adapter) {
        embedding_adapters.push_back({{"adapter", name},
                                      {"embeddings", adapter.embeddings},
                                      {"items", adapter.items},
                                      {"errors", adapter.errors}});
    }
    nlohmann::json embeddings = {{"total", embedding_totals.embeddings},
                                 {"items", embedding_totals.items},
                                 {"input_tokens", embedding_totals.input_tokens},
                                 {"images", embedding_totals.images},
                                 {"vision_tokens", embedding_totals.vision_tokens},
                                 {"errors", embedding_totals.errors},
                                 {"by_adapter", std::move(embedding_adapters)}};

    nlohmann::json payload = {
        {"timestamp_unix_ms", unix_time_ms()},
        {"server_instance_id", events_.server_instance_id()},
        {"uptime_seconds",
         std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at_).count()},
        {"attached", service_ != nullptr},
        {"model_id", public_model_id_},
        {"engine",
         engine_json(service_ != nullptr ? service_->activity() : ninfer::EngineActivity{})},
        {"gpu", gpu_json(gpu_.read(), energy_totals())},
        {"scheduler", std::move(scheduler)},
        {"cache", std::move(cache)},
        {"slots", std::move(slots)},
        {"adapters", std::move(adapters)},
        {"systemone", systemone_json(load, systemone_alias_binding(),
                                     options_.kv_cache.value_or(memory.kv_cache))},
        {"decisions", std::move(decisions)},
        {"embeddings", std::move(embeddings)},
        {"memory",
         {{"device", memory.device},
          {"max_context", memory.max_context},
          {"kv_capacity", memory.kv_capacity},
          {"kv_capacity_page_groups", memory.kv_capacity_page_groups},
          {"kv_capacity_max_page_groups", memory.kv_capacity_max_page_groups},
          {"weights", arena_json(memory.weights)},
          {"sequence", arena_json(memory.sequence)},
          {"workspace", arena_json(memory.workspace)},
          {"request_transient", arena_json(memory.request_transient)},
          {"kv_payload_bytes", memory.kv_payload_bytes},
          {"text_kv_bytes", memory.text_kv_bytes},
          {"mtp_kv_bytes", memory.mtp_kv_bytes},
          {"gdn_state_bytes", memory.gdn_state_bytes},
          {"dflash_kv_bytes", memory.dflash_kv_bytes},
          {"replay_records_bytes", memory.replay_records_bytes},
          {"cuda_graph_observed_bytes", memory.cuda_graph_observed_bytes},
          {"cuda_graph_allowance_bytes", memory.cuda_graph_allowance_bytes},
          {"available_after_startup_bytes", memory.available_after_startup_bytes},
          {"available_after_weights_bytes", memory.available_after_weights_bytes},
          {"lora_bank_bytes", memory.lora_bank_bytes}}},
        {"events",
         {{"jsonl_enabled", events_.jsonl_enabled()},
          {"subscribers", events_.subscriber_count()}}}};
    {
        std::lock_guard lock(owner_mutex_);
        if (!owner_status_.is_null()) { payload["owner"] = owner_status_; }
    }
    res.set_content(payload.dump(), "application/json");
}

void HttpServer::handle_experts(const httplib::Request&, httplib::Response& res) const {
    nlohmann::json payload = {{"attached", service_ != nullptr},
                              {"available", false},
                              {"model_id", public_model_id_},
                              {"timestamp_unix_ms", unix_time_ms()}};
    if (service_ != nullptr) {
        payload["state"]                    = engine_state_name(service_->activity().state);
        const ninfer::ExpertRouting routing = service_->expert_routing();
        if (routing.available) {
            nlohmann::json rows = nlohmann::json::array();
            for (const ninfer::ExpertRoutingRow& row : routing.rows) {
                rows.push_back({{"label", row.label}, {"layer", row.layer}, {"pass", row.pass}});
            }
            payload["available"] = true;
            payload["experts"]   = routing.experts;
            payload["top_k"]     = routing.top_k;
            payload["rows"]      = std::move(rows);
            payload["prefill"]   = routing.prefill;
            payload["decode"]    = routing.decode;
        }
    }
    res.set_content(payload.dump(), "application/json");
}

void HttpServer::handle_events(const httplib::Request&, httplib::Response& res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    std::vector<std::string> backlog;
    std::shared_ptr<EventSubscriber> subscriber = events_.subscribe(backlog);

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, subscriber, backlog = std::move(backlog)](std::size_t offset,
                                                         httplib::DataSink& sink) mutable {
            if (offset == 0) {
                // SSE retry hint plus the retained opening state, so a reconnecting dashboard is
                // immediately consistent without a separate bootstrap request.
                std::string opening = "retry: 2000\n\n";
                for (const std::string& record : backlog) {
                    opening += event_frame(record_event_name(record), record);
                }
                backlog.clear();
                if (!sink.write(opening.data(), opening.size())) { return false; }
            }
            std::string record;
            if (subscriber->next(record, kEventKeepalive)) {
                const std::string frame = event_frame(record_event_name(record), record);
                return sink.write(frame.data(), frame.size());
            }
            static constexpr std::string_view kKeepalive = ": keepalive\n\n";
            return sink.write(kKeepalive.data(), kKeepalive.size());
        },
        [this, subscriber](bool) { events_.unsubscribe(subscriber); });
}

std::vector<OpenAIModel> HttpServer::model_cards() const {
    const auto load             = service_->load_summary();
    const auto generation_model = [&](const std::string& id) {
        return OpenAIModel{.id                  = id,
                           .context_window      = options_.max_context,
                           .vision              = service_->media_enabled(),
                           .prompt_capabilities = service_->prompt_capabilities(),
                           .thinking_by_default = service_->options().enable_thinking};
    };
    std::vector<OpenAIModel> cards{generation_model(public_model_id_)};
    for (const auto kind :
         {LoraAdapterKind::Generative, LoraAdapterKind::Decision, LoraAdapterKind::Embedding}) {
        for (const auto& adapter : load.lora_adapters) {
            if (adapter.kind != kind) { continue; }
            switch (kind) {
            case LoraAdapterKind::Generative:
                cards.push_back(generation_model(public_model_id_ + "-" + adapter.name));
                break;
            case LoraAdapterKind::Decision:
                cards.push_back(decision_model(adapter.name, load.decision_limits,
                                               options_.max_context,
                                               load.decision_images_supported));
                break;
            case LoraAdapterKind::Embedding:
                cards.push_back(embedding_model(adapter, options_.max_context,
                                                load.embedding_images_supported));
                break;
            }
            cards.back().fingerprint = adapter.fingerprint;
        }
    }
    return cards;
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(model_cards(), unix_time_now()), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto cards     = model_cards();
    const auto model = std::find_if(cards.begin(), cards.end(), [&](const OpenAIModel& candidate) {
        return candidate.id == id;
    });
    if (model == cards.end()) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_error(res, error);
        return;
    }
    res.set_content(make_model_object(*model, unix_time_now()), "application/json");
}

void HttpServer::handle_systemone_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(systemone_->models_body(), "application/json");
}

void HttpServer::handle_systemone(const httplib::Request& req, httplib::Response& res) {
    DecisionLogContext log_context;
    log_context.x_request_id       = res.get_header_value("x-typesafe-request-id");
    log_context.protocol           = "systemone";
    log_context.allow_prefix_reuse = options_.allow_prefix_reuse;
    std::optional<PreparedSystemOne> prepared;
    try {
        prepared.emplace(systemone_->prepare(req.body));
    } catch (const SystemOneError& error) {
        if (waited_for_resume(error.suspended_wait(), error.reason())) {
            log_context.id             = ++request_seq_;
            log_context.model          = body_model(req.body);
            log_context.adapter        = log_context.model == product::systemone::kDefaultModel
                                             ? systemone_->alias_binding()
                                             : log_context.model;
            log_context.suspended_wait = error.suspended_wait();
            log_decision_error(log_context, error.status(), error.what(), error.reason());
        }
        write_systemone_error(res, error.status(), error.detail());
        return;
    }

    log_context.id              = ++request_seq_;
    log_context.model           = prepared->model;
    log_context.adapter         = prepared->adapter;
    log_context.summary         = prepared->decision.summary;
    log_context.prepare_seconds = prepared->decision.prepare_seconds;
    log_context.suspended_wait  = prepared->decision.suspended_wait;
    log_decision_start(log_context);
    try {
        SystemOneOutcome outcome = systemone_->run(*prepared, [&req] {
            return req.is_connection_alive && !req.is_connection_alive();
        });
        log_decision_done(log_context, outcome.result, outcome.output_tokens);
        set_owned_content(res, std::move(outcome.body), prepared->decision.lifetime);
    } catch (const SystemOneError& error) {
        log_decision_error(log_context, error.status(), error.what(), error.reason());
        write_systemone_error(res, error.status(), error.detail());
    } catch (const std::exception& error) {
        log_decision_error(log_context, 500, error.what());
        throw;
    }
}

void HttpServer::handle_decisions(const httplib::Request& req, httplib::Response& res) {
    DecisionLogContext context;
    context.x_request_id       = res.get_header_value("x-request-id");
    context.protocol           = "openai_decisions";
    context.allow_prefix_reuse = options_.allow_prefix_reuse;
    std::optional<PreparedOpenAIDecision> submitted;
    try {
        submitted.emplace(decisions_->prepare(
            req.body, [&req] { return req.is_connection_alive && !req.is_connection_alive(); }));
    } catch (const ApiException& error) {
        if (waited_for_resume(error.error().suspended_wait, error.error().reason)) {
            context.id             = ++request_seq_;
            context.model          = body_model(req.body);
            context.adapter        = context.model;
            context.suspended_wait = error.error().suspended_wait;
            log_decision_error(context, error.error().status, error.what(), error.error().reason);
        }
        throw;
    }
    PreparedOpenAIDecision& prepared = *submitted;
    context.id                       = ++request_seq_;
    context.model                    = prepared.model;
    context.adapter                  = prepared.model;
    context.summary                  = prepared.decision.summary;
    context.prepare_seconds          = prepared.decision.prepare_seconds;
    context.suspended_wait           = prepared.decision.suspended_wait;
    log_decision_start(context);
    try {
        OpenAIDecisionOutcome outcome = decisions_->run(
            prepared, [&req] { return req.is_connection_alive && !req.is_connection_alive(); });
        log_decision_done(context, outcome.result, 0);
        set_owned_content(res, std::move(outcome.body), prepared.decision.lifetime);
    } catch (const ApiException& error) {
        log_decision_error(context, error.error().status, error.what(), error.error().reason);
        write_error(res, error.error());
    } catch (const std::exception& error) {
        log_decision_error(context, 500, error.what());
        throw;
    }
}

void HttpServer::handle_embeddings(const httplib::Request& req, httplib::Response& res) {
    const auto disconnected = [&req] {
        return req.is_connection_alive && !req.is_connection_alive();
    };
    EmbeddingLogContext context;
    context.x_request_id = res.get_header_value("x-request-id");
    std::shared_lock lock(embedding_versions_);
    std::optional<PreparedOpenAIEmbedding> submitted;
    try {
        submitted.emplace(embeddings_->prepare(req.body, disconnected));
    } catch (const ApiException& error) {
        lock.unlock();
        if (waited_for_resume(error.error().suspended_wait, error.error().reason)) {
            context.id             = ++request_seq_;
            context.adapter        = body_model(req.body);
            context.suspended_wait = error.error().suspended_wait;
            log_embedding_error(context, error.error().status, error.what(), error.error().reason);
        }
        throw;
    }
    lock.unlock();
    PreparedOpenAIEmbedding& prepared = *submitted;
    context.id                        = ++request_seq_;
    context.adapter                   = prepared.model;
    context.dimensions                = prepared.dimensions;
    context.summary                   = prepared.embedding.summary;
    context.prepare_seconds           = prepared.embedding.prepare_seconds;
    context.suspended_wait            = prepared.embedding.suspended_wait;
    log_embedding_start(context);
    try {
        OpenAIEmbeddingOutcome outcome = embeddings_->run(prepared, disconnected);
        log_embedding_done(context, outcome.result);
        set_owned_content(res, std::move(outcome.body), prepared.embedding.lifetime);
    } catch (const ApiException& error) {
        log_embedding_error(context, error.error().status, error.what(), error.error().reason);
        write_error(res, error.error());
    } catch (const std::exception& error) {
        log_embedding_error(context, 500, error.what());
        throw;
    }
}

void HttpServer::handle_slot_action(const httplib::Request& req, httplib::Response& res) {
    const auto fail = [&res](int status, std::string code, std::string message) {
        ApiError error;
        error.status  = status;
        error.type    = status >= 500 ? "server_error" : "invalid_request_error";
        error.code    = std::move(code);
        error.message = std::move(message);
        write_error(res, error);
    };
    const auto fail_engine = [&fail](const ninfer::RequestError& engine_error) {
        if (engine_error.kind() == ninfer::RequestErrorKind::Unavailable) {
            fail(503, "service_unavailable", engine_error.what());
        } else {
            fail(409, "slot_busy", engine_error.what());
        }
    };
    if (options_.slot_save_path.empty()) {
        fail(501, "slot_persistence_disabled",
             "this server was started without --slot-save-path; slot save/restore is disabled");
        return;
    }
    const std::string id_text = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    std::uint32_t slot        = 0;
    try {
        slot = static_cast<std::uint32_t>(std::stoul(id_text));
    } catch (const std::exception&) {
        fail(400, "invalid_slot", "slot id is not a number");
        return;
    }
    if (slot >= options_.max_concurrency) {
        fail(400, "invalid_slot",
             "slot " + id_text + " is outside this server's " +
                 std::to_string(options_.max_concurrency) + " slots");
        return;
    }
    const std::string action = req.get_param_value("action");

    // Body: {"filename": NAME} for save/restore, plus optional {"if_digest": DIGEST} on save
    // and erase - a precondition that the slot still holds the session the client means,
    // checked atomically with the operation (mismatch = 409 slot_session_mismatch).
    std::string filename;
    std::string if_digest;
    try {
        const nlohmann::json body =
            req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
        filename  = body.value("filename", std::string());
        if_digest = body.value("if_digest", std::string());
    } catch (const std::exception&) {
        fail(400, "invalid_request", "request body is not valid JSON");
        return;
    }

    if (action == "erase") {
        try {
            const std::uint32_t erased = service_->slot_erase(slot, if_digest);
            log_line("slot erase id=" + id_text + " n_erased=" + std::to_string(erased));
            res.set_content(nlohmann::json{{"id_slot", slot}, {"n_erased", erased}}.dump(),
                            "application/json");
        } catch (const ninfer::RequestError& engine_error) {
            fail_engine(engine_error);
        } catch (const ninfer::SlotSessionMismatch& mismatch) {
            fail(409, "slot_session_mismatch", mismatch.what());
        }
        return;
    }
    if (action != "save" && action != "restore") {
        fail(400, "invalid_action", "action must be save, restore, or erase");
        return;
    }
    const std::optional<std::string> sanitized = sanitize_slot_filename(filename);
    if (!sanitized) {
        fail(400, "invalid_filename",
             "filename must be 1-" + std::to_string(kSlotFilenameMaxBytes) +
                 " chars of [A-Za-z0-9._-] and must not start with a dot");
        return;
    }
    const std::string path = options_.slot_save_path + "/" + *sanitized;

    try {
        if (action == "save") {
            const ninfer::SlotSaveResult saved = service_->slot_save(slot, path, if_digest);
            log_line("slot save id=" + id_text + " file=" + *sanitized +
                     " n_saved=" + std::to_string(saved.tokens) +
                     " n_written=" + std::to_string(saved.bytes) +
                     " session=" + saved.session_digest + " in " +
                     format_seconds(saved.seconds) + " s");
            res.set_content(
                nlohmann::json{{"id_slot", slot},
                               {"filename", *sanitized},
                               {"n_saved", saved.tokens},
                               {"n_written", saved.bytes},
                               {"session_digest", saved.session_digest},
                               {"timings", {{"save_ms", saved.seconds * 1000.0}}}}
                    .dump(),
                "application/json");
        } else {
            const ninfer::SlotRestoreResult restored = service_->slot_restore(slot, path);
            log_line("slot restore id=" + id_text + " file=" + *sanitized +
                     " n_restored=" + std::to_string(restored.tokens) +
                     " n_read=" + std::to_string(restored.bytes) +
                     " session=" + restored.session_digest + " in " +
                     format_seconds(restored.seconds) + " s");
            res.set_content(
                nlohmann::json{{"id_slot", slot},
                               {"filename", *sanitized},
                               {"n_restored", restored.tokens},
                               {"n_read", restored.bytes},
                               {"session_digest", restored.session_digest},
                               {"timings", {{"restore_ms", restored.seconds * 1000.0}}}}
                    .dump(),
                "application/json");
        }
    } catch (const ninfer::RequestError& engine_error) {
        fail_engine(engine_error);
    } catch (const ninfer::SlotSessionMismatch& mismatch) {
        fail(409, "slot_session_mismatch", mismatch.what());
    } catch (const std::invalid_argument& engine_error) {
        fail(400, "slot_" + action + "_failed", engine_error.what());
    }
}

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_error(res, error);
        return;
    }

    GenerationRequest request;
    PreparedRequest prepared;
    try {
        const RequestLimits limits = service_->request_limits();
        request                   = parse_chat_completion_request(body, limits);
        request.adapter           = require_model(request.model);
        prepared                  = service_->prepare(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); });
    } catch (const ApiException& e) {
        log_submission_error(request, "openai_chat_completions", res, e.error());
        write_error(res, e.error());
        return;
    }

    const std::string id       = new_chat_completion_id();
    const std::int64_t created = unix_time_now();
    const std::string model    = request.model;

    const std::uint64_t req_id = ++request_seq_;
    // Pre-routing creates the client-visible ID before any generation handler runs. Capturing that
    // exact response header joins operator logs to the client while req_id remains metrics
    // identity.
    const RequestLogContext log_context = make_request_log_context(
        req_id, res.get_header_value("x-request-id"), "openai_chat_completions", request, prepared);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            const GenerationOutcome outcome = service_->run(prepared, nullptr, [&req] {
                return req.is_connection_alive && !req.is_connection_alive();
            });
            log_request_done(log_context, outcome);
            const CompletionUsage usage = usage_with_timings(outcome);
            std::string response_body;
            const auto* scores = request.logprobs ? &outcome.logprobs : nullptr;
            const TokenTrace trace      = token_trace(outcome, request.logprobs.has_value());
            const TokenTrace* trace_ptr = request.return_token_ids ? &trace : nullptr;
            if (!outcome.tool_calls.empty()) {
                response_body = make_chat_completion_tool_response(
                    id, model, created, outcome.text, outcome.reasoning, outcome.tool_calls,
                    chat_finish_reason(outcome), usage, scores, trace_ptr);
            } else {
                response_body = make_chat_completion_response(
                    id, model, created, outcome.text, outcome.reasoning,
                    finish_reason_wire(outcome.finish_reason), usage, scores, trace_ptr);
            }
            set_owned_content(res, std::move(response_body), prepared.lifetime);
        } catch (const ApiException& e) {
            log_request_error(log_context, e.error());
            throw;
        } catch (const std::exception& e) {
            log_request_error(log_context, e.what());
            throw;
        }
        return;
    }

    auto stream              = std::make_shared<StreamingRequest>(std::move(prepared));
    const bool include_usage = stream->prepared.include_usage;
    const bool return_token_ids = request.return_token_ids;
    const bool scored           = request.logprobs.has_value();

    // SSE hints: disable client/proxy caching and reverse-proxy response buffering
    // so tokens flush immediately. Content-Type is set by the chunked provider.
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, created, model, include_usage, return_token_ids, scored,
         log_context](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;
            try {
                write_stream_item(sink, *stream,
                                  make_chat_chunk_role(id, model, created, include_usage));
                StreamSink output;
                output.on_content = [&](const std::string& text, auto scores) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_content(id, model, created, text, include_usage, scores));
                };
                output.on_reasoning = [&](const std::string& text, auto scores) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_reasoning(id, model, created, text, include_usage, scores));
                };
                output.on_tool_call_begin = [&](std::size_t index, const ToolCall& call) {
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_tool_call_begin(id, model, created, index,
                                                                      call, include_usage));
                };
                output.on_tool_call_arguments = [&](std::size_t index, const std::string& delta) {
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_tool_call_arguments(
                                          id, model, created, index, delta, include_usage));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = service_->run(stream->prepared, &output);
                log_request_done(log_context, outcome);
                const CompletionUsage usage = usage_with_timings(outcome);
                const TokenTrace trace      = token_trace(outcome, scored);
                write_stream_item(sink, *stream,
                                  make_chat_chunk_final(
                                      id, model, created, chat_finish_reason(outcome),
                                      include_usage, usage, return_token_ids ? &trace : nullptr));
                if (include_usage) {
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_usage(id, model, created, usage));
                }
                write_stream_item(sink, *stream, sse_done());
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                log_request_error(log_context, e.what());
                return false;
            } catch (const ApiException& e) {
                log_request_error(log_context, e.error());
                try {
                    write_stream_item(sink, *stream, sse_error_event(public_error(e.error())));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                log_request_error(log_context, e.what());
                try {
                    write_stream_item(sink, *stream, sse_error_event(public_internal_error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

void HttpServer::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_messages_error(res, error);
        return;
    }
    try {
        const RequestLimits limits      = service_->request_limits();
        GenerationRequest request       = parse_messages_request(body, limits);
        request.adapter                 = resolve_messages_model(request.model);
        const int input_tokens          = service_->count_prompt_tokens(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); });
        res.set_content(make_count_tokens_response(input_tokens), "application/json");
    } catch (const ApiException& e) {
        write_messages_error(res, e.error());
    } catch (const std::exception& e) {
        write_console_log(ConsoleLogLevel::Error,
                          "count_tokens exception: " + std::string(e.what()));
        write_messages_error(res, public_internal_error());
    }
}

void HttpServer::handle_messages(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_messages_error(res, error);
        return;
    }

    GenerationRequest request;
    PreparedRequest prepared;
    try {
        const RequestLimits limits = service_->request_limits();
        request         = parse_messages_request(body, limits);
        request.adapter           = resolve_messages_model(request.model);
        prepared        = service_->prepare(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); });
    } catch (const ApiException& e) {
        log_submission_error(request, "anthropic_messages", res, e.error());
        write_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        write_console_log(ConsoleLogLevel::Error,
                          "messages preparation exception: " + std::string(e.what()));
        write_messages_error(res, public_internal_error());
        return;
    }

    const std::string id    = new_message_id();
    const std::string model = request.model; // echo the requested model
    const int input_tokens  = prepared.prompt_tokens;

    const std::uint64_t req_id          = ++request_seq_;
    const RequestLogContext log_context = make_request_log_context(
        req_id, res.get_header_value("x-request-id"), "anthropic_messages", request, prepared);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            const GenerationOutcome outcome = service_->run(prepared, nullptr, [&req] {
                return req.is_connection_alive && !req.is_connection_alive();
            });
            log_request_done(log_context, outcome);
            const CompletionUsage usage = usage_with_timings(outcome);
            const char* stop_reason     = messages_stop_reason(
                outcome.finish_reason, tool_calls_completed(outcome.tool_calls));
            set_owned_content(res,
                              make_messages_response(id, model, outcome.text, outcome.reasoning,
                                                     outcome.tool_calls, stop_reason, usage),
                              prepared.lifetime);
        } catch (const ApiException& e) {
            log_request_error(log_context, e.error());
            write_messages_error(res, e.error());
        } catch (const std::exception& e) {
            log_request_error(log_context, e.what());
            write_messages_error(res, public_internal_error());
        }
        return;
    }

    auto stream = std::make_shared<StreamingRequest>(std::move(prepared));

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, model, input_tokens,
         log_context](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;

            MessagesEventStream encoder(id, model, input_tokens);
            try {
                write_stream_items(sink, *stream, encoder.start());

                StreamSink output;
                output.on_reasoning = [&](const std::string& text, auto) {
                    write_stream_items(sink, *stream, encoder.reasoning_delta(text));
                };
                output.on_content = [&](const std::string& text, auto) {
                    write_stream_items(sink, *stream, encoder.content_delta(text));
                };
                output.on_tool_call_begin = [&](std::size_t index, const ToolCall& call) {
                    write_stream_items(sink, *stream, encoder.tool_call_begin(index, call));
                };
                output.on_tool_call_arguments = [&](std::size_t index, const std::string& delta) {
                    write_stream_items(sink, *stream, encoder.tool_call_arguments(index, delta));
                };
                output.on_tool_call_end = [&](std::size_t index, const ToolCall&) {
                    write_stream_items(sink, *stream, encoder.tool_call_end(index));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = service_->run(stream->prepared, &output);
                log_request_done(log_context, outcome);
                write_stream_items(sink, *stream,
                                   encoder.finish(outcome.finish_reason,
                                                  usage_with_timings(outcome)));
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                log_request_error(log_context, e.what());
                return false;
            } catch (const ApiException& e) {
                log_request_error(log_context, e.error());
                try {
                    write_stream_item(sink, *stream,
                                      messages_sse_error_event(public_error(e.error())));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                log_request_error(log_context, e.what());
                try {
                    write_stream_item(sink, *stream,
                                      messages_sse_error_event(public_internal_error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const ninfer::LoadSummary load = service.load_summary();
    public_model_id_               = resolve_public_model_id(options_, load.model_id);
    adapter_names_.clear();
    adapter_model_ids_.clear();
    for (const auto& adapter : load.lora_adapters) {
        if (adapter.kind != LoraAdapterKind::Generative) { continue; }
        adapter_names_.push_back(adapter.name);
        adapter_model_ids_.push_back(public_model_id_ + "-" + adapter.name);
    }
    decision_models_.emplace(load.lora_adapters, ninfer::LoraAdapterKind::Decision);
    embedding_models_.emplace(load.lora_adapters, ninfer::LoraAdapterKind::Embedding);
    for (const auto* models : {&*decision_models_, &*embedding_models_}) {
        for (const auto& adapter : models->adapters()) {
            if (resolve_model(adapter.name).has_value()) {
                throw std::invalid_argument("adapter model '" + adapter.name +
                                            "' conflicts with a generative model id");
            }
        }
    }
    std::vector<std::string> other_models = adapter_model_ids_;
    other_models.push_back(public_model_id_);
    for (const auto& adapter : decision_models_->adapters()) {
        other_models.push_back(adapter.name);
    }
    systemone_.emplace(service, options_, public_model_id_, *decision_models_);
    decisions_.emplace(service, *decision_models_);
    embeddings_.emplace(service, std::move(other_models));
    service_                       = &service;
    events_.emit_server_start(options_, service.sampling_defaults(), public_model_id_,
                              systemone_->alias_binding(), load, service.memory_summary());
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() {
    events_.close_all();
    server_.stop();
}

} // namespace ninfer::serve
