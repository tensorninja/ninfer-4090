// In-process Python binding of the public Engine: generation, adapter reload, zero-copy
// DLPack views of the frozen weight planes, and the HTTP server on a shared Engine.

#include "ninfer/engine.h"
#include "product/cache_options.h"
#include "product/speculative_options.h"
#include "product/vision_options.h"
#include "serve/console_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <cuda_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using ninfer::Engine;
using EnginePtr = std::shared_ptr<Engine>;

const std::thread::id kMainThread = std::this_thread::get_id();

// Views and handles share ownership of the Engine. The last owner waits for all device work in the
// context, PyTorch's streams included, before the Engine frees the bytes a kernel may still read.
EnginePtr make_engine(ninfer::EngineOptions options) {
    const int device = options.device;
    auto* engine     = new Engine(std::move(options));
    return EnginePtr(engine, [device](Engine* owned) {
        std::optional<nb::gil_scoped_release> release;
        if (PyGILState_Check()) { release.emplace(); }
        if (cudaSetDevice(device) == cudaSuccess) { (void)cudaDeviceSynchronize(); }
        delete owned;
    });
}

std::string hex(std::span<const std::uint8_t> bytes) {
    constexpr char digits[] = "0123456789abcdef";
    std::string text;
    text.reserve(bytes.size() * 2);
    for (const std::uint8_t byte : bytes) {
        text += digits[byte >> 4U];
        text += digits[byte & 0x0fU];
    }
    return text;
}

const char* finish_reason_name(ninfer::FinishReason reason) {
    using enum ninfer::FinishReason;
    switch (reason) {
    case None:
        return "none";
    case OutputLimit:
        return "output_limit";
    case ContextCapacity:
        return "context_capacity";
    case StopToken:
        return "stop_token";
    case StopString:
        return "stop_string";
    case Cancelled:
        return "cancelled";
    case RepetitionCycle:
        return "repetition_cycle";
    }
    return "unknown";
}

const char* request_error_name(ninfer::RequestErrorKind kind) {
    using enum ninfer::RequestErrorKind;
    switch (kind) {
    case ContextLengthExceeded:
        return "context_length_exceeded";
    case MediaBudgetExceeded:
        return "media_budget_exceeded";
    case Overloaded:
        return "overloaded";
    case QueueTimeout:
        return "queue_timeout";
    case Unavailable:
        return "unavailable";
    case UnknownAdapter:
        return "unknown_adapter";
    case AdapterUnavailable:
        return "adapter_unavailable";
    case Cancelled:
        return "cancelled";
    case IncompatibleOptions:
        return "incompatible_options";
    }
    return "unknown";
}

const char* adapter_kind_name(ninfer::LoraAdapterKind kind) {
    switch (kind) {
    case ninfer::LoraAdapterKind::Generative:
        return "generative";
    case ninfer::LoraAdapterKind::Decision:
        return "decision";
    case ninfer::LoraAdapterKind::Embedding:
        return "embedding";
    }
    return "unknown";
}

nb::dict adapter_dict(const ninfer::LoraAdapterInfo& info) {
    nb::dict entry;
    entry["id"]          = info.name;
    entry["kind"]        = adapter_kind_name(info.kind);
    entry["fingerprint"] = info.fingerprint;
    entry["rank"]        = info.rank;
    entry["sites"]       = info.sites;
    return entry;
}

// ---- generation -----------------------------------------------------------------------------

using Effort = std::variant<std::string, double>;

ninfer::ReasoningEffort parse_effort(const Effort& effort) {
    if (const auto* number = std::get_if<double>(&effort)) {
        return ninfer::ReasoningEffort(*number);
    }
    const std::string& name = std::get<std::string>(effort);
    using Level             = ninfer::ReasoningEffort::Level;
    for (const auto& [text, level] : {std::pair{"none", Level::None},
                                      {"minimal", Level::Minimal},
                                      {"low", Level::Low},
                                      {"medium", Level::Medium},
                                      {"high", Level::High},
                                      {"xhigh", Level::XHigh},
                                      {"max", Level::Max}}) {
        if (name == text) { return level; }
    }
    throw std::invalid_argument("invalid reasoning_effort: " + name);
}

// Chat Completions semantics: none, zero, and a non-thinking minimal turn thinking off; any other
// effort must be one the loaded frontend exposes.
void apply_effort(ninfer::PromptOptions& options, const Effort& requested,
                  const ninfer::PromptCapabilities& capabilities) {
    const ninfer::ReasoningEffort effort = parse_effort(requested);
    if (effort == ninfer::ReasoningEffort::None || effort == ninfer::ReasoningEffort(0.0) ||
        (effort == ninfer::ReasoningEffort::Minimal &&
         capabilities.reasoning_effort.minimal_disables_thinking)) {
        if (!capabilities.enable_thinking) {
            throw std::invalid_argument("the loaded frontend cannot disable thinking");
        }
        options.enable_thinking = false;
        return;
    }
    if (!capabilities.reasoning_effort.supports(effort)) {
        throw std::invalid_argument("reasoning_effort is not supported by the loaded frontend");
    }
    options.enable_thinking  = true;
    options.reasoning_effort = effort;
}

std::string optional_string(const nb::dict& dict, const char* key) {
    if (!dict.contains(key) || dict[key].is_none()) { return {}; }
    return nb::cast<std::string>(dict[key]);
}

// One OpenAI-shaped chat message with text content. Text parts are joined like Chat Completions.
ninfer::ChatMessage to_message(nb::handle item) {
    const auto dict = nb::cast<nb::dict>(item);
    ninfer::ChatMessage message;
    message.role = nb::cast<std::string>(dict["role"]);
    if (message.role == "developer") { message.role = "system"; }
    if (message.role != "system" && message.role != "user" && message.role != "assistant" &&
        message.role != "tool") {
        throw std::invalid_argument("unsupported role: " + message.role);
    }
    const auto append_text = [&](std::string text) {
        if (!message.parts.empty() && !text.empty()) { message.parts.push_back({.text = "\n"}); }
        message.parts.push_back({.text = std::move(text)});
    };
    if (dict.contains("content") && !dict["content"].is_none()) {
        const nb::handle content = dict["content"];
        if (nb::isinstance<nb::str>(content)) {
            append_text(nb::cast<std::string>(content));
        } else {
            for (const nb::handle part : nb::cast<nb::list>(content)) {
                const auto part_dict = nb::cast<nb::dict>(part);
                if (optional_string(part_dict, "type") != "text") {
                    throw std::invalid_argument("message content parts must be text");
                }
                append_text(nb::cast<std::string>(part_dict["text"]));
            }
        }
    }
    message.reasoning_content = optional_string(dict, "reasoning_content");
    message.tool_call_id      = optional_string(dict, "tool_call_id");
    if (dict.contains("tool_calls") && !dict["tool_calls"].is_none()) {
        for (const nb::handle call : nb::cast<nb::list>(dict["tool_calls"])) {
            const auto call_dict = nb::cast<nb::dict>(call);
            const auto function  = nb::cast<nb::dict>(call_dict["function"]);
            message.tool_calls.push_back(
                {.id             = optional_string(call_dict, "id"),
                 .name           = nb::cast<std::string>(function["name"]),
                 .arguments_json = optional_string(function, "arguments")});
        }
    }
    return message;
}

ninfer::LogprobMode parse_logprob_mode(const std::string& mode) {
    if (mode == "model") { return ninfer::LogprobMode::Model; }
    if (mode == "sampler") { return ninfer::LogprobMode::Sampler; }
    throw std::invalid_argument("logprob_mode must be 'model' or 'sampler'");
}

class PyGenerationHandle {
public:
    PyGenerationHandle(EnginePtr engine, ninfer::GenerationHandle handle)
        : engine_(std::move(engine)), sampling_(handle.resolved_sampling()),
          handle_(std::move(handle)) {}

    // Blocks without the GIL. On the main thread a pending signal (Ctrl-C) cancels the request
    // and is raised once the engine has released it.
    ninfer::GenerationResult wait() {
        if (!handle_) { throw std::runtime_error("the generation was already consumed"); }
        ninfer::CancellationView cancellation;
        if (std::this_thread::get_id() == kMainThread) {
            cancellation = ninfer::CancellationView([] {
                nb::gil_scoped_acquire acquire;
                if (PyErr_CheckSignals() != 0) { throw nb::python_error(); }
                return false;
            });
        }
        nb::gil_scoped_release release;
        return handle_.wait(nullptr, cancellation);
    }

    [[nodiscard]] const ninfer::ResolvedSamplingParameters& sampling() const { return sampling_; }

private:
    EnginePtr engine_;
    ninfer::ResolvedSamplingParameters sampling_;
    ninfer::GenerationHandle handle_;
};

// ---- weight table -----------------------------------------------------------------------------

struct PyWeightPlane {
    std::string key;
    std::string suffix;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset_bytes    = 0;
    std::uint64_t row_pitch_bytes = 0;
    nb::object array;
    nb::object host; // CPU view of a releasable object's host copy, else None
};

struct PyWeightObject {
    std::string name;
    std::string format;
    std::vector<std::uint64_t> shape;
    std::string placement;
    std::uintptr_t base = 0;
    std::optional<std::uintptr_t> host_copy;
    std::uint64_t bytes = 0;
    std::vector<PyWeightPlane> planes;
};

struct DtypeInfo {
    const char* name;
    nb::dlpack::dtype dlpack;
};

DtypeInfo dtype_info(ninfer::WeightDtype dtype) {
    using enum ninfer::WeightDtype;
    using Code      = nb::dlpack::dtype_code;
    const auto make = [](const char* name, Code code, std::uint8_t bits) {
        return DtypeInfo{name, {static_cast<std::uint8_t>(code), bits, 1}};
    };
    switch (dtype) {
    case BF16:
        return make("bfloat16", Code::Bfloat, 16);
    case FP32:
        return make("float32", Code::Float, 32);
    case I32:
        return make("int32", Code::Int, 32);
    case F16:
        return make("float16", Code::Float, 16);
    case I8:
        return make("int8", Code::Int, 8);
    case U8:
        return make("uint8", Code::UInt, 8);
    }
    throw std::logic_error("unknown weight dtype");
}

// Planes are row-pitched along axis 0 and dense below it.
nb::object plane_array(const std::byte* base, const ninfer::WeightPlane& plane,
                       const DtypeInfo& dtype, int device_type, int device_id, nb::handle owner) {
    const std::uint64_t itemsize = dtype.dlpack.bits / 8U;
    if (plane.row_pitch_bytes % itemsize != 0) {
        throw std::runtime_error("plane row pitch is not a whole number of elements");
    }
    const std::size_t ndim = plane.shape.size();
    std::vector<std::size_t> shape(plane.shape.begin(), plane.shape.end());
    std::vector<std::int64_t> strides(ndim, 1);
    for (std::size_t axis = ndim; axis-- > 1;) {
        strides[axis - 1] = strides[axis] * static_cast<std::int64_t>(shape[axis]);
    }
    if (ndim > 1) { strides[0] = static_cast<std::int64_t>(plane.row_pitch_bytes / itemsize); }
    nb::ndarray<nb::ro, nb::array_api> array(base + plane.offset_bytes, ndim, shape.data(), owner,
                                             strides.data(), dtype.dlpack, device_type, device_id);
    return nb::cast(array);
}

// ---- engine -------------------------------------------------------------------------------------

class PyEngine {
public:
    PyEngine(ninfer::EngineOptions options, bool prefix_reuse)
        : device_(options.device), prefix_reuse_(prefix_reuse) {
        nb::gil_scoped_release release;
        engine_ = make_engine(std::move(options));
    }

    // The Engine of a ninfer.serve Server, which also reaches the server for owner status.
    PyEngine(EnginePtr engine, int device, bool prefix_reuse,
             std::weak_ptr<ninfer::serve::HttpServer> server)
        : device_(device), prefix_reuse_(prefix_reuse), engine_(std::move(engine)),
          server_(std::move(server)), served_(true) {}

    // A call holds its own reference, so close() on another thread cannot free the Engine under it.
    EnginePtr engine() const {
        if (!engine_) { throw std::runtime_error("the Engine is closed"); }
        return engine_;
    }

    void close() { engine_.reset(); }

    // NInfer never interprets the status: it is serialized here once and published as is.
    void set_owner_status(const nb::dict& status) {
        if (!served_) {
            throw std::runtime_error("set_owner_status needs the Engine of a ninfer.serve Server");
        }
        const std::string json =
            nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(status));
        nb::gil_scoped_release release;
        const std::shared_ptr<ninfer::serve::HttpServer> server = server_.lock();
        if (!server) { throw std::runtime_error("the server is stopped"); }
        server->set_owner_status(json);
    }

    PyGenerationHandle
    submit(const std::variant<std::vector<ninfer::TokenId>, nb::list>& prompt,
           std::uint32_t max_tokens, std::optional<float> temperature,
           std::optional<std::int32_t> top_k, std::optional<float> top_p,
           std::optional<float> min_p, std::optional<float> presence_penalty,
           std::optional<float> frequency_penalty, std::optional<std::uint64_t> seed,
           std::optional<std::string> adapter, bool logprobs, std::uint32_t top_logprobs,
           const std::string& logprob_mode, bool return_token_ids, bool return_routes,
           std::vector<std::string> stop, std::vector<ninfer::TokenId> stop_token_ids,
           std::optional<bool> enable_thinking, std::optional<Effort> reasoning_effort,
           bool preserve_thinking, std::vector<std::string> tools) {
        const EnginePtr owner = engine();
        Engine& target        = *owner;
        ninfer::RequestOptions options;
        auto& execution                   = options.execution;
        execution.requested_output_tokens = max_tokens;
        execution.allow_prefix_reuse      = prefix_reuse_;
        execution.adapter                 = std::move(adapter);
        execution.logprobs                = logprobs;
        execution.top_logprobs            = top_logprobs;
        execution.logprob_mode            = parse_logprob_mode(logprob_mode);
        execution.return_token_ids        = return_token_ids;
        execution.return_routes           = return_routes;
        execution.sampling                = {.temperature       = temperature,
                                             .top_k             = top_k,
                                             .top_p             = top_p,
                                             .min_p             = min_p,
                                             .presence_penalty  = presence_penalty,
                                             .frequency_penalty = frequency_penalty,
                                             .seed              = seed};
        // An unseeded request draws a fresh seed, as serving does, so repeated submissions of one
        // prompt sample independently. The handle reports the seed it used.
        if (!seed) { execution.sampling.seed = std::random_device{}(); }
        options.stop.token_ids = std::move(stop_token_ids);
        for (std::string& text : stop) {
            if (!text.empty()) { options.stop.strings.push_back({.text = std::move(text)}); }
        }

        std::optional<ninfer::PromptInput> chat;
        if (const auto* messages = std::get_if<nb::list>(&prompt)) {
            chat.emplace();
            for (const nb::handle item : *messages) { chat->messages.push_back(to_message(item)); }
            auto& prompt_options             = chat->options;
            prompt_options.enable_thinking   = enable_thinking.value_or(true);
            prompt_options.preserve_thinking = preserve_thinking;
            prompt_options.tool_jsons        = std::move(tools);
            if (reasoning_effort) {
                const bool thinking = enable_thinking.value_or(true);
                apply_effort(prompt_options, *reasoning_effort, target.prompt_capabilities());
                if (enable_thinking && prompt_options.enable_thinking != thinking) {
                    throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
                }
            }
            options.output.preserve_special_tokens = !prompt_options.tool_jsons.empty();
        } else if (enable_thinking || reasoning_effort || !tools.empty()) {
            throw std::invalid_argument(
                "enable_thinking, reasoning_effort and tools apply only to chat messages");
        }

        nb::gil_scoped_release release;
        ninfer::PreparedPrompt prepared =
            chat ? target.prepare(std::move(*chat))
                 : target.prepare_tokens(std::get<std::vector<ninfer::TokenId>>(prompt));
        return {owner, target.submit(std::move(prepared), std::move(options))};
    }

    nb::dict reload_adapter(const std::string& name) {
        const EnginePtr owner = engine();
        ninfer::LoraAdapterInfo info;
        {
            nb::gil_scoped_release release;
            info = owner->reload_adapter(name);
        }
        return adapter_dict(info);
    }

    void suspend(bool release_weights) {
        const EnginePtr owner = engine();
        nb::gil_scoped_release release;
        owner->suspend(release_weights);
    }

    void resume() {
        const EnginePtr owner = engine();
        nb::gil_scoped_release release;
        owner->resume();
    }

    bool suspended() const { return engine()->suspended(); }

    std::uint32_t demand() const { return engine()->demand(); }

    bool wait_demand(double timeout_seconds) const {
        if (!(timeout_seconds >= 0.0)) { throw std::invalid_argument("timeout must be >= 0"); }
        const EnginePtr owner = engine();
        const auto timeout    = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::duration<double>(timeout_seconds));
        nb::gil_scoped_release release;
        return owner->wait_demand(timeout);
    }

    nb::dict activity() const {
        const ninfer::EngineActivity facts = engine()->activity();
        nb::dict values;
        values["in_flight"]                 = facts.in_flight;
        values["pending"]                   = facts.pending;
        values["seconds_since_last_finish"] = facts.seconds_since_last_finish
                                                  ? nb::cast(*facts.seconds_since_last_finish)
                                                  : nb::none();
        return values;
    }

    nb::list models() const {
        const ninfer::LoadSummary load = engine()->load_summary();
        nb::list models;
        nb::dict base;
        base["id"]          = load.model_id;
        base["kind"]        = "base";
        base["fingerprint"] = hex(load.artifact_fingerprint);
        models.append(base);
        for (const auto& adapter : load.lora_adapters) { models.append(adapter_dict(adapter)); }
        return models;
    }

    nb::dict load_summary() const {
        const ninfer::LoadSummary load = engine()->load_summary();
        nb::dict summary;
        summary["target"]               = load.target;
        summary["model_id"]             = load.model_id;
        summary["weights_id"]           = load.weights_id;
        summary["artifact_fingerprint"] = hex(load.artifact_fingerprint);
        summary["load_seconds"]         = load.load_seconds;
        summary["mapped_host_bytes"]    = load.mapped_host_bytes;
        summary["releasable_weight_bytes"] = load.releasable_weight_bytes;
        summary["vision_mode"]          = ninfer::product::vision_mode_name(load.vision_mode);
        summary["vision_mode_reason"]      = load.vision_mode_reason;
        summary["logprobs_supported"]   = load.logprobs_supported;
        summary["lora_rank"]            = load.lora_rank;
        summary["lora_slots"]           = load.lora_slots;
        return summary;
    }

    // The startup device plan that `ninfer-serve` logs as its capacity and state pools.
    nb::dict memory_summary() const {
        const ninfer::MemorySummary memory = engine()->memory_summary();
        nb::dict summary;
        summary["max_context"] = memory.max_context;
        summary["kv_capacity_mode"] =
            memory.kv_capacity_mode == ninfer::KvCapacityMode::Automatic ? "auto" : "explicit";
        summary["kv_capacity"]                 = memory.kv_capacity;
        summary["kv_capacity_page_groups"]     = memory.kv_capacity_page_groups;
        summary["kv_capacity_max_page_groups"] = memory.kv_capacity_max_page_groups;
        summary["kv_cache"]        = ninfer::product::kv_cache_storage_name(memory.kv_cache);
        summary["weights_bytes"]   = memory.weights.capacity_bytes;
        summary["sequence_bytes"]  = memory.sequence.capacity_bytes;
        summary["workspace_bytes"] = memory.workspace.capacity_bytes;
        summary["runtime_reservation_bytes"]     = memory.runtime_reservation_bytes;
        summary["available_after_weights_bytes"] = memory.available_after_weights_bytes;
        summary["available_after_startup_bytes"] = memory.available_after_startup_bytes;
        summary["kv_capacity_headroom_bytes"]    = memory.kv_capacity_headroom_bytes;
        summary["workspace_logical_peak_bytes"]  = memory.workspace_logical_peak_bytes;
        summary["cuda_graph_allowance_bytes"]    = memory.cuda_graph_allowance_bytes;
        summary["cuda_graph_observed_bytes"]     = memory.cuda_graph_observed_bytes;
        summary["cuda_graphs_pending"]           = memory.cuda_graphs_pending;
        summary["kv_payload_bytes"]              = memory.kv_payload_bytes;
        summary["text_kv_bytes"]                 = memory.text_kv_bytes;
        summary["dflash_kv_bytes"]               = memory.dflash_kv_bytes;
        return summary;
    }

    // Mapped-host planes are CPU views by default; mapped_host_device="cuda" views the same pages
    // through their device address instead.
    std::vector<PyWeightObject> weight_table(const std::string& mapped_host_device) const {
        if (mapped_host_device != "cpu" && mapped_host_device != "cuda") {
            throw std::invalid_argument("mapped_host_device must be 'cpu' or 'cuda'");
        }
        const EnginePtr held = engine();
        const auto table     = held->weight_table();
        nb::capsule owner(new EnginePtr(held),
                          [](void* pointer) noexcept { delete static_cast<EnginePtr*>(pointer); });
        std::vector<PyWeightObject> objects;
        objects.reserve(table.size());
        for (const ninfer::WeightObject& weight : table) {
            const bool mapped     = weight.placement == ninfer::WeightPlacement::MappedHost;
            const std::byte* base = weight.base;
            int device_type       = nb::device::cuda::value;
            if (mapped && mapped_host_device == "cpu") {
                device_type = nb::device::cpu::value;
            } else if (mapped) {
                void* device_pointer = nullptr;
                if (cudaSetDevice(device_) != cudaSuccess ||
                    cudaHostGetDevicePointer(&device_pointer, const_cast<std::byte*>(base), 0) !=
                        cudaSuccess) {
                    throw std::runtime_error("no device address for " + weight.name);
                }
                base = static_cast<const std::byte*>(device_pointer);
            }
            const int device_id = device_type == nb::device::cpu::value ? 0 : device_;
            PyWeightObject object{.name      = weight.name,
                                  .format    = std::string(weight.format),
                                  .shape     = weight.shape,
                                  .placement = mapped ? "mapped_host" : "device",
                                  .base      = reinterpret_cast<std::uintptr_t>(base),
                                  .host_copy = std::nullopt,
                                  .bytes     = weight.bytes};
            if (weight.host_copy != nullptr) {
                object.host_copy = reinterpret_cast<std::uintptr_t>(weight.host_copy);
            }
            for (const ninfer::WeightPlane& plane : weight.planes) {
                const DtypeInfo dtype = dtype_info(plane.dtype);
                std::string suffix(plane.suffix);
                object.planes.push_back(
                    {.key             = suffix.empty() ? weight.name : weight.name + "." + suffix,
                     .suffix          = std::move(suffix),
                     .dtype           = dtype.name,
                     .shape           = plane.shape,
                     .offset_bytes    = plane.offset_bytes,
                     .row_pitch_bytes = plane.row_pitch_bytes,
                     .array = plane_array(base, plane, dtype, device_type, device_id, owner),
                     .host  = weight.host_copy == nullptr
                                  ? nb::none()
                                  : plane_array(weight.host_copy, plane, dtype,
                                                nb::device::cpu::value, 0, owner)});
            }
            objects.push_back(std::move(object));
        }
        return objects;
    }

private:
    int device_ = 0;
    bool prefix_reuse_;
    EnginePtr engine_;
    std::weak_ptr<ninfer::serve::HttpServer> server_;
    bool served_ = false;
};

// ---- server -------------------------------------------------------------------------------------

namespace serve = ninfer::serve;

// ninfer-serve inside this process on an Engine Python shares: bind, load, warm up, then accept
// connections on a background thread.
class PyServer {
public:
    PyServer(const std::vector<std::string>& args, bool releasable_weights) {
        std::vector<std::string> argv{"ninfer-serve"};
        argv.insert(argv.end(), args.begin(), args.end());
        std::vector<char*> pointers;
        for (std::string& arg : argv) { pointers.push_back(arg.data()); }
        options_ = serve::parse_serve_options(static_cast<int>(pointers.size()), pointers.data());
        if (options_.help_requested) {
            throw std::invalid_argument(serve::serve_usage_text("ninfer.serve"));
        }
        options_.releasable_weights = options_.releasable_weights || releasable_weights;

        nb::gil_scoped_release release;
        if (!options_.slot_save_path.empty()) {
            std::error_code error;
            std::filesystem::create_directories(options_.slot_save_path, error);
            if (error || !std::filesystem::is_directory(options_.slot_save_path, error)) {
                throw std::invalid_argument("--slot-save-path is not a usable directory: " +
                                            options_.slot_save_path);
            }
        }
        http_ = std::make_shared<serve::HttpServer>(options_);
        if (!http_->bind()) {
            throw std::runtime_error("failed to bind " + options_.host + ':' +
                                     std::to_string(options_.port));
        }
        ninfer::EngineOptions engine_options = serve::engine_options(options_);
        // Suspend and resume run on the owner's thread; the server publishes each transition.
        engine_options.state_listener =
            [server = std::weak_ptr(http_)](const ninfer::EngineStateEvent& event) {
                if (const auto http = server.lock()) { http->publish_engine_state(event); }
            };
        engine_  = make_engine(std::move(engine_options));
        service_ = std::make_unique<serve::GenerationService>(options_, engine_);
        http_->attach(*service_);
        service_->warmup();
        thread_ = std::thread([this] {
            try {
                (void)http_->listen();
            } catch (const std::exception& error) {
                serve::write_console_log(serve::ConsoleLogLevel::Error, error.what());
            }
            finished_ = true;
        });
        while (!http_->listening() && !finished_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (finished_) {
            thread_.join();
            throw std::runtime_error("the HTTP server stopped before it accepted connections");
        }
        serve::write_console_log(serve::ConsoleLogLevel::Info,
                                 "listening on " + url() +
                                     " (model id: " + http_->public_model_id() + ')');
    }

    PyServer(const PyServer&)            = delete;
    PyServer& operator=(const PyServer&) = delete;

    ~PyServer() { stop(); }

    // Waiting requests fail with 503, running ones finish, then the server drops its Engine.
    void stop() {
        std::optional<nb::gil_scoped_release> release;
        if (PyGILState_Check()) { release.emplace(); }
        std::lock_guard lock(stop_mutex_);
        if (!http_) { return; }
        engine_->cancel_admission_waits();
        http_->stop();
        if (thread_.joinable()) { thread_.join(); }
        http_.reset();
        service_.reset();
        engine_.reset();
    }

    PyEngine engine() const {
        std::lock_guard lock(stop_mutex_);
        if (!engine_) { throw std::runtime_error("the server is stopped"); }
        return PyEngine(engine_, options_.device, options_.allow_prefix_reuse, http_);
    }

    [[nodiscard]] std::string url() const {
        return "http://" + options_.host + ':' + std::to_string(options_.port);
    }

    [[nodiscard]] int port() const { return options_.port; }

private:
    serve::ServeOptions options_;
    mutable std::mutex stop_mutex_;
    EnginePtr engine_;
    std::unique_ptr<serve::GenerationService> service_;
    std::shared_ptr<serve::HttpServer> http_;
    std::atomic<bool> finished_{false};
    std::thread thread_;
};

// `kv_capacity` mirrors `--kv-capacity N|auto`.
using KvCapacityArgument = std::variant<std::uint32_t, std::string>;

ninfer::EngineOptions
engine_options(std::string artifact, int device, std::uint32_t max_context,
               const std::optional<KvCapacityArgument>& kv_capacity, std::uint32_t max_concurrency,
               std::uint32_t max_pending_requests, std::uint32_t pending_timeout_ms,
               std::uint32_t prefill_chunk, const std::optional<std::string>& kv_cache,
               const std::string& spec, std::uint32_t draft_tokens,
               std::optional<std::string> vision, std::optional<std::string> lora_dir,
               std::uint32_t lora_slots, std::int32_t lora_rank,
               std::optional<std::string> continuation_cache,
               std::optional<std::string> continuation_cache_dir, bool repetition_guard,
               bool cuda_graph, bool releasable_weights) {
    ninfer::EngineOptions options;
    options.artifact_path = std::move(artifact);
    options.device        = device;
    options.max_context   = max_context;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(max_context);
    if (kv_capacity) {
        if (const auto* tokens = std::get_if<std::uint32_t>(&*kv_capacity)) {
            options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(*tokens);
        } else if (std::get<std::string>(*kv_capacity) == "auto") {
            options.kv_capacity = ninfer::KvCapacityPolicy::automatic();
        } else {
            throw std::invalid_argument("kv_capacity must be a token count or 'auto'");
        }
    }
    options.max_concurrency      = max_concurrency;
    options.max_pending_requests = max_pending_requests;
    options.pending_timeout_ms   = pending_timeout_ms;
    options.prefill_chunk        = prefill_chunk;
    if (kv_cache) { options.kv_cache = ninfer::product::parse_kv_cache_storage(*kv_cache); }
    if (spec != "none") {
        options.speculative.backend      = ninfer::product::parse_speculative_backend(spec);
        options.speculative.draft_tokens = draft_tokens;
    }
    ninfer::product::validate_speculative_cli_options(options.speculative);
    if (vision) { options.vision_mode = ninfer::product::parse_vision_mode(*vision); }
    if (lora_dir) {
        options.lora.directory    = *lora_dir;
        options.lora.slots        = lora_slots;
        options.lora.rank_ceiling = lora_rank;
    }
    // Serving's rule: a cache directory without explicit tiers enables the persistent tier. The
    // directory also holds the artifact fingerprint records that skip the cold-load scan.
    if (continuation_cache_dir) {
        options.continuation_cache.directory = *continuation_cache_dir;
        options.continuation_cache.tiers     = ninfer::ContinuationCacheTiers::L1L2L3;
    }
    if (continuation_cache) {
        options.continuation_cache.tiers =
            ninfer::product::parse_continuation_cache_tiers(*continuation_cache);
    }
    if (options.continuation_cache.tiers == ninfer::ContinuationCacheTiers::L1L2L3 &&
        options.continuation_cache.directory.empty()) {
        throw std::invalid_argument("continuation_cache 'l1-l2-l3' needs continuation_cache_dir");
    }
    options.repetition_guard.enabled = repetition_guard;
    options.use_cuda_graph           = cuda_graph;
    options.releasable_weights       = releasable_weights;
    return options;
}

} // namespace

NB_MODULE(ninfer, m) {
    m.doc() = "In-process NInfer Engine: generation, adapter reload, zero-copy weight views and "
              "the HTTP server on a shared Engine.";

    static nb::exception<ninfer::RequestError> request_error(m, "RequestError", PyExc_RuntimeError);
    static nb::exception<ninfer::AdapterReloadError> reload_error(m, "AdapterReloadError",
                                                                  PyExc_RuntimeError);
    nb::register_exception_translator([](const std::exception_ptr& pointer, void*) {
        try {
            std::rethrow_exception(pointer);
        } catch (const ninfer::RequestError& error) {
            nb::object exception   = request_error(error.what());
            exception.attr("kind") = request_error_name(error.kind());
            PyErr_SetObject(request_error.ptr(), exception.ptr());
        } catch (const ninfer::AdapterReloadError& error) {
            using enum ninfer::AdapterReloadFailure;
            nb::object exception     = reload_error(error.what());
            exception.attr("reason") = error.reason() == UnknownAdapter    ? "unknown_adapter"
                                       : error.reason() == ProfileMismatch ? "profile_mismatch"
                                                                           : "invalid_file";
            PyErr_SetObject(reload_error.ptr(), exception.ptr());
        }
    });

    nb::class_<ninfer::GenerationResult>(m, "GenerationResult")
        .def_ro("prompt_token_ids", &ninfer::GenerationResult::prompt_token_ids)
        .def_ro("token_ids", &ninfer::GenerationResult::generated_token_ids)
        .def_ro("token_logprobs", &ninfer::GenerationResult::generated_token_logprobs)
        .def_prop_ro("routes",
                     [](ninfer::GenerationResult& result) -> nb::object {
                         auto& trace = result.routes;
                         if (trace.ids.empty()) { return nb::none(); }
                         const auto tokens = trace.ids.size() / (trace.layers * trace.top_k);
                         return nb::ndarray<nb::numpy, std::uint8_t>(
                                    trace.ids.data(), {tokens, trace.layers, trace.top_k},
                                    nb::find(&result))
                             .cast();
                     })
        .def_ro("content", &ninfer::GenerationResult::content)
        .def_ro("reasoning", &ninfer::GenerationResult::reasoning)
        .def_ro("reused_prompt_tokens", &ninfer::GenerationResult::reused_prompt_tokens)
        .def_ro("slot", &ninfer::GenerationResult::slot)
        .def_prop_ro(
            "prompt_tokens",
            [](const ninfer::GenerationResult& result) { return result.prompt.prompt_tokens; })
        .def_prop_ro("finish_reason",
                     [](const ninfer::GenerationResult& result) {
                         return finish_reason_name(result.finish_reason);
                     })
        .def_prop_ro("tool_calls",
                     [](const ninfer::GenerationResult& result) {
                         nb::list calls;
                         for (const auto& call : result.tool_calls) {
                             calls.append(nb::make_tuple(call.id, call.name, call.arguments_json));
                         }
                         return calls;
                     })
        .def_prop_ro("timings", [](const ninfer::GenerationResult& result) {
            nb::dict timings;
            timings["queue_seconds"]   = result.timings.queue_seconds;
            timings["prefill_seconds"] = result.timings.prefill_seconds;
            timings["decode_seconds"]  = result.timings.decode_seconds;
            timings["total_seconds"]   = result.timings.total_seconds;
            return timings;
        });

    nb::class_<PyGenerationHandle>(m, "GenerationHandle")
        .def("wait", &PyGenerationHandle::wait)
        .def_prop_ro("sampling", [](const PyGenerationHandle& handle) {
            const auto& sampling = handle.sampling();
            nb::dict values;
            values["temperature"]       = sampling.temperature;
            values["top_k"]             = sampling.top_k;
            values["top_p"]             = sampling.top_p;
            values["min_p"]             = sampling.min_p;
            values["presence_penalty"]  = sampling.presence_penalty;
            values["frequency_penalty"] = sampling.frequency_penalty;
            values["seed"]              = sampling.seed;
            return values;
        });

    nb::class_<PyWeightPlane>(m, "WeightPlane")
        .def_ro("key", &PyWeightPlane::key)
        .def_ro("suffix", &PyWeightPlane::suffix)
        .def_ro("dtype", &PyWeightPlane::dtype)
        .def_ro("shape", &PyWeightPlane::shape)
        .def_ro("offset_bytes", &PyWeightPlane::offset_bytes)
        .def_ro("row_pitch_bytes", &PyWeightPlane::row_pitch_bytes)
        .def_ro("host", &PyWeightPlane::host)
        .def(
            "__dlpack__",
            [](const PyWeightPlane& plane, nb::kwargs kwargs) {
                return plane.array.attr("__dlpack__")(**kwargs);
            },
            "kwargs"_a)
        .def("__dlpack_device__",
             [](const PyWeightPlane& plane) { return plane.array.attr("__dlpack_device__")(); });

    nb::class_<PyWeightObject>(m, "WeightObject")
        .def_ro("name", &PyWeightObject::name)
        .def_ro("format", &PyWeightObject::format)
        .def_ro("shape", &PyWeightObject::shape)
        .def_ro("placement", &PyWeightObject::placement)
        .def_ro("base", &PyWeightObject::base)
        .def_ro("host_copy", &PyWeightObject::host_copy)
        .def_ro("bytes", &PyWeightObject::bytes)
        .def_ro("planes", &PyWeightObject::planes);

    nb::class_<PyEngine>(m, "Engine")
        .def(
            "__init__",
            [](PyEngine* self, std::string artifact, int device, std::uint32_t max_context,
               const std::optional<KvCapacityArgument>& kv_capacity, std::uint32_t max_concurrency,
               std::uint32_t max_pending_requests, std::uint32_t pending_timeout_ms,
               std::uint32_t prefill_chunk, const std::optional<std::string>& kv_cache,
               const std::string& spec, std::uint32_t draft_tokens,
               std::optional<std::string> vision, std::optional<std::string> lora_dir,
               std::uint32_t lora_slots, std::int32_t lora_rank,
               std::optional<std::string> continuation_cache,
               std::optional<std::string> continuation_cache_dir, bool prefix_reuse,
               bool repetition_guard, bool cuda_graph, bool releasable_weights) {
                new (self) PyEngine(
                    engine_options(std::move(artifact), device, max_context, kv_capacity,
                                   max_concurrency, max_pending_requests, pending_timeout_ms,
                                   prefill_chunk, kv_cache, spec, draft_tokens, std::move(vision),
                                   std::move(lora_dir), lora_slots, lora_rank,
                                   std::move(continuation_cache), std::move(continuation_cache_dir),
                                   repetition_guard, cuda_graph, releasable_weights),
                    prefix_reuse);
            },
            "artifact"_a, nb::kw_only(), "device"_a = 0, "max_context"_a = 2048,
            "kv_capacity"_a = nb::none(), "max_concurrency"_a = 1, "max_pending_requests"_a = 16,
            "pending_timeout_ms"_a = 30000, "prefill_chunk"_a = 1024, "kv_cache"_a = nb::none(),
            "spec"_a = "none", "draft_tokens"_a = 0, "vision"_a = nb::none(),
            "lora_dir"_a = nb::none(), "lora_slots"_a = 2, "lora_rank"_a = 0,
            "continuation_cache"_a = nb::none(), "continuation_cache_dir"_a = nb::none(),
            "prefix_reuse"_a = true, "repetition_guard"_a = true, "cuda_graph"_a = true,
            "releasable_weights"_a = false)
        .def("submit", &PyEngine::submit, "prompt"_a, nb::kw_only(), "max_tokens"_a = 0,
             "temperature"_a = nb::none(), "top_k"_a = nb::none(), "top_p"_a = nb::none(),
             "min_p"_a = nb::none(), "presence_penalty"_a = nb::none(),
             "frequency_penalty"_a = nb::none(), "seed"_a = nb::none(), "adapter"_a = nb::none(),
             "logprobs"_a = false, "top_logprobs"_a = 0, "logprob_mode"_a = "model",
             "return_token_ids"_a = false, "return_routes"_a = false,
             "stop"_a           = std::vector<std::string>{},
             "stop_token_ids"_a = std::vector<ninfer::TokenId>{}, "enable_thinking"_a = nb::none(),
             "reasoning_effort"_a = nb::none(), "preserve_thinking"_a = true,
             "tools"_a = std::vector<std::string>{})
        .def("reload_adapter", &PyEngine::reload_adapter, "name"_a)
        .def("suspend", &PyEngine::suspend, nb::kw_only(), "release_weights"_a = false)
        .def("resume", &PyEngine::resume)
        .def_prop_ro("suspended", &PyEngine::suspended)
        .def("demand", &PyEngine::demand)
        .def("wait_demand", &PyEngine::wait_demand, "timeout_s"_a)
        .def("activity", &PyEngine::activity)
        .def("set_owner_status", &PyEngine::set_owner_status, "status"_a)
        .def("models", &PyEngine::models)
        .def("load_summary", &PyEngine::load_summary)
        .def("memory_summary", &PyEngine::memory_summary)
        .def("weight_table", &PyEngine::weight_table, nb::kw_only(), "mapped_host_device"_a = "cpu")
        .def("close", &PyEngine::close);

    nb::class_<PyServer>(m, "Server")
        .def_prop_ro("engine", &PyServer::engine)
        .def_prop_ro("url", &PyServer::url)
        .def_prop_ro("port", &PyServer::port)
        .def("stop", &PyServer::stop)
        .def("__enter__", [](nb::handle self) { return self; })
        .def("__exit__", [](PyServer& server, nb::args) { server.stop(); });

    m.def(
        "serve",
        [](const std::vector<std::string>& argv, bool releasable_weights) {
            return new PyServer(argv, releasable_weights);
        },
        "argv"_a, nb::kw_only(), "releasable_weights"_a = false, nb::rv_policy::take_ownership);
}
