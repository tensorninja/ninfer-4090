#pragma once

// OpenAI wire-format layer: parses request JSON into the internal GenerationRequest
// and serializes internal results back into OpenAI Chat Completions bodies/chunks.
// This layer knows nothing about the engine; it only speaks the OpenAI schema.

#include "serve/request.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

// ApiError, ApiException, RequestLimits, and CompletionUsage are the wire-format
// independent request/error types; they live in request.h and are shared by the
// OpenAI and Anthropic schema layers.

// Parse an already-decoded JSON body into a GenerationRequest. Throws ApiException
// on malformed or unsupported requests (n>1, tools, non-text response_format, ...).
GenerationRequest parse_chat_completion_request(const nlohmann::json& body,
                                                const RequestLimits& limits);

std::optional<bool> parse_openai_preserve_thinking(const nlohmann::json& body);

std::optional<std::uint32_t> parse_openai_logprobs(const nlohmann::json& body, bool enabled,
                                                   const RequestLimits& limits, const char* field);
nlohmann::json logprob_entries(std::span<const TokenLogprob> scores, OutputChannel channel);

std::optional<ReasoningEffort> parse_numeric_effort(const nlohmann::json& value,
                                                    const RequestLimits& limits, const char* param);

// Chat Completions `return_token_ids`: the ids the request prefilled and every id it committed,
// written as top-level `prompt_token_ids` and `choices[0].token_ids`. With logprobs, the score of
// each committed id is written as `choices[0].token_logprobs`, a non-finite score as null.
struct TokenTrace {
    std::span<const TokenId> prompt_token_ids;
    std::span<const TokenId> token_ids;
    bool scored = false;
    std::span<const float> token_logprobs;
};

// Non-streaming chat completion response body (JSON string). When `reasoning` is
// non-empty it is attached as `message.reasoning_content` (the DeepSeek/vLLM-style
// convention consumed by Chatbox, Open WebUI, etc.), leaving `content` = answer.
// When `usage.has_timings` is set, a llama.cpp-compatible top-level `timings`
// block is included so proxies (llama-swap) can derive Prefill/Decode rates.
std::string make_chat_completion_response(const std::string& id, const std::string& model,
                                          std::int64_t created, const std::string& content,
                                          const std::string& reasoning, const char* finish_reason,
                                          const CompletionUsage& usage,
                                          const std::vector<TokenLogprob>* scores = nullptr,
                                          const TokenTrace* trace                 = nullptr);
// A response carrying tool calls. `finish_reason` is "tool_calls" only when every call completed;
// a call the output cut short keeps its partial arguments and the engine's reason ("length").
std::string make_chat_completion_tool_response(const std::string& id, const std::string& model,
                                               std::int64_t created, const std::string& content,
                                               const std::string& reasoning,
                                               const std::vector<ToolCall>& tool_calls,
                                               const char* finish_reason,
                                               const CompletionUsage& usage,
                                               const std::vector<TokenLogprob>* scores = nullptr,
                                               const TokenTrace* trace                 = nullptr);

// Streaming SSE event strings ("data: {...}\n\n"). The first chunk carries the
// assistant role; reasoning chunks carry `reasoning_content` deltas (the <think>
// block), content chunks carry `content` deltas; the final chunk carries the
// finish_reason with an empty delta. Per the OpenAI stream_options contract, when
// usage reporting is enabled every content-bearing chunk carries `usage: null`
// and a single dedicated usage chunk (empty choices) is emitted before [DONE];
// pass include_usage accordingly.
std::string make_chat_chunk_role(const std::string& id, const std::string& model,
                                 std::int64_t created, bool include_usage);
std::string make_chat_chunk_reasoning(const std::string& id, const std::string& model,
                                      std::int64_t created, const std::string& delta_text,
                                      bool include_usage,
                                      std::span<const TokenLogprob> scores = {});
std::string make_chat_chunk_content(const std::string& id, const std::string& model,
                                    std::int64_t created, const std::string& delta_text,
                                    bool include_usage, std::span<const TokenLogprob> scores = {});
// A streamed tool call, in OpenAI's grammar: the first chunk for call `index` carries its id,
// type and name with empty arguments; later chunks carry only argument fragments. The fragments
// concatenate to the call's arguments, whose closing `}` arrives only when the call completes.
std::string make_chat_chunk_tool_call_begin(const std::string& id, const std::string& model,
                                            std::int64_t created, std::size_t index,
                                            const ToolCall& call, bool include_usage);
std::string make_chat_chunk_tool_call_arguments(const std::string& id, const std::string& model,
                                                std::int64_t created, std::size_t index,
                                                const std::string& delta, bool include_usage);
// Final chunk: `delta: {}` with finish_reason. When `usage.has_timings` is set a
// top-level `timings` block is included (matching llama.cpp's stream convention)
// so proxies can derive per-request rates from the final chunk alone. A `trace` is written as
// in a non-streaming response.
std::string make_chat_chunk_final(const std::string& id, const std::string& model,
                                  std::int64_t created, const char* finish_reason,
                                  bool include_usage, const CompletionUsage& usage = {},
                                  const TokenTrace* trace = nullptr);
// Dedicated usage chunk: `choices: []` with the request's token usage. Emitted
// only when stream_options.include_usage is true.
std::string make_chat_chunk_usage(const std::string& id, const std::string& model,
                                  std::int64_t created, const CompletionUsage& usage);
std::string sse_done();

// /v1/models payloads. `context_window` is the serving max-context, reported
// so clients can size prompts without a llama.cpp /props or vLLM
// max_model_len to read. `modalities` mirrors the llama.cpp /props shape so
// clients can tell a vision-enabled server from a text-only one behind the
// same model id; a server without the field is read as text-only.
enum class ModelEndpoint : std::uint8_t { Generation, Decisions, Embeddings };

using ninfer::kMaxTopLogprobs;

struct OpenAIModel {
    std::string id;
    std::uint32_t context_window   = 0;
    bool vision                    = false;
    ModelEndpoint endpoint         = ModelEndpoint::Generation;
    PromptCapabilities prompt_capabilities;
    bool thinking_by_default       = true;
    std::uint32_t max_state_tokens = 0;
    // Embedding models: the adapter's widths, item limit, default instruction and model card.
    std::uint32_t embedding_dimensions = 0;
    std::vector<std::uint32_t> matryoshka_dimensions;
    std::uint32_t max_item_tokens = 0;
    std::string default_instruction;
    std::string description;
    std::string release_date;
    std::string fingerprint;
};

ApiError adapter_reload_error(const AdapterReloadError& error);
std::string make_adapter_reload(std::string_view model, const LoraAdapterInfo& info);

// A decision adapter's model object. The lane context bounds both the target's declared
// state-plus-branch row (`context_window`) and its state (`max_state_tokens`).
OpenAIModel decision_model(std::string id, const DecisionLimits& limits, std::uint32_t max_context,
                           bool vision);
// An embedding adapter's model object, served by its pool name at the server's context.
OpenAIModel embedding_model(const LoraAdapterInfo& adapter, std::uint32_t max_context, bool vision);

std::string make_models_list(std::span<const OpenAIModel> models, std::int64_t created);
std::string make_model_object(const OpenAIModel& model, std::int64_t created);

// Error object body.
std::string make_error_body(const ApiError& error);

// Identifiers / timestamps.
std::string new_chat_completion_id();
std::int64_t unix_time_now();

} // namespace ninfer::serve
