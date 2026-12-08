// Contract test for the Anthropic Messages serving layer: request parsing
// (system field, string + block content, tool_use/tool_result round-trip,
// tool_choice/thinking/sampling mapping, unsupported-content rejection),
// non-streaming response + streaming SSE event shapes, stop_reason mapping,
// count_tokens body, and Anthropic error body. This is the schema boundary
// consumed by Claude Code / other Anthropic clients.

#include "serve/anthropic_schema.h"
#include "serve/request.h"
#include "serve/translate.h"

#if NINFER_BUILD_QWEN4_35B_A3B
#    include <ninfer/targets/qwen4/frontend.h>
#endif

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace ninfer::serve;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

bool throws_api(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException&) { return true; } catch (...) {
        return false;
    }
    return false;
}

std::string api_code(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException& error) { return error.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

RequestLimits default_limits() {
    RequestLimits limits;
    limits.default_max_tokens = 512;
    return limits;
}

ServeOptions default_server() { return ServeOptions{}; }

ninfer::PromptCapabilities effort_capabilities() {
    ninfer::PromptCapabilities capabilities;
    capabilities.enable_thinking                 = true;
    capabilities.reasoning_effort.low            = true;
    capabilities.reasoning_effort.medium         = true;
    capabilities.reasoning_effort.xhigh          = true;
    capabilities.reasoning_effort.default_effort = ninfer::ReasoningEffort::XHigh;
    return capabilities;
}

ninfer::OwnedMedia fake_media(const ContentPart& part) {
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.bytes.push_back(0);
    media.media_type = part.source.media_type;
    return media;
}

ninfer::PromptInput translate(const GenerationRequest& req) {
    const ServeOptions server = default_server();
    return to_prompt_input(req, resolve_prompt_semantics(req, server, effort_capabilities()),
                           fake_media);
}

std::string joined_text(const ninfer::ChatMessage& message) {
    std::string text;
    for (const ninfer::MessagePart& part : message.parts) {
        if (part.kind == ninfer::MessagePartKind::Text) { text += part.text; }
    }
    return text;
}

// Parse an Anthropic SSE event ("event: <type>\ndata: <json>\n\n") into its JSON
// payload, optionally returning the event-type line.
Json parse_sse(const std::string& event, std::string* out_type = nullptr) {
    const std::string ev_prefix   = "event: ";
    const std::string data_marker = "\ndata: ";
    const std::string suffix      = "\n\n";
    if (event.rfind(ev_prefix, 0) != 0) { throw std::runtime_error("bad SSE framing: " + event); }
    const std::size_t data_pos = event.find(data_marker);
    if (data_pos == std::string::npos) { throw std::runtime_error("no data line: " + event); }
    if (out_type != nullptr) {
        *out_type = event.substr(ev_prefix.size(), data_pos - ev_prefix.size());
    }
    const std::size_t json_begin = data_pos + data_marker.size();
    if (event.size() < json_begin + suffix.size()) {
        throw std::runtime_error("short SSE: " + event);
    }
    return Json::parse(event.substr(json_begin, event.size() - json_begin - suffix.size()));
}

int test_parse_basic_and_system() {
    int failures                = 0;
    const Json body             = {{"model", "claude-sonnet-4-5"},
                                   {"max_tokens", 256},
                                   {"system", "be terse"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
    const GenerationRequest req = parse_messages_request(body, default_limits());
    failures += check(req.model == "claude-sonnet-4-5", "model echoed verbatim");
    failures += check(req.max_tokens == 256 && req.max_tokens_set, "max_tokens parsed");
    failures += check(req.messages.size() == 2, "system + user turns");
    failures += check(req.messages[0].role == "system", "system turn is first");
    failures += check(req.messages[0].content[0].text == "be terse", "system text carried");
    failures += check(req.messages[1].role == "user", "user turn follows system");
    failures += check(req.messages[1].content[0].text == "hello", "user text carried");
    failures += check(!req.stream, "stream defaults false");
    return failures;
}

int test_parse_system_array_and_blocks() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"max_tokens", 16},
        {"system", Json::array({Json{{"type", "text"}, {"text", "a"}},
                                Json{{"type", "text"}, {"text", "b"}}})},
        {"messages",
         Json::array({Json{{"role", "user"},
                           {"content", Json::array({Json{{"type", "text"}, {"text", "x"}},
                                                    Json{{"type", "text"}, {"text", "y"}}})}}})}};
    const GenerationRequest req = parse_messages_request(body, default_limits());
    failures += check(req.messages[0].role == "system", "system first");
    failures += check(req.messages[0].content[0].text == "a\nb", "system blocks joined");
    const ninfer::PromptInput prompt = translate(req);
    failures += check(prompt.messages.size() == 2, "flattened system + user");
    failures += check(joined_text(prompt.messages[1]) == "x\ny", "user blocks joined");
    return failures;
}

// Regression: Claude Code (v2.1.x) injects "system reminders" as system-role
// messages inside the messages array (in addition to the top-level `system`
// field). Earlier we rejected those with 400 "message role must be 'user' or
// 'assistant'". They must instead fold into the single leading system turn so the
// Qwen template (which drops non-leading system turns) keeps the content.
int test_system_role_in_messages_folds() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"max_tokens", 16},
        {"system", "top-level system"},
        {"messages", Json::array({
                         Json{{"role", "user"}, {"content", "hello"}},
                         Json{{"role", "system"}, {"content", "reminder from messages"}},
                     })}};
    const GenerationRequest req = parse_messages_request(body, default_limits());
    // Exactly one leading system turn (top-level + in-array folded), then the user.
    failures += check(req.messages.size() == 2, "system folded, user kept");
    failures += check(req.messages[0].role == "system", "single leading system turn");
    failures += check(req.messages[0].content[0].text == "top-level system\nreminder from messages",
                      "top-level + in-array system merged in order");
    failures += check(req.messages[1].role == "user" && req.messages[1].content[0].text == "hello",
                      "user turn preserved");

    // Also works with array-of-text-blocks content and no top-level system.
    const Json blocks_body = {
        {"model", "m"},
        {"max_tokens", 16},
        {"messages", Json::array({
                         Json{{"role", "user"}, {"content", "hi"}},
                         Json{{"role", "system"},
                              {"content", Json::array({Json{{"type", "text"}, {"text", "r"}}})}},
                     })}};
    const GenerationRequest breq = parse_messages_request(blocks_body, default_limits());
    failures += check(breq.messages.size() == 2 && breq.messages[0].role == "system" &&
                          breq.messages[0].content[0].text == "r",
                      "in-array system text block folded without top-level system");
    return failures;
}

int test_missing_and_bad_fields() {
    int failures        = 0;
    const Json no_model = {{"max_tokens", 8},
                           {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    failures += check(throws_api([&] { (void)parse_messages_request(no_model, default_limits()); }),
                      "missing model rejected");

    const Json bad_role = {
        {"model", "m"},
        {"max_tokens", 8},
        {"messages", Json::array({Json{{"role", "developer"}, {"content", "hi"}}})}};
    failures += check(throws_api([&] { (void)parse_messages_request(bad_role, default_limits()); }),
                      "unknown message role rejected");

    const Json empty_msgs = {{"model", "m"}, {"max_tokens", 8}, {"messages", Json::array()}};
    failures +=
        check(throws_api([&] { (void)parse_messages_request(empty_msgs, default_limits()); }),
              "empty messages rejected");

    const Json bad_max = {{"model", "m"},
                          {"max_tokens", 0},
                          {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    failures += check(throws_api([&] { (void)parse_messages_request(bad_max, default_limits()); }),
                      "non-positive max_tokens rejected");

    // Omitting max_tokens falls back to the server default (lenient vs the API).
    const Json no_max           = {{"model", "m"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    const GenerationRequest req = parse_messages_request(no_max, default_limits());
    failures += check(req.max_tokens == 512 && !req.max_tokens_set, "max_tokens default applied");
    return failures;
}

int test_parse_image() {
    const Json body = {
        {"model", "m"},
        {"max_tokens", 8},
        {"messages", Json::array({Json{
                         {"role", "user"},
                         {"content", Json::array({Json{{"type", "image"},
                                                       {"source", Json{{"type", "base64"},
                                                                       {"media_type", "image/png"},
                                                                       {"data", "AA=="}}}}})}}})}};
    const GenerationRequest req      = parse_messages_request(body, default_limits());
    const ninfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures += check(req.messages[0].content[0].kind == ContentKind::Image,
                      "Anthropic image kind preserved");
    failures += check(req.messages[0].content[0].source.value == "data:image/png;base64,AA==",
                      "Anthropic base64 converted to data URI");
    failures += check(prompt.messages[0].parts[0].kind == ninfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[0].media.kind == ninfer::MediaKind::Image,
                      "Anthropic image translated to structured chat part");
    return failures;
}

int test_tools_and_choice() {
    int failures = 0;
    const Json tool =
        Json{{"name", "get_weather"},
             {"description", "Look up weather"},
             {"input_schema", Json{{"type", "object"},
                                   {"properties", Json{{"city", Json{{"type", "string"}}}}},
                                   {"required", Json::array({"city"})}}}};
    Json body = {
        {"model", "m"},
        {"max_tokens", 8},
        {"tools", Json::array({tool})},
        {"tool_choice", Json{{"type", "auto"}}},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "weather in Paris?"}}})}};

    const GenerationRequest req = parse_messages_request(body, default_limits());
    failures += check(req.tools.size() == 1, "one tool parsed");
    failures += check(req.tools[0].name == "get_weather", "tool name parsed");
    failures += check(req.tool_choice.mode == ToolChoiceMode::Auto, "auto -> Auto");
    failures += check(req.uses_tools(), "uses_tools true");
    failures += check(to_request_options(req, default_server(), ResolvedPromptSemantics{})
                          .output.preserve_special_tokens,
                      "active tools preserve special tokens in Engine output");
    // definition_json must be a normalized OpenAI function-tool object for the
    // Qwen <tools> renderer.
    const Json def = Json::parse(req.tools[0].definition_json);
    failures += check(def.at("type") == "function", "definition type function");
    failures += check(def.at("function").at("name") == "get_weather", "definition name");
    failures += check(def.at("function").at("parameters").at("required").at(0) == "city",
                      "input_schema mapped to parameters");
    failures += check(def.at("function").at("strict") == false, "strict defaulted false");

    Json any           = body;
    any["tool_choice"] = Json{{"type", "any"}};
    failures += check(parse_messages_request(any, default_limits()).tool_choice.mode ==
                          ToolChoiceMode::Required,
                      "any -> Required");

    Json none           = body;
    none["tool_choice"] = Json{{"type", "none"}};
    failures += check(parse_messages_request(none, default_limits()).tool_choice.mode ==
                          ToolChoiceMode::None,
                      "none -> None");

    Json named                        = body;
    named["tool_choice"]              = Json{{"type", "tool"}, {"name", "get_weather"}};
    const GenerationRequest named_req = parse_messages_request(named, default_limits());
    failures += check(named_req.tool_choice.mode == ToolChoiceMode::Named &&
                          named_req.tool_choice.name == "get_weather",
                      "tool+name -> Named");

    Json unknown           = body;
    unknown["tool_choice"] = Json{{"type", "tool"}, {"name", "nope"}};
    failures += check(throws_api([&] { (void)parse_messages_request(unknown, default_limits()); }),
                      "unknown named tool rejected");

    Json server_tool     = body;
    server_tool["tools"] = Json::array({Json{{"type", "bash_20250124"}, {"name", "bash"}}});
    failures +=
        check(throws_api([&] { (void)parse_messages_request(server_tool, default_limits()); }),
              "server tool without input_schema rejected");

    const std::string max_name(128, 'a');
    Json max_tool          = tool;
    max_tool["name"]       = max_name;
    Json max_name_body     = body;
    max_name_body["tools"] = Json::array({max_tool});
    failures +=
        check(parse_messages_request(max_name_body, default_limits()).tools[0].name == max_name,
              "128-character Anthropic tool name accepted");

    Json too_long_tool     = tool;
    too_long_tool["name"]  = std::string(129, 'a');
    Json too_long_body     = body;
    too_long_body["tools"] = Json::array({too_long_tool});
    failures +=
        check(throws_api([&] { (void)parse_messages_request(too_long_body, default_limits()); }),
              "129-character Anthropic tool name rejected");
    return failures;
}

int test_tool_use_result_roundtrip() {
    int failures    = 0;
    const Json tool = Json{{"name", "get_weather"}, {"input_schema", Json{{"type", "object"}}}};
    const Json assistant =
        Json{{"role", "assistant"},
             {"content", Json::array({Json{{"type", "text"}, {"text", "let me check"}},
                                      Json{{"type", "tool_use"},
                                           {"id", "toolu_1"},
                                           {"name", "get_weather"},
                                           {"input", Json{{"city", "Paris"}}}}})}};
    const Json user_result =
        Json{{"role", "user"},
             {"content",
              Json::array(
                  {Json{{"type", "tool_result"},
                        {"tool_use_id", "toolu_1"},
                        {"content", Json::array({Json{{"type", "text"}, {"text", "sunny"}},
                                                 Json{{"type", "image"},
                                                      {"source", Json{{"type", "base64"},
                                                                      {"media_type", "image/png"},
                                                                      {"data", "AA=="}}}}})}}})}};
    const Json body = {{"model", "m"},
                       {"max_tokens", 8},
                       {"tools", Json::array({tool})},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "weather?"}},
                                                 assistant, user_result})}};

    const GenerationRequest req = parse_messages_request(body, default_limits());
    // user, assistant, tool
    failures += check(req.messages.size() == 3, "user + assistant + tool turns");
    failures += check(req.messages[1].role == "assistant", "assistant turn");
    failures += check(req.messages[1].tool_calls.size() == 1, "assistant tool_call parsed");
    failures += check(req.messages[1].tool_calls[0].id == "toolu_1", "tool_use id carried");
    failures += check(req.messages[1].tool_calls[0].name == "get_weather", "tool_use name carried");
    const Json args = Json::parse(req.messages[1].tool_calls[0].arguments_json);
    failures += check(args.at("city") == "Paris", "tool_use input stringified to arguments");
    failures += check(req.messages[1].content[0].text == "let me check", "assistant text carried");
    failures += check(req.messages[2].role == "tool", "tool_result -> tool turn");
    failures += check(req.messages[2].tool_call_id == "toolu_1", "tool_result tool_use_id carried");
    failures += check(req.messages[2].content[0].text == "sunny", "tool_result text carried");
    failures += check(req.messages[2].content.size() == 2 &&
                          req.messages[2].content[1].kind == ContentKind::Image,
                      "tool_result image carried");
    const ninfer::PromptInput prompt = translate(req);
    failures += check(prompt.messages[2].parts.size() == 2 &&
                          prompt.messages[2].parts[1].kind == ninfer::MessagePartKind::Media &&
                          prompt.messages[2].parts[1].media.kind == ninfer::MediaKind::Image,
                      "tool_result image translated to structured chat");
    failures += check(req.has_tool_history(), "tool history detected");
    return failures;
}

int test_cache_control_breakpoints() {
    int failures       = 0;
    const Json control = Json{{"type", "ephemeral"}};
    const Json tool    = Json{{"name", "get_weather"},
                           {"input_schema", Json{{"type", "object"}}},
                           {"cache_control", control}};
    const Json system  = Json::array({Json{{"type", "text"}, {"text", "rules"}, {"cache_control", control}}});
    const Json history = Json{
        {"role", "user"},
        {"content", Json::array({Json{{"type", "text"}, {"text", "first"}},
                                 Json{{"type", "text"}, {"text", "second"}, {"cache_control", control}}})}};
    const Json assistant = Json{{"role", "assistant"},
                                {"content", Json::array({Json{{"type", "text"},
                                                              {"text", "reply"},
                                                              {"cache_control", control}},
                                                         Json{{"type", "tool_use"},
                                                              {"id", "toolu_1"},
                                                              {"name", "get_weather"},
                                                              {"input", Json::object()}}})}};
    const Json result = Json{{"role", "user"},
                             {"content", Json::array({Json{{"type", "tool_result"},
                                                           {"tool_use_id", "toolu_1"},
                                                           {"content", "sunny"},
                                                           {"cache_control", control}}})}};
    Json body = {{"model", "m"},
                 {"max_tokens", 8},
                 {"system", system},
                 {"tools", Json::array({tool})},
                 {"messages", Json::array({history, assistant, result})}};

    // system + tools + two message breakpoints is the limit; the tool result is a fifth.
    failures += check(api_code([&] { (void)parse_messages_request(body, default_limits()); }) ==
                          "too_many_cache_control_breakpoints",
                      "fifth cache_control breakpoint accepted");
    body["messages"][2]["content"][0].erase("cache_control");
    const GenerationRequest req = parse_messages_request(body, default_limits());
    // system, user, assistant, tool
    failures += check(req.messages.size() == 4 && !req.messages[0].content[0].cache_breakpoint,
                      "system/tools cache_control changed the leading turn");
    failures += check(req.messages[1].content.size() == 2 &&
                          !req.messages[1].content[0].cache_breakpoint &&
                          req.messages[1].content[1].cache_breakpoint,
                      "user block cache_control not carried onto its part");
    failures += check(req.messages[2].content.size() == 1 &&
                          req.messages[2].content[0].cache_breakpoint,
                      "assistant text cache_control not carried");
    failures += check(req.messages[3].role == "tool" &&
                          !req.messages[3].content[0].cache_breakpoint,
                      "removed tool_result cache_control still marked");
    const ninfer::PromptInput prompt = translate(req);
    failures += check(prompt.options.prompt_cache_mode == ninfer::PromptCacheMode::Implicit &&
                          prompt.messages[1].parts.back().cache_breakpoint &&
                          !prompt.messages[1].parts.front().cache_breakpoint,
                      "breakpoint did not reach the prompt input part");

    body["messages"][2]["content"][0]["cache_control"] = Json{{"type", "ephemeral"}, {"ttl", "1h"}};
    body["system"][0].erase("cache_control");
    failures += check(api_code([&] { (void)parse_messages_request(body, default_limits()); }) ==
                          "parameter_not_supported",
                      "cache_control.ttl accepted");
    body["messages"][2]["content"][0]["cache_control"] = Json{{"type", "persistent"}};
    failures += check(api_code([&] { (void)parse_messages_request(body, default_limits()); }) ==
                          "invalid_value",
                      "non-ephemeral cache_control accepted");
    body["messages"][2]["content"][0]["cache_control"] = control;
    const GenerationRequest tool_marked = parse_messages_request(body, default_limits());
    failures += check(tool_marked.messages[3].content[0].cache_breakpoint,
                      "tool_result cache_control not carried");
    return failures;
}

int test_thinking_and_sampling() {
    int failures                = 0;
    Json body                   = {{"model", "m"},
                                   {"max_tokens", 8},
                                   {"temperature", 0.3},
                                   {"top_p", 0.8},
                                   {"top_k", 40},
                                   {"min_p", 0.05},
                                   {"stop_sequences", Json::array({"STOP", "END"})},
                                   {"thinking", Json{{"type", "enabled"}, {"budget_tokens", 1024}}},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    const GenerationRequest req = parse_messages_request(body, default_limits());
    failures += check(req.sampling.temperature.has_value() && *req.sampling.temperature == 0.3,
                      "temperature parsed");
    failures += check(req.sampling.top_p.has_value() && *req.sampling.top_p == 0.8, "top_p parsed");
    failures += check(req.sampling.top_k.has_value() && *req.sampling.top_k == 40, "top_k parsed");
    failures += check(req.stop_strings.size() == 2 && req.stop_strings[0] == "STOP",
                      "stop_sequences parsed");
    failures += check(req.enable_thinking.has_value() && *req.enable_thinking, "thinking enabled");
    failures += check(!req.preserve_thinking.has_value(),
                      "Anthropic thinking.type unexpectedly enabled history preservation");
    const ninfer::RequestOptions options =
        to_request_options(req, default_server(), ResolvedPromptSemantics{});
    failures +=
        check(options.execution.requested_output_tokens == 8, "max_tokens reaches Engine options");
    failures += check(options.execution.sampling.temperature == 0.3F &&
                          options.execution.sampling.top_p == 0.8F &&
                          options.execution.sampling.top_k == 40 &&
                          options.execution.sampling.min_p == 0.05F &&
                          !options.execution.sampling.presence_penalty,
                      "sampling reaches Engine overrides without inventing omitted fields");
    failures += check(options.stop.strings.size() == 2 && options.stop.strings[0].text == "STOP" &&
                          options.stop.strings[1].text == "END",
                      "stop_sequences reach Engine options");

    Json disabled                = body;
    disabled["thinking"]         = Json{{"type", "disabled"}};
    const GenerationRequest dreq = parse_messages_request(disabled, default_limits());
    failures +=
        check(dreq.enable_thinking.has_value() && !*dreq.enable_thinking, "thinking disabled");

    // Claude Code sends thinking.type == "adaptive" (extended thinking); any
    // non-"disabled" mode must map to thinking-on, not a 400.
    Json adaptive                = body;
    adaptive["thinking"]         = Json{{"type", "adaptive"}};
    const GenerationRequest areq = parse_messages_request(adaptive, default_limits());
    failures +=
        check(areq.enable_thinking.has_value() && *areq.enable_thinking, "adaptive -> thinking on");

    Json preserve                 = body;
    preserve["thinking"]          = Json{{"type", "disabled"}};
    preserve["preserve_thinking"] = true;
    const GenerationRequest preq  = parse_messages_request(preserve, default_limits());
    failures += check(preq.enable_thinking == false && preq.preserve_thinking == true,
                      "Anthropic preserve_thinking was not independent from thinking.type");
    Json invalid                 = body;
    invalid["preserve_thinking"] = "yes";
    failures += check(throws_api([&] { (void)parse_messages_request(invalid, default_limits()); }),
                      "Anthropic accepted non-boolean preserve_thinking");
    return failures;
}

#if NINFER_BUILD_QWEN4_35B_A3B
// Anthropic thinking on Qwen4 follows the rule of the other targets: disabled turns thinking off
// and selects the non-thinking preset; enabled (any budget) or adaptive keeps the default high
// effort unless output_config.effort names one; max is not a Qwen4 effort.
int test_qwen4_thinking() {
    int failures                           = 0;
    const ninfer::PromptCapabilities qwen4 = ninfer::targets::qwen4::prompt_capabilities(false);
    ServeOptions server;
    server.sampling_overrides.thinking.top_p     = 0.9F;
    server.sampling_overrides.non_thinking.top_p = 0.6F;
    const auto resolve                           = [&](const Json& thinking, const char* effort) {
        Json body = {{"model", "qwen4-35b-a3b"},
                     {"max_tokens", 8},
                     {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
        if (!thinking.is_null()) { body["thinking"] = thinking; }
        if (effort != nullptr) { body["output_config"] = Json{{"effort", effort}}; }
        const GenerationRequest request         = parse_messages_request(body, default_limits());
        const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, server, qwen4);
        return std::pair{semantics, to_request_options(request, server, semantics)};
    };
    const auto [off, off_options] = resolve(Json{{"type", "disabled"}}, nullptr);
    failures += check(!off.enable_thinking && !off.reasoning_effort &&
                          off_options.execution.sampling.top_p == 0.6F,
                      "Qwen4 disabled thinking did not select the non-thinking preset");
    const auto [budget, budget_options] =
        resolve(Json{{"type", "enabled"}, {"budget_tokens", 1024}}, nullptr);
    failures += check(budget.enable_thinking && !budget.reasoning_effort &&
                          budget_options.execution.sampling.top_p == 0.9F,
                      "Qwen4 thinking budget did not keep the default effort");
    const auto [low, low_options] = resolve(Json{{"type", "adaptive"}}, "low");
    failures += check(low.enable_thinking && low.reasoning_effort == ninfer::ReasoningEffort::Low,
                      "Qwen4 output_config.effort low did not reach the prompt");
    failures +=
        check(api_code([&] { (void)resolve(Json(), "max"); }) == "reasoning_effort_not_supported",
              "Qwen4 accepted output_config.effort max");
    return failures;
}
#endif

int test_reasoning_effort() {
    const Json base = {
        {"model", "m"},
        {"max_tokens", 8},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    for (const auto& [wire, expected] :
         std::array<std::pair<const char*, ninfer::ReasoningEffort>, 5>{
             {{"low", ninfer::ReasoningEffort::Low},
              {"medium", ninfer::ReasoningEffort::Medium},
              {"high", ninfer::ReasoningEffort::High},
              {"xhigh", ninfer::ReasoningEffort::XHigh},
              {"max", ninfer::ReasoningEffort::Max}}}) {
        Json body                       = base;
        body["output_config"]           = Json{{"effort", wire}};
        const GenerationRequest request = parse_messages_request(body, default_limits());
        failures += check(request.reasoning_effort == expected,
                          std::string("Anthropic did not accept protocol effort ") + wire);
    }

    Json low                             = base;
    low["output_config"]                 = Json{{"effort", "low"}};
    const GenerationRequest low_request  = parse_messages_request(low, default_limits());
    const ninfer::PromptInput low_prompt = translate(low_request);
    failures += check(low_prompt.options.enable_thinking &&
                          low_prompt.options.reasoning_effort == ninfer::ReasoningEffort::Low,
                      "Anthropic low effort did not reach PromptInput");

    Json high                            = base;
    high["output_config"]                = Json{{"effort", "high"}};
    const GenerationRequest high_request = parse_messages_request(high, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(high_request, default_server(),
                                                         effort_capabilities());
                      }) == "reasoning_effort_not_supported",
                      "Anthropic high effort bypassed template capability validation");

    Json conflict        = low;
    auto ink                  = effort_capabilities();
    ink.reasoning_effort.high = true;
    high["thinking"]          = {{"type", "enabled"}, {"budget_tokens", 1024}};
    const auto ink_semantics  = resolve_prompt_semantics(
        parse_messages_request(high, default_limits()), default_server(), ink);
    failures += check(ink_semantics.enable_thinking &&
                          ink_semantics.reasoning_effort == ninfer::ReasoningEffort::High,
                      "thinking budget overrode Inkling's explicit output_config.effort");
    conflict["thinking"] = Json{{"type", "disabled"}};
    const GenerationRequest conflicting_request =
        parse_messages_request(conflict, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(conflicting_request, default_server(),
                                                         effort_capabilities());
                      }) == "conflicting_template_option",
                      "Anthropic disabled thinking and effort were accepted together");

    Json invalid             = base;
    invalid["output_config"] = Json{{"effort", "minimal"}};
    failures += check(throws_api([&] { (void)parse_messages_request(invalid, default_limits()); }),
                      "Anthropic accepted an effort outside its protocol vocabulary");
    invalid["output_config"] = Json{{"effort", 1}};
    failures += check(throws_api([&] { (void)parse_messages_request(invalid, default_limits()); }),
                      "Anthropic accepted non-string output_config.effort");
    invalid["output_config"] = Json{{"format", Json{{"type", "json_schema"}}}};
    failures += check(throws_api([&] { (void)parse_messages_request(invalid, default_limits()); }),
                      "unsupported Anthropic output_config option was ignored");
    return failures;
}

int test_stop_reason_mapping() {
    int failures = 0;
    failures += check(std::string(messages_stop_reason(ninfer::FinishReason::OutputLimit, false)) ==
                          "max_tokens",
                      "output limit -> max_tokens");
    failures += check(std::string(messages_stop_reason(ninfer::FinishReason::StopToken, false)) ==
                          "end_turn",
                      "stop token -> end_turn");
    failures += check(std::string(messages_stop_reason(ninfer::FinishReason::Cancelled, false)) ==
                          "end_turn",
                      "cancelled -> end_turn");
    failures += check(std::string(messages_stop_reason(ninfer::FinishReason::StopString, true)) ==
                          "tool_use",
                      "tool calls -> tool_use");
    return failures;
}

int test_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{7, 3};
    const std::vector<ToolCall> tools = {ToolCall{"toolu_9", "get_weather", R"({"city":"Paris"})"}};

    const Json resp = Json::parse(make_messages_response(
        "msg_1", "claude-x", "the answer", "the reasoning", tools, "tool_use", usage));
    failures += check(resp.at("id") == "msg_1", "id echoed");
    failures += check(resp.at("type") == "message", "type message");
    failures += check(resp.at("role") == "assistant", "role assistant");
    failures += check(resp.at("model") == "claude-x", "model echoed");
    failures += check(resp.at("stop_reason") == "tool_use", "stop_reason");
    failures += check(resp.at("stop_sequence").is_null(), "stop_sequence null");
    failures += check(resp.at("usage").at("input_tokens") == 7, "input_tokens");
    failures += check(resp.at("usage").at("output_tokens") == 3, "output_tokens");
    failures += check(resp.at("usage").at("cache_read_input_tokens") == 0 &&
                          resp.at("usage").at("cache_creation_input_tokens") == 0,
                      "usage without cache activity");

    // Cache reads and writes are carved out of input_tokens; the three sum to the prompt, and
    // a write is clamped to what the read left over.
    CompletionUsage cached;
    cached.prompt_tokens      = 10;
    cached.completion_tokens  = 1;
    cached.cache_hit_tokens   = 8;
    cached.cache_write_tokens = 5;
    const Json cached_resp = Json::parse(
        make_messages_response("msg_3", "m", "x", "", {}, "end_turn", cached));
    failures += check(cached_resp.at("usage").at("input_tokens") == 0 &&
                          cached_resp.at("usage").at("cache_read_input_tokens") == 8 &&
                          cached_resp.at("usage").at("cache_creation_input_tokens") == 2,
                      "cached usage split");
    const Json& content = resp.at("content");
    failures += check(content.size() == 3, "thinking + text + tool_use blocks");
    failures += check(content.at(0).at("type") == "thinking" &&
                          content.at(0).at("thinking") == "the reasoning",
                      "thinking block");
    failures +=
        check(content.at(1).at("type") == "text" && content.at(1).at("text") == "the answer",
              "text block");
    failures += check(content.at(2).at("type") == "tool_use" && content.at(2).at("id") == "toolu_9",
                      "tool_use block");
    failures += check(content.at(2).at("input").at("city") == "Paris", "tool_use input is object");

    // Empty output falls back to a single empty text block.
    const Json empty = Json::parse(
        make_messages_response("msg_2", "m", "", "", {}, "end_turn", CompletionUsage{1, 0}));
    failures +=
        check(empty.at("content").size() == 1 && empty.at("content").at(0).at("type") == "text" &&
                  empty.at("content").at(0).at("text") == "",
              "empty output -> empty text block");
    return failures;
}

struct SseEvent {
    std::string type;
    Json data;
};

void append_events(std::vector<SseEvent>& out, const std::vector<std::string>& wire) {
    for (const std::string& event : wire) {
        SseEvent parsed;
        parsed.data = parse_sse(event, &parsed.type);
        out.push_back(std::move(parsed));
    }
}

std::string event_types(const std::vector<SseEvent>& events) {
    std::string out;
    for (const SseEvent& event : events) {
        out += event.type;
        if (event.data.contains("index")) { out += '@' + event.data.at("index").dump(); }
        out += ' ';
    }
    return out;
}

// Every block's index is the next free one, and each opens, streams and stops before the next.
bool blocks_are_contiguous(const std::vector<SseEvent>& events) {
    int next = 0;
    int open = -1;
    for (const SseEvent& event : events) {
        if (event.type == "content_block_start") {
            if (open != -1 || event.data.at("index") != next) { return false; }
            open = next++;
        } else if (event.type == "content_block_delta") {
            if (event.data.at("index") != open) { return false; }
        } else if (event.type == "content_block_stop") {
            if (event.data.at("index") != open) { return false; }
            open = -1;
        }
    }
    return open == -1;
}

int test_streaming_events() {
    int failures = 0;

    CompletionUsage final_usage;
    final_usage.prompt_tokens      = 20;
    final_usage.completion_tokens  = 5;
    final_usage.cache_hit_tokens   = 12;
    final_usage.cache_write_tokens = 6;

    // Thinking, text, then two tool_use blocks, each streamed live and stopped as the model
    // closes its call.
    MessagesEventStream stream("msg_1", "claude-x", 11);
    std::vector<SseEvent> events;
    append_events(events, stream.start());
    append_events(events, stream.reasoning_delta("hm"));
    append_events(events, stream.reasoning_delta("m"));
    append_events(events, stream.content_delta("hi"));
    append_events(events, stream.tool_call_begin(0, ToolCall{"toolu_2", "get_weather", ""}));
    append_events(events, stream.tool_call_arguments(0, R"({"city": ")"));
    append_events(events, stream.tool_call_arguments(0, R"(Paris"})"));
    append_events(events, stream.tool_call_end(0));
    append_events(events, stream.tool_call_begin(1, ToolCall{"toolu_3", "get_time", ""}));
    append_events(events, stream.tool_call_arguments(1, "{}"));
    append_events(events, stream.tool_call_end(1));
    append_events(events, stream.finish(ninfer::FinishReason::StopToken, final_usage));

    failures += check(event_types(events) ==
                          "message_start content_block_start@0 content_block_delta@0 "
                          "content_block_delta@0 content_block_stop@0 content_block_start@1 "
                          "content_block_delta@1 content_block_stop@1 content_block_start@2 "
                          "content_block_delta@2 content_block_delta@2 content_block_stop@2 "
                          "content_block_start@3 content_block_delta@3 content_block_stop@3 "
                          "message_delta message_stop ",
                      "thinking -> text -> tool_use event order: " + event_types(events));
    failures += check(blocks_are_contiguous(events), "content block indices are contiguous");

    const Json& start = events.at(0).data;
    failures += check(start.at("type") == "message_start" &&
                          start.at("message").at("id") == "msg_1" &&
                          start.at("message").at("model") == "claude-x" &&
                          start.at("message").at("content").is_array() &&
                          start.at("message").at("content").empty() &&
                          start.at("message").at("stop_reason").is_null(),
                      "message_start shape");
    failures += check(start.at("message").at("usage").at("input_tokens") == 11 &&
                          start.at("message").at("usage").at("cache_read_input_tokens") == 0 &&
                          start.at("message").at("usage").at("cache_creation_input_tokens") == 0,
                      "message_start reports the prompt and no cache activity before admission");

    failures += check(events.at(1).data.at("content_block") ==
                              Json({{"type", "thinking"}, {"thinking", ""}}) &&
                          events.at(2).data.at("delta") ==
                              Json({{"type", "thinking_delta"}, {"thinking", "hm"}}),
                      "thinking block start and thinking_delta");
    failures += check(events.at(5).data.at("content_block") ==
                              Json({{"type", "text"}, {"text", ""}}) &&
                          events.at(6).data.at("delta") ==
                              Json({{"type", "text_delta"}, {"text", "hi"}}),
                      "text block start and text_delta");

    // A tool_use block starts with the call's id and name and an empty input, before any
    // argument exists; input_json_delta fragments concatenate to the arguments.
    failures += check(events.at(8).data.at("content_block") == Json({{"type", "tool_use"},
                                                                      {"id", "toolu_2"},
                                                                      {"name", "get_weather"},
                                                                      {"input", Json::object()}}),
                      "tool_use block start carries id, name and empty input");
    std::string partial_json;
    for (const std::size_t at : {std::size_t{9}, std::size_t{10}}) {
        failures += check(events.at(at).data.at("delta").at("type") == "input_json_delta",
                          "tool arguments stream as input_json_delta");
        partial_json += events.at(at).data.at("delta").at("partial_json").get<std::string>();
    }
    failures +=
        check(partial_json == R"({"city": "Paris"})", "input_json_delta fragments concatenate");

    const Json& message_delta = events.at(15).data;
    failures += check(message_delta.at("delta").at("stop_reason") == "tool_use" &&
                          message_delta.at("delta").at("stop_sequence").is_null() &&
                          message_delta.at("usage").at("output_tokens") == 5 &&
                          message_delta.at("usage").at("input_tokens") == 2 &&
                          message_delta.at("usage").at("cache_read_input_tokens") == 12 &&
                          message_delta.at("usage").at("cache_creation_input_tokens") == 6,
                      "message_delta: tool_use once every call closed, cumulative usage split");
    failures += check(events.at(16).data == Json({{"type", "message_stop"}}), "message_stop");

    // A call the output cut short stops with exactly the input it streamed, and the turn keeps
    // the engine's reason instead of handing control to the client.
    MessagesEventStream cut("msg_2", "claude-x", 3);
    std::vector<SseEvent> cut_events;
    append_events(cut_events, cut.start());
    append_events(cut_events, cut.content_delta("Checking."));
    append_events(cut_events, cut.tool_call_begin(0, ToolCall{"toolu_4", "get_weather", ""}));
    append_events(cut_events, cut.tool_call_arguments(0, R"({"city": "Par)"));
    append_events(cut_events,
                  cut.finish(ninfer::FinishReason::OutputLimit, CompletionUsage{3, 9}));
    failures += check(event_types(cut_events) ==
                          "message_start content_block_start@0 content_block_delta@0 "
                          "content_block_stop@0 content_block_start@1 content_block_delta@1 "
                          "content_block_stop@1 message_delta message_stop ",
                      "cut-short tool_use block is stopped at finish: " + event_types(cut_events));
    failures += check(cut_events.at(5).data.at("delta").at("partial_json") == R"({"city": "Par)" &&
                          cut_events.at(7).data.at("delta").at("stop_reason") == "max_tokens",
                      "cut-short call keeps its prefix and reports max_tokens");

    // No output still yields one (empty) text block.
    MessagesEventStream empty("msg_3", "claude-x", 1);
    std::vector<SseEvent> empty_events;
    append_events(empty_events, empty.start());
    append_events(empty_events,
                  empty.finish(ninfer::FinishReason::StopToken, CompletionUsage{1, 0}));
    failures += check(event_types(empty_events) ==
                              "message_start content_block_start@0 content_block_stop@0 "
                              "message_delta message_stop " &&
                          empty_events.at(1).data.at("content_block").at("type") == "text" &&
                          empty_events.at(3).data.at("delta").at("stop_reason") == "end_turn",
                      "empty output streams one empty text block");

    std::string type;
    const Json ping = parse_sse(make_messages_ping(), &type);
    failures += check(type == "ping" && ping.at("type") == "ping", "ping");
    return failures;
}

int test_count_tokens_and_error() {
    int failures  = 0;
    const Json ct = Json::parse(make_count_tokens_response(123));
    failures += check(ct.at("input_tokens") == 123, "count_tokens body");

    ApiError err;
    err.status      = 401;
    err.message     = "missing or invalid API key";
    const Json body = Json::parse(make_messages_error_body(err));
    failures += check(body.at("type") == "error", "error envelope type");
    failures +=
        check(body.at("error").at("type") == "authentication_error", "401 -> authentication_error");
    failures +=
        check(body.at("error").at("message") == "missing or invalid API key", "error message");

    ApiError server;
    server.status          = 500;
    server.message         = "boom";
    const Json server_body = Json::parse(make_messages_error_body(server));
    failures += check(server_body.at("error").at("type") == "api_error", "500 -> api_error");

    std::string type;
    const Json sse_err = parse_sse(messages_sse_error_event(err), &type);
    failures += check(type == "error" && sse_err.at("type") == "error", "sse error event");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_parse_basic_and_system();
    failures += test_parse_system_array_and_blocks();
    failures += test_system_role_in_messages_folds();
    failures += test_missing_and_bad_fields();
    failures += test_parse_image();
    failures += test_tools_and_choice();
    failures += test_tool_use_result_roundtrip();
    failures += test_cache_control_breakpoints();
    failures += test_thinking_and_sampling();
    failures += test_reasoning_effort();
#if NINFER_BUILD_QWEN4_35B_A3B
    failures += test_qwen4_thinking();
#endif
    failures += test_stop_reason_mapping();
    failures += test_response_serialization();
    failures += test_streaming_events();
    failures += test_count_tokens_and_error();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
