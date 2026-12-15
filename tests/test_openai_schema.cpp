// Contract test for the OpenAI serving layer: request parsing (string + parts
// content, unsupported-feature rejection), response/chunk/models/error
// serialization shapes, and finish_reason mapping. This is the schema boundary
// consumed by external OpenAI clients. Model discovery is checked for every package this build
// registers, from that package's own model id and declared decision limits.

#include "serve/openai_schema.h"
#include "serve/request.h"
#include "serve/translate.h"

#if NINFER_BUILD_QWEN3_8_27B
#    include <ninfer/targets/qwen3_8_27b/package.h>
#endif
#if NINFER_BUILD_QWEN3_6_35B_A3B
#    include <ninfer/targets/qwen3_6_35b_a3b/package.h>
#endif
#if NINFER_BUILD_INKLING2_MINI
#    include <ninfer/targets/inkling2_mini/package.h>
#endif
#if NINFER_BUILD_QWEN4_35B_A3B
#    include <ninfer/targets/qwen4/frontend.h>
#    include <ninfer/targets/qwen4_35b_a3b/package.h>
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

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

// Strip "data: " prefix and trailing blank line from an SSE event, returning the
// parsed JSON payload.
Json parse_sse(const std::string& event) {
    const std::string prefix = "data: ";
    const std::string suffix = "\n\n";
    if (event.rfind(prefix, 0) != 0 || event.size() < prefix.size() + suffix.size()) {
        throw std::runtime_error("bad SSE framing: " + event);
    }
    const std::string json =
        event.substr(prefix.size(), event.size() - prefix.size() - suffix.size());
    return Json::parse(json);
}

int test_parse_string_content() {
    int failures                = 0;
    const Json body             = {{"model", "qwen3.8-27b"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.model == "qwen3.8-27b", "model parsed");
    failures += check(req.messages.size() == 1, "one message parsed");
    failures += check(req.messages[0].role == "user", "role parsed");
    failures += check(req.messages[0].content.size() == 1, "one content part");
    failures += check(req.messages[0].content[0].kind == ContentKind::Text, "text part kind");
    failures += check(req.messages[0].content[0].text == "hello", "text part content");
    failures += check(!req.stream, "stream defaults false");
    failures += check(req.max_tokens == 512, "max_tokens default applied");
    failures += check(!req.max_tokens_set, "max_tokens_set false when defaulted");
    return failures;
}

int test_prompt_cache_key_compatibility() {
    const Json base = {
        {"model", "qwen3.8-27b"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    Json keyed = base;
    keyed["prompt_cache_key"] = "session_123";
    const GenerationRequest request = parse_chat_completion_request(keyed, default_limits());
    int failures =
        check(request.prompt_cache_routing_hint == "session_123" &&
                  to_request_options(request, default_server(), ResolvedPromptSemantics{})
                          .execution.routing_hint == "session_123",
              "Chat prompt_cache_key did not reach execution routing metadata");
    Json invalid = base;
    invalid["prompt_cache_key"] = 42;
    failures += check(throws_api(
                          [&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
                      "non-string Chat prompt_cache_key was accepted");
    return failures;
}

int test_preserve_thinking_options() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json kwargs                    = base;
    kwargs["chat_template_kwargs"] = Json{{"preserve_thinking", true}};
    const GenerationRequest kwargs_request =
        parse_chat_completion_request(kwargs, default_limits());
    failures += check(kwargs_request.preserve_thinking == true,
                      "chat_template_kwargs preserve_thinking parsed");
    failures += check(translate(kwargs_request).options.preserve_thinking,
                      "resolved preserve_thinking reached PromptInput");

    Json alias                 = base;
    alias["preserve_thinking"] = false;
    failures +=
        check(parse_chat_completion_request(alias, default_limits()).preserve_thinking == false,
              "top-level preserve_thinking alias parsed");

    Json same                 = kwargs;
    same["preserve_thinking"] = true;
    failures +=
        check(parse_chat_completion_request(same, default_limits()).preserve_thinking == true,
              "matching preserve_thinking values rejected");

    Json nulls                    = base;
    nulls["preserve_thinking"]    = nullptr;
    nulls["chat_template_kwargs"] = Json{{"preserve_thinking", nullptr}, {"future", nullptr}};
    failures +=
        check(!parse_chat_completion_request(nulls, default_limits()).preserve_thinking.has_value(),
              "null preserve_thinking did not remain omitted");

    Json conflict                 = kwargs;
    conflict["preserve_thinking"] = false;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(conflict, default_limits()); }),
              "conflicting preserve_thinking values accepted");

    Json bad_kwargs                    = base;
    bad_kwargs["chat_template_kwargs"] = true;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(bad_kwargs, default_limits()); }),
        "non-object chat_template_kwargs accepted");
    Json bad_value                    = base;
    bad_value["chat_template_kwargs"] = Json{{"preserve_thinking", "yes"}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_value, default_limits()); }),
              "non-boolean preserve_thinking accepted");
    Json unknown                    = base;
    unknown["chat_template_kwargs"] = Json{{"preserve_thinking", true}, {"foo", 1}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown non-null chat template option accepted");
    return failures;
}

int test_reasoning_effort() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json low                            = base;
    low["reasoning_effort"]             = "low";
    const GenerationRequest low_request = parse_chat_completion_request(low, default_limits());
    failures += check(low_request.reasoning_effort == ninfer::ReasoningEffort::Low,
                      "Chat Completions reasoning_effort was not parsed");
    const ninfer::PromptInput low_prompt = translate(low_request);
    failures += check(low_prompt.options.enable_thinking &&
                          low_prompt.options.reasoning_effort == ninfer::ReasoningEffort::Low,
                      "Chat Completions low effort did not reach PromptInput");

    Json none                = base;
    none["reasoning_effort"] = "none";
    const ninfer::PromptInput none_prompt =
        translate(parse_chat_completion_request(none, default_limits()));
    failures += check(!none_prompt.options.enable_thinking && !none_prompt.options.reasoning_effort,
                      "Chat Completions none effort did not disable thinking");

    for (const auto& [wire, expected] :
         std::array<std::pair<const char*, ninfer::ReasoningEffort>, 6>{
             {{"minimal", ninfer::ReasoningEffort::Minimal},
              {"medium", ninfer::ReasoningEffort::Medium},
              {"high", ninfer::ReasoningEffort::High},
              {"xhigh", ninfer::ReasoningEffort::XHigh},
              {"max", ninfer::ReasoningEffort::Max},
              {"none", ninfer::ReasoningEffort::None}}}) {
        Json body                = base;
        body["reasoning_effort"] = wire;
        failures += check(parse_chat_completion_request(body, default_limits()).reasoning_effort ==
                              expected,
                          std::string("Chat Completions did not accept protocol effort ") + wire);
    }

    Json high                            = base;
    high["reasoning_effort"]             = "high";
    const GenerationRequest high_request = parse_chat_completion_request(high, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(high_request, default_server(),
                                                         effort_capabilities());
                      }) == "reasoning_effort_not_supported",
                      "protocol-valid high effort was not rejected by template capability");

    ninfer::PromptCapabilities toggle_capabilities;
    toggle_capabilities.enable_thinking = true;
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(low_request, default_server(),
                                                         toggle_capabilities);
                      }) == "reasoning_effort_not_supported",
                      "reasoning effort was accepted without template support");

    Json conflict               = low;
    conflict["enable_thinking"] = false;
    const GenerationRequest conflicting_request =
        parse_chat_completion_request(conflict, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(conflicting_request, default_server(),
                                                         effort_capabilities());
                      }) == "conflicting_template_option",
                      "conflicting enable_thinking and reasoning_effort were accepted");

    Json invalid                = base;
    invalid["reasoning_effort"] = "ultra";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "unknown Chat Completions reasoning effort was accepted");
    invalid["reasoning_effort"] = 1;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "non-string Chat Completions reasoning effort was accepted");
    auto ink_limits                     = default_limits();
    ink_limits.numeric_reasoning_effort = true;
    auto ink                            = effort_capabilities();
    ink.reasoning_effort.numeric        = true;
    ink.reasoning_effort.high           = true;
    failures +=
        check(resolve_prompt_semantics(high_request, default_server(), ink).reasoning_effort ==
                  ninfer::ReasoningEffort::High,
              "Inkling high effort was rejected");
    for (const double level : {0.0, 0.37, 0.99}) {
        Json body                = base;
        body["reasoning_effort"] = level;
        const auto req           = parse_chat_completion_request(body, ink_limits);
        const auto resolved      = resolve_prompt_semantics(req, default_server(), ink);
        failures +=
            check(resolved.enable_thinking == (level != 0) &&
                      (level == 0 || resolved.reasoning_effort == ninfer::ReasoningEffort(level)),
                  "numeric effort did not reach the template");
    }
    failures += check(throws_api([&] { (void)parse_chat_completion_request(invalid, ink_limits); }),
                      "Inkling accepted effort above 0.99");
    return failures;
}

#if NINFER_BUILD_QWEN4_35B_A3B
// Qwen4's encoder has efforts off, low, high and xhigh. OpenAI none and minimal turn thinking off,
// which selects the non-thinking sampling preset; low, medium (rendered high), high and xhigh
// keep thinking on; max and numeric efforts are rejected.
int test_qwen4_reasoning_effort() {
    int failures                           = 0;
    const ninfer::PromptCapabilities qwen4 = ninfer::targets::qwen4::prompt_capabilities(true);
    failures += check(qwen4.tool_call_format == ninfer::ToolCallFormat::Native && qwen4.media_input,
                      "Qwen4 publishes native tool calls and accepts media with Vision");
    ServeOptions server;
    server.sampling_overrides.thinking.temperature     = 1.25F;
    server.sampling_overrides.non_thinking.temperature = 0.25F;
    const auto request                                 = [&](const char* effort) {
        Json body = {{"model", "qwen4-35b-a3b"},
                     {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
                     {"reasoning_effort", effort}};
        return parse_chat_completion_request(body, default_limits());
    };
    for (const char* off : {"none", "minimal"}) {
        const GenerationRequest req          = request(off);
        const ResolvedPromptSemantics got    = resolve_prompt_semantics(req, server, qwen4);
        const ninfer::RequestOptions options = to_request_options(req, server, got);
        failures += check(!got.enable_thinking && !got.reasoning_effort &&
                              options.execution.sampling.temperature == 0.25F,
                          std::string("Qwen4 effort ") + off +
                              " did not turn thinking off with the non-thinking preset");
    }
    for (const auto& [wire, level] : std::array<std::pair<const char*, ninfer::ReasoningEffort>, 4>{
             {{"low", ninfer::ReasoningEffort::Low},
              {"medium", ninfer::ReasoningEffort::Medium},
              {"high", ninfer::ReasoningEffort::High},
              {"xhigh", ninfer::ReasoningEffort::XHigh}}}) {
        const GenerationRequest req          = request(wire);
        const ResolvedPromptSemantics got    = resolve_prompt_semantics(req, server, qwen4);
        const ninfer::RequestOptions options = to_request_options(req, server, got);
        failures += check(got.enable_thinking && got.reasoning_effort == level &&
                              options.execution.sampling.temperature == 1.25F,
                          std::string("Qwen4 effort ") + wire + " did not keep thinking on");
    }
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(request("max"), server, qwen4);
                      }) == "reasoning_effort_not_supported",
                      "Qwen4 accepted effort max");
    GenerationRequest conflict = request("minimal");
    conflict.enable_thinking   = true;
    failures += check(api_code([&] { (void)resolve_prompt_semantics(conflict, server, qwen4); }) ==
                          "conflicting_template_option",
                      "Qwen4 accepted minimal effort with thinking enabled");
    // A client field wins over the preset of either mode.
    GenerationRequest explicit_sampling           = request("none");
    explicit_sampling.sampling.temperature        = 0.5;
    explicit_sampling.sampling.top_p              = 0.5;
    const ninfer::RequestOptions explicit_options = to_request_options(
        explicit_sampling, server, resolve_prompt_semantics(explicit_sampling, server, qwen4));
    failures += check(explicit_options.execution.sampling.temperature == 0.5F &&
                          explicit_options.execution.sampling.top_p == 0.5F &&
                          !explicit_options.execution.sampling.top_k,
                      "Qwen4 client sampling fields did not win");
    return failures;
}
#endif

int test_parse_parts_and_flatten() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{{"role", "user"},
                           {"content", Json::array({Json{{"type", "text"}, {"text", "a"}},
                                                    Json{{"type", "text"}, {"text", "b"}}})}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages[0].content.size() == 2, "two content parts");
    const ninfer::PromptInput prompt = translate(req);
    failures += check(prompt.messages.size() == 1, "flattened to one message");
    failures += check(joined_text(prompt.messages[0]) == "a\nb", "text parts joined");
    return failures;
}

int test_parse_media_in_translate() {
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{
             {"role", "user"},
             {"content",
              Json::array(
                  {Json{{"type", "image_url"},
                        {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}},
                   Json{{"type", "video_url"},
                        {"video_url", Json{{"url", "https://example.test/clip.mp4"}}}}})}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const ninfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures += check(req.messages[0].content[0].kind == ContentKind::Image,
                      "image content kind preserved");
    failures += check(req.messages[0].content[0].source.kind ==
                          ninfer::product::media_acquire::SourceKind::Data,
                      "image data URI source preserved");
    failures += check(prompt.messages[0].parts[0].kind == ninfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[0].media.kind == ninfer::MediaKind::Image,
                      "image translated to structured chat part");
    failures += check(req.messages[0].content[1].kind == ContentKind::Video,
                      "video content kind preserved");
    failures += check(req.messages[0].content[1].source.kind ==
                          ninfer::product::media_acquire::SourceKind::Url,
                      "video URL source preserved");
    failures += check(prompt.messages[0].parts[1].kind == ninfer::MessagePartKind::Media &&
                          prompt.messages[0].parts[1].media.kind == ninfer::MediaKind::Video,
                      "video translated to structured chat part");
    return failures;
}

int test_developer_role_mapped() {
    const Json body = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "developer"}, {"content", "be terse"}},
                                  Json{{"role", "user"}, {"content", "hi"}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const ninfer::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures += check(prompt.messages.size() == 2, "developer + user parsed");
    failures += check(prompt.messages[0].role == "system", "developer role mapped to system");
    return failures;
}

int test_reject_unsupported() {
    int failures    = 0;
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};

    Json n2 = base;
    n2["n"] = 2;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(n2, default_limits()); }),
              "n>1 rejected");

    Json custom_tool = base;
    custom_tool["tools"] =
        Json::array({Json{{"type", "custom"}, {"custom", Json{{"name", "search"}}}}});
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(custom_tool, default_limits()); }),
        "custom tools rejected");

    Json functions         = base;
    functions["functions"] = Json::array({Json::object()});
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(functions, default_limits()); }),
              "deprecated functions rejected");

    Json function_call             = base;
    function_call["function_call"] = "auto";
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_call, default_limits()); }),
        "deprecated function_call rejected");

    Json rf               = base;
    rf["response_format"] = Json{{"type", "json_object"}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(rf, default_limits()); }),
              "json response_format rejected");

    Json rf_text               = base;
    rf_text["response_format"] = Json{{"type", "text"}};
    bool text_ok               = true;
    try {
        (void)parse_chat_completion_request(rf_text, default_limits());
    } catch (...) { text_ok = false; }
    failures += check(text_ok, "text response_format accepted");

    Json no_model = {{"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(no_model, default_limits()); }),
              "missing model rejected");

    Json function_role = {
        {"model", "m"}, {"messages", Json::array({Json{{"role", "function"}, {"content", "x"}}})}};
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_role, default_limits()); }),
        "function role rejected");
    return failures;
}

int test_parse_function_tools_and_choices() {
    int failures = 0;
    const Json tool =
        Json{{"type", "function"},
             {"function",
              Json{{"name", "get_weather"},
                   {"description", "Fetch weather"},
                   {"parameters", Json{{"type", "object"},
                                       {"properties", Json{{"city", Json{{"type", "string"}}}}},
                                       {"required", Json::array({"city"})}}},
                   {"strict", false}}}};
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                       {"tools", Json::array({tool})}};

    GenerationRequest req = parse_chat_completion_request(base, default_limits());
    failures += check(req.tools.size() == 1, "one tool parsed");
    failures += check(req.tools[0].name == "get_weather", "tool name parsed");
    failures += check(req.tools[0].description == "Fetch weather", "tool description parsed");
    failures += check(!req.tools[0].strict, "non-strict tool metadata parsed");
    failures += check(Json::parse(req.tools[0].parameters_json).at("required").at(0) == "city",
                      "tool parameters carried");
    failures += check(Json::parse(req.tools[0].definition_json).at("type") == "function",
                      "tool definition json carried");
    failures += check(req.tool_choice.mode == ToolChoiceMode::Auto, "default tool choice is auto");
    failures += check(req.uses_tools(), "tools enabled by default");
    failures += check(to_request_options(req, default_server(), ResolvedPromptSemantics{})
                          .output.preserve_special_tokens,
                      "active tools preserve special tokens in Engine output");

    Json none           = base;
    none["tool_choice"] = "none";
    req                 = parse_chat_completion_request(none, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::None, "tool_choice none parsed");
    failures += check(!req.uses_tools(), "tool_choice none disables tools");
    failures += check(!to_request_options(req, default_server(), ResolvedPromptSemantics{})
                           .output.preserve_special_tokens,
                      "disabled tools do not preserve special tokens");

    Json automatic           = base;
    automatic["tool_choice"] = "auto";
    req                      = parse_chat_completion_request(automatic, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::Auto, "tool_choice auto parsed");

    Json required           = base;
    required["tool_choice"] = "required";
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(required, default_limits());
                      }) == "tool_choice_not_supported",
                      "required tool_choice was not rejected explicitly");

    Json named           = base;
    named["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "get_weather"}}}};
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(named, default_limits());
                      }) == "tool_choice_not_supported",
                      "named tool_choice was not rejected explicitly");

    Json strict                              = base;
    strict["tools"][0]["function"]["strict"] = true;
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(strict, default_limits());
                      }) == "strict_tools_not_supported",
                      "strict tool was not rejected explicitly");

    Json null_strict                              = base;
    null_strict["tools"][0]["function"]["strict"] = nullptr;
    req = parse_chat_completion_request(null_strict, default_limits());
    failures += check(!req.tools[0].strict &&
                          Json::parse(req.tools[0].definition_json)["function"]["strict"] == false,
                      "null strict was not accepted and normalized to false");

    Json omitted_strict = base;
    omitted_strict["tools"][0]["function"].erase("strict");
    req = parse_chat_completion_request(omitted_strict, default_limits());
    failures += check(!req.tools[0].strict, "omitted strict was not accepted as a non-strict tool");
    return failures;
}

int test_parse_tool_history_messages() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array(
             {Json{{"role", "user"}, {"content", "weather?"}},
              Json{{"role", "assistant"},
                   {"content", nullptr},
                   {"tool_calls",
                    Json::array({Json{{"id", "call_1"},
                                      {"type", "function"},
                                      {"function", Json{{"name", "get_weather"},
                                                        {"arguments", R"({"city":"Paris"})"}}}}})}},
              Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", R"({"temp":20})"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages.size() == 3, "tool history message count");
    failures += check(req.messages[1].tool_calls.size() == 1, "assistant tool call parsed");
    failures += check(req.messages[1].tool_calls[0].id == "call_1", "tool call id parsed");
    failures += check(req.messages[1].tool_calls[0].name == "get_weather", "tool call name parsed");
    failures += check(req.messages[1].tool_calls[0].arguments_json == R"({"city":"Paris"})",
                      "tool call arguments parsed");
    failures += check(req.messages[2].role == "tool", "tool role parsed");
    failures += check(req.messages[2].tool_call_id == "call_1", "tool_call_id parsed");
    failures +=
        check(req.messages[2].content.at(0).text == R"({"temp":20})", "tool content parsed");
    failures += check(to_request_options(req, default_server(), ResolvedPromptSemantics{})
                          .output.preserve_special_tokens,
                      "tool history preserves special tokens in Engine output");

    Json bad_args                                                     = body;
    bad_args["messages"][1]["tool_calls"][0]["function"]["arguments"] = R"(["Paris"])";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_args, default_limits()); }),
              "non-object tool call arguments rejected");

    Json parts                   = body;
    parts["messages"][2]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", R"({"temp":20})"}}, Json{{"type", "text"}, {"text", "sunny"}}});
    GenerationRequest parts_req = parse_chat_completion_request(parts, default_limits());
    failures += check(parts_req.messages[2].content.size() == 2, "tool content-part array parsed");
    failures += check(parts_req.messages[2].content.at(0).text == R"({"temp":20})",
                      "tool content part 0 text parsed");
    failures +=
        check(parts_req.messages[2].content.at(1).text == "sunny", "tool content part 1 text parsed");

    Json empty_parts                   = body;
    empty_parts["messages"][2]["content"] = Json::array();
    GenerationRequest empty_req = parse_chat_completion_request(empty_parts, default_limits());
    failures += check(empty_req.messages[2].content.size() == 1 &&
                          empty_req.messages[2].content.at(0).text.empty(),
                      "empty tool content array maps to empty text part");

    Json null_content                   = body;
    null_content["messages"][2]["content"] = nullptr;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(null_content, default_limits()); }),
        "null tool content rejected");

    Json missing_content = body;
    missing_content["messages"][2].erase("content");
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(missing_content, default_limits()); }),
        "missing tool content rejected");
    return failures;
}

int test_parse_stop_and_max_tokens() {
    int failures          = 0;
    Json body             = {{"model", "m"},
                             {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                             {"stop", Json::array({"</s>", "STOP"})},
                             {"max_completion_tokens", 42}};
    GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.stop_strings.size() == 2, "two stop strings");
    failures += check(req.stop_strings[0] == "</s>", "stop string 0");
    failures += check(req.max_tokens == 42 && req.max_tokens_set, "max_completion_tokens alias");
    const ninfer::RequestOptions options =
        to_request_options(req, default_server(), ResolvedPromptSemantics{});
    failures += check(options.execution.requested_output_tokens == 42,
                      "max_completion_tokens reaches Engine options");
    failures += check(options.stop.strings.size() == 2 && options.stop.strings[0].text == "</s>" &&
                          options.stop.strings[1].text == "STOP",
                      "stop strings reach Engine options");

    Json single = {{"model", "m"},
                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                   {"stop", "END"}};
    req         = parse_chat_completion_request(single, default_limits());
    failures +=
        check(req.stop_strings.size() == 1 && req.stop_strings[0] == "END", "single stop string");
    return failures;
}

int test_parse_sampling_carried() {
    int failures                = 0;
    const Json body             = {{"model", "m"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                                   {"temperature", 0.7},
                                   {"top_p", 0.9},
                                   {"min_p", 0.05},
                                   {"seed", 123},
                                   {"logit_bias", Json::object()}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.sampling.temperature.has_value() && *req.sampling.temperature == 0.7,
                      "temperature carried");
    failures +=
        check(req.sampling.top_p.has_value() && *req.sampling.top_p == 0.9, "top_p carried");
    failures += check(req.sampling.seed.has_value() && *req.sampling.seed == 123u, "seed carried");
    const ninfer::RequestOptions options =
        to_request_options(req, default_server(), ResolvedPromptSemantics{});
    failures += check(options.execution.sampling.temperature == 0.7F,
                      "temperature reaches Engine overrides");
    failures += check(options.execution.sampling.top_p == 0.9F, "top_p reaches Engine overrides");
    failures += check(options.execution.sampling.min_p == 0.05F, "min_p reaches Engine overrides");
    failures += check(options.execution.sampling.seed == 123u, "seed reaches Engine overrides");
    failures +=
        check(!options.execution.sampling.top_k && !options.execution.sampling.presence_penalty,
              "omitted request fields unexpectedly replaced model defaults");
    return failures;
}

int test_capability_and_unknown_field_rejections() {
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    int failures    = 0;

    for (const char* choice : {"auto", "none"}) {
        Json body           = base;
        body["tool_choice"] = choice;
        failures +=
            check(!throws_api([&] { (void)parse_chat_completion_request(body, default_limits()); }),
                  std::string("tool_choice ") + choice + " without tools was rejected");
    }

    Json biased          = base;
    biased["logit_bias"] = Json{{"5", -1.5}};
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(biased, default_limits());
                      }) == "logit_bias_not_supported",
                      "nonempty logit_bias was not rejected explicitly");

    Json null_bias          = base;
    null_bias["logit_bias"] = nullptr;
    failures += check(
        !throws_api([&] { (void)parse_chat_completion_request(null_bias, default_limits()); }),
        "null logit_bias was rejected");

    Json unknown       = base;
    unknown["made_up"] = 1;
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(unknown, default_limits());
                      }) == "unknown_parameter",
                      "unknown top-level parameter was accepted");

    Json nested              = base;
    nested["stream_options"] = Json{{"include_usage", true}, {"made_up", true}};
    failures += check(api_code([&] {
                          (void)parse_chat_completion_request(nested, default_limits());
                      }) == "unknown_parameter",
                      "unknown nested parameter was accepted");

    Json common                   = base;
    common["metadata"]            = Json{{"client", "ai-sdk"}};
    common["store"]               = false;
    common["parallel_tool_calls"] = true;
    common["logprobs"]            = false;
    common["top_logprobs"]        = 0;
    common["modalities"]          = Json::array({"text"});
    common["service_tier"]        = "auto";
    common["user"]                = "local-user";
    failures +=
        check(!throws_api([&] { (void)parse_chat_completion_request(common, default_limits()); }),
              "common OpenAI client compatibility fields were rejected");

    for (const auto& [key, value] : std::array<std::pair<const char*, Json>, 9>{{
             {"parallel_tool_calls", false},
             {"modalities", Json::array({"audio"})},
             {"audio", Json::object()},
             {"prediction", Json::object()},
             {"web_search_options", Json::object()},
             {"store", true},
             {"service_tier", "priority"},
             {"safety_identifier", "user-1"},
             {"verbosity", "low"},
         }}) {
        Json body = base;
        body[key] = value;
        failures +=
            check(throws_api([&] { (void)parse_chat_completion_request(body, default_limits()); }),
                  std::string("unsupported Chat field was accepted: ") + key);
    }

    Json bad_metadata        = base;
    bad_metadata["metadata"] = Json{{"trace", 1}};
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(bad_metadata, default_limits()); }),
        "non-string metadata value was accepted");
    Json bad_user    = base;
    bad_user["user"] = 42;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_user, default_limits()); }),
              "non-string user was accepted");
    return failures;
}

int test_logprobs() {
    int failures = 0;
    auto limits  = default_limits();
    Json body    = {
        {"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"logprobs", true}};
    const auto parse = [&] { return parse_chat_completion_request(body, limits); };
    failures +=
        check(api_code(parse) == "logprobs_not_supported", "target capability gates scoring");
    limits.logprobs_supported = true;
    failures += check(parse().logprobs == 0, "chosen-token scores without alternatives");
    body["top_logprobs"] = 20;
    const auto options   = to_request_options(parse(), default_server(), {}).execution;
    failures += check(options.logprobs && options.top_logprobs == 20, "scoring reaches Engine");
    for (const Json& bad : Json::array({-1, 21, 0.5, true, "2"})) {
        body["top_logprobs"] = bad;
        failures += check(api_code(parse) == "invalid_top_logprobs", "invalid top count accepted");
    }
    body["logprobs"]     = false;
    body["top_logprobs"] = 1;
    failures +=
        check(api_code(parse) == "top_logprobs_requires_logprobs", "top count needs scoring");
    body["top_logprobs"] = 0;
    failures += check(!parse().logprobs, "false and zero remain a no-op");
    body["logprobs"] = body["top_logprobs"] = nullptr;
    failures += check(!parse().logprobs, "null fields remain a no-op");

    // Two tokens complete one UTF-8 character. The last score can arrive after the text.
    const std::vector<ninfer::TokenLogprob> scores = {
        {.channel = ninfer::OutputChannel::Reasoning, .logprob = -1, .bytes = "?"},
        {.logprob = -2, .bytes = "\xc3", .top = {{.logprob = -1, .bytes = "\xff"}}},
        {.logprob = -3, .bytes = "\xa9"}};
    const Json full  = Json::parse(make_chat_completion_response("c", "m", 1, "é", "?", "stop", {},
                                                                 &scores))["choices"][0]["logprobs"];
    const Json entry = {{"token", "�"},
                        {"bytes", {195}},
                        {"logprob", -2},
                        {"top_logprobs", {{{"token", "�"}, {"bytes", {255}}, {"logprob", -1}}}}};
    failures +=
        check(full.size() == 3 && full.at("refusal").is_null() && full.at("content")[0] == entry,
              "score wire fields or exact bytes changed");
    const auto slice = std::span(scores);
    const Json reasoning =
        parse_sse(make_chat_chunk_reasoning("c", "m", 1, "?", false, slice.first(1)))["choices"][0];
    const Json content = parse_sse(
        make_chat_chunk_content("c", "m", 1, "é", false, slice.subspan(1, 1)))["choices"][0];
    const Json late =
        parse_sse(make_chat_chunk_content("c", "m", 1, "", false, slice.last(1)))["choices"][0];
    failures += check(
        reasoning.at("logprobs").at("reasoning_content") == full.at("reasoning_content") &&
            reasoning.at("logprobs").at("content").empty() && late.at("delta") == Json::object() &&
            Json::array({content.at("logprobs").at("content")[0],
                         late.at("logprobs").at("content")[0]}) == full.at("content"),
        "delta scores do not reproduce the terminal scores");
    return failures;
}

int test_token_trace() {
    int failures              = 0;
    auto limits               = default_limits();
    limits.logprobs_supported = true;
    Json body        = {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    const auto parse = [&] { return parse_chat_completion_request(body, limits); };
    const GenerationRequest plain = parse();
    failures += check(!plain.return_token_ids && plain.logprob_mode == ninfer::LogprobMode::Model,
                      "token ids and model scores are the defaults");
    body["return_token_ids"] = true;
    body["logprobs"]         = true;
    body["logprobs_mode"]    = "sampler";
    const auto options       = to_request_options(parse(), default_server(), {}).execution;
    failures += check(options.return_token_ids && options.logprobs &&
                          options.logprob_mode == ninfer::LogprobMode::Sampler,
                      "token ids and sampler scores reach Engine");
    body["logprobs_mode"] = "model";
    failures += check(parse().logprob_mode == ninfer::LogprobMode::Model, "explicit model mode");
    for (const Json& bad : Json::array({"Sampler", "raw", 1, true})) {
        body["logprobs_mode"] = bad;
        failures += check(api_code(parse) == "invalid_logprobs_mode", "invalid logprobs_mode");
    }
    body["logprobs"]      = false;
    body["logprobs_mode"] = "sampler";
    failures +=
        check(api_code(parse) == "logprobs_mode_requires_logprobs", "sampler mode needs logprobs");
    body["logprobs_mode"] = "model";
    failures += check(parse().logprob_mode == ninfer::LogprobMode::Model,
                      "model mode without logprobs is a no-op");
    body["return_token_ids"] = "yes";
    failures += check(throws_api(parse), "non-boolean return_token_ids was accepted");

    // Every committed id, the stop token included, carries one score; a zero-probability
    // sampler score is null.
    const std::vector<ninfer::TokenId> prompt = {1, 2, 3};
    const std::vector<ninfer::TokenId> ids    = {10, 11, 151645};
    const std::vector<float> scores = {-0.5F, -std::numeric_limits<float>::infinity(), 0.0F};
    const TokenTrace scored{
        .prompt_token_ids = prompt, .token_ids = ids, .scored = true, .token_logprobs = scores};
    const Json full = Json::parse(
        make_chat_completion_response("c", "m", 1, "x", "", "stop", {}, nullptr, &scored));
    failures +=
        check(full.at("prompt_token_ids") == Json::array({1, 2, 3}) &&
                  full["choices"][0].at("token_ids") == Json::array({10, 11, 151645}) &&
                  full["choices"][0].at("token_logprobs") == Json::array({-0.5, nullptr, 0.0}),
              "token trace wire fields changed");
    const TokenTrace unscored{.prompt_token_ids = prompt, .token_ids = ids};
    const Json tool = Json::parse(make_chat_completion_tool_response(
        "c", "m", 1, "", "", {{.id = "call_1", .name = "f", .arguments_json = "{}"}}, "tool_calls",
        {}, nullptr, &unscored));
    failures += check(tool.at("prompt_token_ids") == Json::array({1, 2, 3}) &&
                          tool["choices"][0].at("token_ids") == Json::array({10, 11, 151645}) &&
                          !tool["choices"][0].contains("token_logprobs"),
                      "tool response trace changed");
    const Json chunk = parse_sse(make_chat_chunk_final("c", "m", 1, "stop", true, {}, &scored));
    failures +=
        check(chunk.at("prompt_token_ids") == full.at("prompt_token_ids") &&
                  chunk["choices"][0].at("token_ids") == full["choices"][0]["token_ids"] &&
                  chunk["choices"][0].at("token_logprobs") == full["choices"][0]["token_logprobs"],
              "finish chunk does not carry the trace");
    const Json bare = Json::parse(make_chat_completion_response("c", "m", 1, "x", "", "stop", {}));
    failures +=
        check(!bare.contains("prompt_token_ids") && !bare["choices"][0].contains("token_ids"),
              "trace fields appear without return_token_ids");
    return failures;
}

int test_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{10, 3};
    const Json j = Json::parse(
        make_chat_completion_response("id-1", "m", 111, "hello world", "", "stop", usage));
    failures += check(j.at("object") == "chat.completion", "response object");
    failures += check(j.at("id") == "id-1", "response id");
    failures +=
        check(j.at("choices").at(0).at("message").at("role") == "assistant", "assistant role");
    failures += check(j.at("choices").at(0).at("message").at("content") == "hello world",
                      "response content");
    // Empty reasoning must not emit the reasoning_content key at all.
    failures += check(!j.at("choices").at(0).at("message").contains("reasoning_content"),
                      "no reasoning_content when reasoning empty");
    failures +=
        check(j.at("choices").at(0).at("finish_reason") == "stop", "response finish_reason");
    failures += check(j.at("usage").at("prompt_tokens") == 10, "usage prompt_tokens");
    failures += check(j.at("usage").at("completion_tokens") == 3, "usage completion_tokens");
    failures += check(j.at("usage").at("total_tokens") == 13, "usage total_tokens");

    // Non-empty reasoning is attached as message.reasoning_content, content stays answer-only.
    const Json jr = Json::parse(make_chat_completion_response("id-2", "m", 111, "the answer",
                                                              "let me think", "stop", usage));
    failures += check(jr.at("choices").at(0).at("message").at("content") == "the answer",
                      "reasoning response content is answer only");
    failures +=
        check(jr.at("choices").at(0).at("message").at("reasoning_content") == "let me think",
              "reasoning_content carried");

    // Slot identity is omitted entirely until set, then emitted top-level next to timings.
    failures += check(!j.contains("id_slot") && !j.contains("session_digest"),
                      "no slot identity when unset");
    CompletionUsage slot_usage{10, 3};
    slot_usage.id_slot        = 1;
    slot_usage.session_digest = "00ff00ff00ff00ff";
    const Json js             = Json::parse(
        make_chat_completion_response("id-3", "m", 111, "hi", "", "stop", slot_usage));
    failures += check(js.at("id_slot") == 1, "id_slot emitted");
    failures +=
        check(js.at("session_digest") == "00ff00ff00ff00ff", "session_digest emitted");
    const std::string final_chunk = make_chat_chunk_final("id-3", "m", 111, "stop", false,
                                                          slot_usage);
    const Json jf = Json::parse(final_chunk.substr(6, final_chunk.size() - 8));
    failures += check(jf.at("id_slot") == 1 && jf.at("session_digest") == "00ff00ff00ff00ff",
                      "slot identity on final stream chunk");
    return failures;
}

int test_tool_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{12, 6};
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json j = Json::parse(make_chat_completion_tool_response(
        "id-tool", "m", 222, "", "need weather", calls, "tool_calls", usage));

    failures += check(j.at("object") == "chat.completion", "tool response object");
    const Json& choice = j.at("choices").at(0);
    failures += check(choice.at("finish_reason") == "tool_calls", "tool finish reason");
    const Json& message = choice.at("message");
    failures += check(message.at("role") == "assistant", "tool message role");
    failures += check(message.at("content").is_null(), "empty tool content is null");
    failures += check(message.at("reasoning_content") == "need weather", "tool reasoning carried");
    const Json& call = message.at("tool_calls").at(0);
    failures += check(call.at("id") == "call_abc", "tool call id");
    failures += check(call.at("type") == "function", "tool call type");
    failures += check(call.at("function").at("name") == "get_weather", "tool function name");
    failures += check(call.at("function").at("arguments") == R"({"city":"Paris"})",
                      "tool function arguments");
    failures += check(j.at("usage").at("total_tokens") == 18, "tool usage total");

    const Json with_content = Json::parse(make_chat_completion_tool_response(
        "id-tool-2", "m", 223, "Calling weather.", "", calls, "tool_calls", usage));
    failures +=
        check(with_content.at("choices").at(0).at("message").at("content") == "Calling weather.",
              "tool content prefix carried");

    // A call the output cut short keeps exactly its streamed prefix and the engine's finish.
    const std::vector<ToolCall> cut = {
        ToolCall{"call_cut", "get_weather", R"({"city": "Par)", ToolCallState::Incomplete}};
    const Json truncated = Json::parse(
        make_chat_completion_tool_response("id-tool-3", "m", 224, "", "", cut, "length", usage));
    failures += check(truncated.at("choices").at(0).at("finish_reason") == "length" &&
                          truncated.at("choices")
                                  .at(0)
                                  .at("message")
                                  .at("tool_calls")
                                  .at(0)
                                  .at("function")
                                  .at("arguments") == R"({"city": "Par)",
                      "incomplete call keeps its prefix and the length finish");
    return failures;
}

int test_chunk_serialization() {
    int failures    = 0;
    const Json role = parse_sse(make_chat_chunk_role("id", "m", 1, false));
    failures += check(role.at("object") == "chat.completion.chunk", "chunk object");
    failures += check(role.at("choices").at(0).at("delta").at("role") == "assistant", "role delta");
    failures += check(!role.contains("usage"), "no usage key when include_usage=false");

    const Json content = parse_sse(make_chat_chunk_content("id", "m", 1, "tok", false));
    failures +=
        check(content.at("choices").at(0).at("delta").at("content") == "tok", "content delta");

    // Reasoning deltas carry reasoning_content (not content) so clients render them
    // as a separate thinking channel.
    const Json reasoning = parse_sse(make_chat_chunk_reasoning("id", "m", 1, "why", false));
    failures += check(reasoning.at("choices").at(0).at("delta").at("reasoning_content") == "why",
                      "reasoning delta");
    failures += check(!reasoning.at("choices").at(0).at("delta").contains("content"),
                      "reasoning delta has no content key");

    // When usage reporting is on, content-bearing chunks carry usage: null.
    const Json role_usage = parse_sse(make_chat_chunk_role("id", "m", 1, true));
    failures += check(role_usage.contains("usage") && role_usage.at("usage").is_null(),
                      "role usage null when include_usage=true");
    const Json content_usage = parse_sse(make_chat_chunk_content("id", "m", 1, "x", true));
    failures += check(content_usage.contains("usage") && content_usage.at("usage").is_null(),
                      "content usage null when include_usage=true");

    // Final chunk carries finish_reason with an empty delta and no usage stats.
    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "length", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "length",
                      "final finish_reason");
    failures += check(final_chunk.at("choices").at(0).at("delta").empty(), "final delta empty");
    failures += check(final_chunk.contains("usage") && final_chunk.at("usage").is_null(),
                      "final usage null (stats live on dedicated chunk)");

    const Json final_no_usage = parse_sse(make_chat_chunk_final("id", "m", 1, "stop", false));
    failures += check(!final_no_usage.contains("usage"), "no usage key when include_usage=false");

    // Dedicated usage chunk: empty choices, populated usage.
    const CompletionUsage usage{2, 5};
    const Json usage_chunk = parse_sse(make_chat_chunk_usage("id", "m", 1, usage));
    failures += check(usage_chunk.at("choices").is_array() && usage_chunk.at("choices").empty(),
                      "usage chunk has empty choices");
    failures +=
        check(usage_chunk.at("usage").at("prompt_tokens") == 2, "usage chunk prompt_tokens");
    failures += check(usage_chunk.at("usage").at("total_tokens") == 7, "usage chunk total");

    failures += check(sse_done() == "data: [DONE]\n\n", "done sentinel");
    return failures;
}

int test_tool_chunk_serialization() {
    int failures        = 0;
    const ToolCall call = {"call_abc", "get_weather", ""};

    // OpenAI's grammar: the first chunk for a call index carries id, type and name with empty
    // arguments, so a client can show the call before any argument exists.
    const Json begin = parse_sse(make_chat_chunk_tool_call_begin("id", "m", 1, 1, call, true));
    failures += check(begin.at("object") == "chat.completion.chunk", "tool chunk object");
    failures += check(begin.at("choices").at(0).at("finish_reason").is_null(),
                      "tool begin chunk has no finish reason");
    const Json& opened = begin.at("choices").at(0).at("delta").at("tool_calls").at(0);
    failures += check(opened.at("index") == 1 && opened.at("id") == "call_abc" &&
                          opened.at("type") == "function" &&
                          opened.at("function").at("name") == "get_weather" &&
                          opened.at("function").at("arguments") == "",
                      "tool begin chunk carries index, id, type, name and empty arguments");
    failures +=
        check(begin.contains("usage") && begin.at("usage").is_null(), "tool chunk usage null");

    // Later chunks carry only the index and an argument fragment; the fragments concatenate.
    std::string arguments;
    for (const char* fragment : {R"({"city": ")", "Par", R"(is"})"}) {
        const Json chunk =
            parse_sse(make_chat_chunk_tool_call_arguments("id", "m", 1, 1, fragment, false));
        const Json& delta = chunk.at("choices").at(0).at("delta").at("tool_calls").at(0);
        failures += check(delta.at("index") == 1 && !delta.contains("id") &&
                              !delta.contains("type") && !delta.at("function").contains("name"),
                          "tool argument chunk carries only index and arguments");
        failures += check(!chunk.contains("usage"), "no usage key when include_usage=false");
        arguments += delta.at("function").at("arguments").get<std::string>();
    }
    failures += check(arguments == R"({"city": "Paris"})", "tool argument fragments concatenate");

    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "tool_calls", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "tool_calls",
                      "tool final finish reason");
    return failures;
}

int test_generation_model_capabilities() {
    int failures = 0;
    OpenAIModel model{.id = "base", .prompt_capabilities = effort_capabilities()};
    const auto check_efforts = [&](const Json& expected) {
        const auto cards = Json::parse(make_models_list(std::span(&model, 1), 1));
        const auto& card = cards.at("data").at(0);
        return check(card.at("reasoning_efforts") == expected &&
                         card.at("logprobs") == Json{{"max_top_logprobs", 20}},
                     "generation discovery: expected " + expected.dump() + ", got " + card.dump());
    };
    Json expected = {{"levels", {"none", "low", "medium", "xhigh"}},
                     {"default", "xhigh"},
                     {"can_disable", true},
                     {"numeric", nullptr}};
    failures += check_efforts(expected);
    model.thinking_by_default = false;
    expected["default"]       = "none";
    failures += check_efforts(expected);
    model.thinking_by_default = true;

#if NINFER_BUILD_QWEN4_35B_A3B
    model.prompt_capabilities = ninfer::targets::qwen4::prompt_capabilities(false);
    failures += check_efforts({{"levels", {"none", "minimal", "low", "medium", "high", "xhigh"}},
                               {"default", "high"},
                               {"can_disable", true},
                               {"numeric", nullptr}});
#endif
    model.prompt_capabilities.reasoning_effort = {.low            = true,
                                                  .medium         = true,
                                                  .xhigh          = true,
                                                  .minimal        = true,
                                                  .high           = true,
                                                  .max            = true,
                                                  .numeric        = true,
                                                  .default_effort = ninfer::ReasoningEffort::High};
    failures +=
        check_efforts({{"levels", {"none", "minimal", "low", "medium", "high", "xhigh", "max"}},
                       {"default", "high"},
                       {"can_disable", true},
                       {"numeric", {{"min", 0}, {"max", 0.99}}}});
    model.prompt_capabilities = {};
    failures += check_efforts({{"levels", Json::array()},
                               {"default", nullptr},
                               {"can_disable", false},
                               {"numeric", nullptr}});
    return failures;
}

// Discovery for one registered package, from its own model id and declared decision limits, at a
// lane context below the state limit, between the state and row limits, and at the full context.
template <class Package>
int test_package_models() {
    int failures = 0;
    const std::string base(Package::model_id);
    const std::string label = base + ": ";

    const std::array<OpenAIModel, 1> alone{{{base, 65536, true}}};
    const Json list = Json::parse(make_models_list(alone, 1));
    failures += check(list.at("object") == "list", label + "models list object");
    failures += check(list.at("data").size() == 1, label + "models list holds only the base model");
    failures += check(list.at("data").at(0).at("id") == base, label + "models list id");
    failures +=
        check(list.at("data").at(0).at("object") == "model", label + "models list entry object");
    failures +=
        check(list.at("data").at(0).at("owned_by") == "ninfer", label + "models list owner");
    failures +=
        check(list.at("data").at(0).at("context_window") == 65536, label + "models list context");
    failures += check(list.at("data").at(0).at("modalities").at("vision") == true,
                      label + "models list vision modality");

    const Json one = Json::parse(make_model_object({base, 65536, false}, 1));
    failures += check(one.at("id") == base && one.at("object") == "model", label + "model object");
    failures += check(one.at("context_window") == 65536, label + "model object context");
    failures +=
        check(one.at("modalities").at("vision") == false, label + "model object vision modality");

    if constexpr (Package::supports_decisions) {
        // Both families declare kev's limits; docs/serving.md publishes them for every target.
        const ninfer::DecisionLimits limits = Package::decision_limits;
        failures +=
            check(limits.max_state_tokens == 65536 && limits.max_row_tokens == 73728,
                  label + "decision limits are kev's 65,536-token state and 73,728-token row");
        for (const std::uint32_t context :
             {limits.max_state_tokens / 2, (limits.max_state_tokens + limits.max_row_tokens) / 2,
              262144U}) {
            const std::string at = label + "context " + std::to_string(context) + ": ";
            // A generative adapter is served as an additional model id beside the base.
            const std::array<OpenAIModel, 4> models{{
                {base, context, true},
                {base + "-qlora-math", context, true},
                {base + "-qlora-sql", context, true},
                decision_model("decider", limits, context, true),
            }};
            const Json with_adapters = Json::parse(make_models_list(models, 1));
            const Json& data         = with_adapters.at("data");
            failures += check(data.size() == 4 && data.at(0).at("id") == base &&
                                  data.at(1).at("id") == base + "-qlora-math" &&
                                  data.at(2).at("id") == base + "-qlora-sql",
                              at + "the base precedes its generative adapters");
            failures +=
                check(data.at(1).at("context_window") == context, at + "adapter models context");
            const Json& decision = data.at(3);
            failures +=
                check(!decision.contains("reasoning_efforts") && !decision.contains("logprobs"),
                      at + "decision cards omit generation capabilities");
            failures +=
                check(decision.at("id") == "decider" &&
                          decision.at("supported_endpoints") == Json::array({"/v1/decisions"}),
                      at + "decision adapters advertise their endpoint and pool name");
            failures += check(
                decision.at("context_window") == std::min(context, limits.max_row_tokens) &&
                    decision.at("max_state_tokens") == std::min(context, limits.max_state_tokens) &&
                    decision.at("modalities").at("vision") == true,
                at + "decision cards cap the declared limits by the lane context");
            failures += check(Json::parse(make_model_object(models.back(), 1)) == decision,
                              at + "decision model detail agrees with discovery");
            const Json no_vision = Json::parse(
                make_model_object(decision_model("decider", limits, context, false), 1));
            failures +=
                check(no_vision.at("modalities").at("vision") == false &&
                          no_vision.at("supported_endpoints") == Json::array({"/v1/decisions"}),
                      at + "vision-disabled decisions retain text-only discovery");
            failures += check(
                !data.at(0).contains("max_state_tokens") &&
                    data.at(0).at("supported_endpoints") ==
                        Json::array({"/v1/chat/completions", "/v1/responses", "/v1/messages"}),
                at + "generation models retain their own capabilities");
        }
    }
    return failures;
}

// An embedding adapter is advertised by its pool name with its widths, item limit, default
// instruction and model card, and only the embeddings endpoint.
int test_embedding_model() {
    int failures = 0;
    ninfer::LoraAdapterInfo adapter;
    adapter.name                = "embedder";
    adapter.kind                = ninfer::LoraAdapterKind::Embedding;
    adapter.embedding_dim       = 1024;
    adapter.matryoshka_dims     = {64, 256, 1024};
    adapter.max_item_tokens     = 8192;
    adapter.default_instruction = "Represent this text for retrieval.";
    adapter.description         = "Retrieval embeddings.";
    adapter.release_date        = "2026-11-28";
    const OpenAIModel model     = embedding_model(adapter, 32768, true);
    const Json card             = Json::parse(make_model_object(model, 1));
    failures += check(!card.contains("reasoning_efforts") && !card.contains("logprobs"),
                      "embedding cards omit generation capabilities");
    failures +=
        check(card.at("id") == "embedder" && card.at("object") == "model" &&
                  card.at("supported_endpoints") == Json::array({"/v1/embeddings"}) &&
                  card.at("context_window") == 32768 && card.at("modalities").at("vision") == true,
              "embedding cards advertise the pool name and only /v1/embeddings");
    failures += check(card.at("embedding_dimensions") == 1024 &&
                          card.at("matryoshka_dimensions") == Json::array({64, 256, 1024}) &&
                          card.at("max_item_tokens") == 8192 &&
                          card.at("default_instruction") == adapter.default_instruction &&
                          card.at("description") == adapter.description &&
                          card.at("release_date") == adapter.release_date &&
                          !card.contains("max_state_tokens"),
                      "embedding cards carry the adapter's widths, limits and model card");
    adapter.description.clear();
    adapter.release_date.clear();
    const Json bare = Json::parse(make_model_object(embedding_model(adapter, 32768, false), 1));
    failures += check(!bare.contains("description") && !bare.contains("release_date") &&
                          bare.at("modalities").at("vision") == false,
                      "embedding cards omit an absent model card and follow startup Vision");
    const std::array<OpenAIModel, 2> models{{{"base", 32768, true}, model}};
    const Json list = Json::parse(make_models_list(models, 1));
    failures += check(list.at("data").at(1) == card, "embedding discovery agrees with detail");
    return failures;
}

int test_registered_models() {
    int failures = 0;
#if NINFER_BUILD_QWEN3_8_27B
    failures += test_package_models<ninfer::targets::qwen3_8_27b::Package>();
#endif
#if NINFER_BUILD_QWEN3_6_35B_A3B
    failures += test_package_models<ninfer::targets::qwen3_6_35b_a3b::Package>();
#endif
#if NINFER_BUILD_QWEN4_35B_A3B
    failures += test_package_models<ninfer::targets::qwen4_35b_a3b::Package>();
#endif
#if NINFER_BUILD_INKLING2_MINI
    failures += test_package_models<ninfer::targets::inkling2_mini::Package>();
#endif
    return failures;
}

int test_error_body() {
    int failures = 0;
    ApiError error;
    error.status   = 400;
    error.type     = "invalid_request_error";
    error.message  = "bad";
    error.param    = "messages";
    const Json err = Json::parse(make_error_body(error));
    failures += check(err.at("error").at("message") == "bad", "error message");
    failures += check(err.at("error").at("type") == "invalid_request_error", "error type");
    failures += check(err.at("error").at("param") == "messages", "error param");
    failures += check(err.at("error").at("code").is_null(), "error code null when empty");
    return failures;
}

int test_finish_reason_wire() {
    int failures = 0;
    failures += check(std::string(finish_reason_wire(ninfer::FinishReason::StopToken)) == "stop",
                      "stop token wire");
    failures +=
        check(std::string(finish_reason_wire(ninfer::FinishReason::OutputLimit)) == "length",
              "output limit wire");
    failures += check(std::string(finish_reason_wire(ninfer::FinishReason::Cancelled)) == "stop",
                      "cancelled maps to stop");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_parse_string_content();
    failures += test_prompt_cache_key_compatibility();
    failures += test_preserve_thinking_options();
    failures += test_reasoning_effort();
#if NINFER_BUILD_QWEN4_35B_A3B
    failures += test_qwen4_reasoning_effort();
#endif
    failures += test_parse_parts_and_flatten();
    failures += test_developer_role_mapped();
    failures += test_parse_media_in_translate();
    failures += test_reject_unsupported();
    failures += test_parse_function_tools_and_choices();
    failures += test_parse_tool_history_messages();
    failures += test_parse_stop_and_max_tokens();
    failures += test_parse_sampling_carried();
    failures += test_capability_and_unknown_field_rejections();
    failures += test_response_serialization();
    failures += test_logprobs();
    failures += test_token_trace();
    failures += test_tool_response_serialization();
    failures += test_chunk_serialization();
    failures += test_tool_chunk_serialization();
    failures += test_generation_model_capabilities();
    failures += test_embedding_model();
    failures += test_registered_models();
    failures += test_error_body();
    failures += test_finish_reason_wire();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
