// Qwen4 through the serving translation and the engine's output protocol, on the checkpoint's
// tokenizer (NINFER_QWEN4_TOKENIZER_DIR, the checkpoint directory). Covers the reasoning-effort
// rendering and sampling mode of every OpenAI and Anthropic effort, tool calls published on the
// ToolCall channel exactly as the detector fixtures parse them, and stop strings.
#include "serve/anthropic_schema.h"
#include "serve/openai_schema.h"
#include "serve/translate.h"
#include "text/byte_level_bpe.h"

#include <ninfer/targets/qwen4/frontend.h>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
namespace q4 = targets::qwen4;
using Json   = nlohmann::json;

std::string read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), {}};
}

int failures = 0;

void check(bool ok, const std::string& context) {
    if (!ok) {
        std::cerr << "FAIL: " << context << '\n';
        ++failures;
    }
}

q4::ReasoningMode mode(const std::string& name) {
    if (name == "low") { return q4::ReasoningMode::Low; }
    if (name == "off") { return q4::ReasoningMode::Off; }
    if (name == "xhigh") { return q4::ReasoningMode::XHigh; }
    return q4::ReasoningMode::High;
}

std::string text_of(const text::BytePairTokenizer& tokenizer, const std::vector<TokenId>& ids) {
    std::string out;
    for (const TokenId id : ids) { out += tokenizer.decode_token_bytes(id); }
    return out;
}

// The rendered effort line and the sampling mode of one request after serving translation.
void check_effort(const q4::Frontend& frontend, const text::BytePairTokenizer& tokenizer,
                  const serve::GenerationRequest& request, const std::string& effort,
                  const std::string& label) {
    const serve::ServeOptions server;
    const serve::ResolvedPromptSemantics semantics =
        serve::resolve_prompt_semantics(request, server, frontend.prompt_capabilities());
    const q4::PreparedPrompt prompt =
        frontend.prepare(serve::to_prompt_input(request, semantics, nullptr));
    const std::string rendered = text_of(tokenizer, prompt.token_ids);
    check(rendered.find("Reasoning effort is set to " + effort + ".") != std::string::npos,
          label + " did not render effort " + effort);
    check(rendered.ends_with(effort == "off" ? "<think></think>" : "<think>"),
          label + " generation prompt");
    check(prompt.sampling_mode() ==
              (effort == "off" ? SamplingMode::NonThinking : SamplingMode::Thinking),
          label + " sampling mode");
}

void test_efforts(const q4::Frontend& frontend, const text::BytePairTokenizer& tokenizer) {
    serve::RequestLimits limits;
    limits.default_max_tokens = 64;
    const Json messages       = Json::array({Json{{"role", "user"}, {"content", "hello"}}});
    for (const auto& [wire, effort] :
         std::initializer_list<std::pair<const char*, const char*>>{{"none", "off"},
                                                                    {"minimal", "off"},
                                                                    {"low", "low"},
                                                                    {"medium", "high"},
                                                                    {"high", "high"},
                                                                    {"xhigh", "xhigh"}}) {
        const Json body = {{"model", "m"}, {"messages", messages}, {"reasoning_effort", wire}};
        check_effort(frontend, tokenizer, serve::parse_chat_completion_request(body, limits),
                     effort, std::string("OpenAI reasoning_effort ") + wire);
    }
    check_effort(
        frontend, tokenizer,
        serve::parse_chat_completion_request({{"model", "m"}, {"messages", messages}}, limits),
        "high", "OpenAI default effort");
    const Json anthropic = {{"model", "m"}, {"max_tokens", 8}, {"messages", messages}};
    Json disabled        = anthropic;
    disabled["thinking"] = {{"type", "disabled"}};
    check_effort(frontend, tokenizer, serve::parse_messages_request(disabled, limits), "off",
                 "Anthropic disabled thinking");
    Json budget        = anthropic;
    budget["thinking"] = {{"type", "enabled"}, {"budget_tokens", 2048}};
    check_effort(frontend, tokenizer, serve::parse_messages_request(budget, limits), "high",
                 "Anthropic thinking budget");
    Json xhigh             = anthropic;
    xhigh["output_config"] = {{"effort", "xhigh"}};
    check_effort(frontend, tokenizer, serve::parse_messages_request(xhigh, limits), "xhigh",
                 "Anthropic output_config.effort xhigh");
}

struct Collected {
    std::string reasoning;
    std::string content;
    Json calls          = Json::array();
    FinishReason finish = FinishReason::None;
};

// Runs ids through the engine's preview/commit protocol, `round` tokens at a time, with the
// budget ending at the last id.
Collected run(const q4::Frontend& frontend, const q4::PreparedPrompt& prompt,
              const std::vector<TokenId>& ids, std::size_t round, StopPolicy stop = {}) {
    q4::GenerationOutput output = frontend.make_output_session(prompt, stop);
    Collected out;
    std::size_t at = 0;
    while (at < ids.size() && out.finish == FinishReason::None) {
        const std::size_t size = std::min(round, ids.size() - at);
        const auto decision =
            output.preview(std::span(ids).subspan(at, size),
                           static_cast<std::uint32_t>(ids.size() - at), FinishReason::OutputLimit);
        for (const OutputDelta& delta : output.commit_preview()) {
            switch (delta.channel) {
            case OutputChannel::Reasoning:
                out.reasoning += delta.text;
                break;
            case OutputChannel::Content:
                out.content += delta.text;
                break;
            case OutputChannel::ToolCall:
                check(delta.text.empty() && delta.tool_call.id.empty(), "tool call delta shape");
                out.calls.push_back(
                    {out.calls.size(), delta.tool_call.name, delta.tool_call.arguments_json});
                break;
            }
        }
        at += decision.accepted_tokens;
        out.finish = decision.finish_reason;
    }
    return out;
}

void test_output(const q4::Frontend& frontend, const Json& fixture) {
    for (const Json& item : fixture.at("parser")) {
        const std::string name = item.at("name");
        q4::PreparedPrompt prompt;
        prompt.reasoning  = mode(item.at("effort"));
        prompt.tools_json = item.at("tools").get<std::string>();
        const auto ids    = item.at("ids").get<std::vector<TokenId>>();
        for (const std::size_t round : {std::size_t{1}, std::size_t{3}, ids.size()}) {
            const Collected got = run(frontend, prompt, ids, round);
            const Json value    = {got.reasoning, got.content, got.calls};
            check(value == item.at("final"), name + " round " + std::to_string(round) + ": " +
                                                 value.dump() + " expected " +
                                                 item.at("final").dump());
            check(got.finish ==
                      (item.at("stop") == -1 ? FinishReason::OutputLimit : FinishReason::StopToken),
                  name + " finish reason");
        }
    }
    // Call markup written with ordinary tokens is content, never a call.
    q4::PreparedPrompt off;
    off.reasoning  = q4::ReasoningMode::Off;
    off.tools_json = "[]";
    const Collected literal =
        run(frontend, off, fixture.at("literal_call").at("ids").get<std::vector<TokenId>>(), 1);
    check(literal.content == fixture.at("literal_call").at("content").get<std::string>() &&
              literal.calls.empty(),
          "ordinary-token call spelling published a call");
}

// A call opened before </think> ends the reasoning and still reaches the caller as a call.
void test_call_inside_reasoning(const q4::Frontend& frontend,
                                const text::BytePairTokenizer& tokenizer) {
    const Json tools = Json::array(
        {{{"type", "function"},
          {"function",
           {{"name", "bash"},
            {"parameters",
             {{"type", "object"}, {"properties", {{"limit", {{"type", "integer"}}}}}}}}}}});
    q4::PreparedPrompt prompt;
    prompt.reasoning  = q4::ReasoningMode::High;
    prompt.tools_json = tools.dump();
    std::vector<TokenId> ids;
    for (const int id :
         tokenizer.encode("Let me run it.<tool_call>\n<function=bash>\n<parameter=limit>\n5\n"
                          "</parameter>\n</function>\n</tool_call><|im_end|>")) {
        ids.push_back(id);
    }
    for (const std::size_t round : {std::size_t{1}, std::size_t{4}, ids.size()}) {
        const Collected got = run(frontend, prompt, ids, round);
        check(got.reasoning == "Let me run it." && got.content.empty() &&
                  got.calls == Json::array({{0, "bash", "{\"limit\": 5}"}}) &&
                  got.finish == FinishReason::StopToken,
              "call inside reasoning, round " + std::to_string(round) + ": " +
                  Json{got.reasoning, got.content, got.calls}.dump());
    }
}

void test_stop_strings(const q4::Frontend& frontend, const Json& fixture) {
    const Json* adaptive = nullptr;
    for (const Json& item : fixture.at("parser")) {
        if (item.at("name") == "adaptive") { adaptive = &item; }
    }
    if (adaptive == nullptr) { throw std::runtime_error("fixture adaptive is missing"); }
    q4::PreparedPrompt prompt;
    prompt.reasoning  = q4::ReasoningMode::High;
    prompt.tools_json = "[]";
    const auto ids    = adaptive->at("ids").get<std::vector<TokenId>>();
    const Json final  = adaptive->at("final");
    for (const std::size_t round : {std::size_t{1}, ids.size()}) {
        StopPolicy content_stop;
        content_stop.strings.push_back({.text = "answer", .channel = OutputChannel::Content});
        const Collected cut = run(frontend, prompt, ids, round, content_stop);
        check(cut.finish == FinishReason::StopString &&
                  cut.reasoning == final.at(0).get<std::string>() && cut.content == "  spaced ",
              "content stop string, round " + std::to_string(round) + ": " + cut.content);
        StopPolicy kept;
        kept.strings.push_back(
            {.text = "spaced", .channel = OutputChannel::Content, .include_in_output = true});
        const Collected included = run(frontend, prompt, ids, round, kept);
        check(included.finish == FinishReason::StopString && included.content == "  spaced",
              "stop string included in output");
        StopPolicy reasoning_only;
        reasoning_only.strings.push_back({.text = "answer", .channel = OutputChannel::Reasoning});
        const Collected untouched = run(frontend, prompt, ids, round, reasoning_only);
        check(untouched.finish == FinishReason::StopToken &&
                  untouched.content == final.at(1).get<std::string>(),
              "a reasoning stop string matched content");
    }
}

} // namespace

int main() {
    const char* dir = std::getenv("NINFER_QWEN4_TOKENIZER_DIR");
    if (dir == nullptr) {
        std::cout << "skip: set NINFER_QWEN4_TOKENIZER_DIR\n";
        return 77;
    }
    const std::filesystem::path root(dir);
    const q4::FrontendResources resources{
        .tokenizer_json                 = read(root / "tokenizer-compat/tokenizer.json"),
        .tokenizer_config_json          = read(root / "tokenizer_config.json"),
        .generation_config_json         = read(root / "generation_config.json"),
        .preprocessor_config_json       = read(root / "preprocessor_config.json"),
        .video_preprocessor_config_json = read(root / "video_preprocessor_config.json"),
    };
    const text::BytePairTokenizer tokenizer(
        {.tokenizer_json         = resources.tokenizer_json,
         .tokenizer_config_json  = resources.tokenizer_config_json,
         .generation_config_json = resources.generation_config_json});
    const q4::Frontend frontend = q4::make_frontend(resources, true);
    const Json fixture          = Json::parse(
        read(std::filesystem::path(NINFER_SOURCE_DIR) / "tests/targets/qwen4/frontend.json"));
    test_efforts(frontend, tokenizer);
    test_output(frontend, fixture);
    test_call_inside_reasoning(frontend, tokenizer);
    test_stop_strings(frontend, fixture);
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
