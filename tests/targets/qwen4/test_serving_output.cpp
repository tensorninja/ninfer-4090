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

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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

// A scored run: the same protocol with a record per token whose score names the token's index in
// `ids`, so every entry identifies the token it scores.
struct Scored {
    Collected text;
    std::vector<TokenLogprob> entries;
};

ops::LogprobRecord record_for(std::size_t index, TokenId token) {
    ops::LogprobRecord record{};
    record.lp = -static_cast<float>(index + 1);
    std::fill(std::begin(record.top_id), std::end(record.top_id), -1);
    std::fill(std::begin(record.top_lp), std::end(record.top_lp),
              -std::numeric_limits<float>::infinity());
    record.top_id[0] = token;
    record.top_lp[0] = record.lp;
    return record;
}

std::size_t index_of(const TokenLogprob& entry) {
    return static_cast<std::size_t>(-entry.logprob) - 1U;
}

Scored run_scored(const q4::Frontend& frontend, const q4::PreparedPrompt& prompt,
                  const std::vector<TokenId>& ids, std::size_t round, StopPolicy stop = {},
                  OutputOptions options = {}) {
    q4::GenerationOutput output = frontend.make_output_session(prompt, stop, options);
    std::vector<ops::LogprobRecord> records;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        records.push_back(record_for(index, ids[index]));
    }
    Scored out;
    std::size_t at = 0;
    while (at < ids.size() && out.text.finish == FinishReason::None) {
        const std::size_t size = std::min(round, ids.size() - at);
        const auto decision    = output.preview(
            std::span(ids).subspan(at, size), std::span(records).subspan(at, size),
            static_cast<std::uint32_t>(ids.size() - at), FinishReason::OutputLimit);
        for (const OutputDelta& delta : output.commit_preview()) {
            for (const TokenLogprob& entry : delta.logprobs) {
                check(entry.channel == delta.channel, "an entry rode a delta of another channel");
                out.entries.push_back(entry);
            }
            if (delta.channel == OutputChannel::Reasoning) { out.text.reasoning += delta.text; }
            if (delta.channel == OutputChannel::Content) { out.text.content += delta.text; }
            if (delta.channel == OutputChannel::ToolCall) {
                out.text.calls.push_back({out.text.calls.size(), delta.tool_call.name,
                                          delta.tool_call.arguments_json});
            }
        }
        at += decision.accepted_tokens;
        out.text.finish = decision.finish_reason;
    }
    return out;
}

// Entries are in token order, score their own token with its exact bytes, and tile each channel's
// published text: ascending ranges inside it, each starting at or before the previous end, the
// first at 0 and the last ending at its end.
void check_entries(const text::BytePairTokenizer& tokenizer, const std::vector<TokenId>& ids,
                   const Scored& run, const std::string& label) {
    std::size_t previous_index = 0;
    std::array<std::uint64_t, 2> reach{};
    std::array<bool, 2> seen{};
    for (std::size_t n = 0; n < run.entries.size(); ++n) {
        const TokenLogprob& entry = run.entries[n];
        const std::size_t index   = index_of(entry);
        const std::string where   = label + " entry " + std::to_string(n);
        if (index >= ids.size() || (n != 0 && index <= previous_index) || entry.id != ids[index] ||
            entry.bytes != tokenizer.decode_token_bytes(entry.id) || entry.top.size() != 1 ||
            entry.top[0].id != entry.id) {
            check(false, where + " does not score its token in order");
            return;
        }
        previous_index           = index;
        const bool reasoning     = entry.channel == OutputChannel::Reasoning;
        const std::string& text  = reasoning ? run.text.reasoning : run.text.content;
        const std::size_t slot   = reasoning ? 0 : 1;
        if (entry.channel == OutputChannel::ToolCall || entry.text_begin >= entry.text_end ||
            entry.text_end > text.size() || entry.text_begin > reach[slot] ||
            (!seen[slot] && entry.text_begin != 0)) {
            check(false, where + " has range [" + std::to_string(entry.text_begin) + "," +
                             std::to_string(entry.text_end) + ") in " +
                             std::to_string(text.size()) + " bytes");
            return;
        }
        seen[slot]  = true;
        reach[slot] = std::max(reach[slot], entry.text_end);
    }
    check(reach[0] == run.text.reasoning.size() && reach[1] == run.text.content.size(),
          label + " entries do not cover the published text");
}

std::vector<TokenId> encode(const text::BytePairTokenizer& tokenizer, std::string_view text) {
    std::vector<TokenId> ids;
    for (const int id : tokenizer.encode(text)) { ids.push_back(id); }
    return ids;
}

// GPT-2's byte-level alphabet: printable Latin-1 bytes stand for themselves, every other byte for
// the next code point from U+0100 on.
std::string byte_level_symbol(unsigned char byte) {
    const auto printable = [](unsigned value) {
        return (value >= 0x21 && value <= 0x7e) || (value >= 0xa1 && value <= 0xac) ||
               (value >= 0xae && value <= 0xff);
    };
    unsigned code = byte;
    if (!printable(byte)) {
        code = 0x100;
        for (unsigned value = 0; value < byte; ++value) {
            if (!printable(value)) { ++code; }
        }
    }
    std::string out;
    if (code < 0x80) {
        out += static_cast<char>(code);
    } else {
        out += static_cast<char>(0xc0 | (code >> 6));
        out += static_cast<char>(0x80 | (code & 0x3f));
    }
    return out;
}

void test_logprobs(const q4::Frontend& frontend, const text::BytePairTokenizer& tokenizer,
                   const Json& fixture) {
    // Every fixture: scoring leaves the text alone, and entries tile it at every round size.
    for (const Json& item : fixture.at("parser")) {
        const std::string name = item.at("name");
        q4::PreparedPrompt prompt;
        prompt.reasoning  = mode(item.at("effort"));
        prompt.tools_json = item.at("tools").get<std::string>();
        const auto ids    = item.at("ids").get<std::vector<TokenId>>();
        std::vector<TokenLogprob> reference;
        for (const std::size_t round : {std::size_t{1}, std::size_t{3}, ids.size()}) {
            const std::string label = name + " scored round " + std::to_string(round);
            const Scored got        = run_scored(frontend, prompt, ids, round);
            check(Json{got.text.reasoning, got.text.content, got.text.calls} == item.at("final"),
                  label + " changed the text");
            check_entries(tokenizer, ids, got, label);
            if (round == 1) {
                reference = got.entries;
            } else {
                check(got.entries.size() == reference.size() &&
                          std::equal(got.entries.begin(), got.entries.end(), reference.begin(),
                                     [](const TokenLogprob& a, const TokenLogprob& b) {
                                         return a.id == b.id && a.channel == b.channel &&
                                                a.text_begin == b.text_begin &&
                                                a.text_end == b.text_end;
                                     }),
                      label + " entries depend on the round size");
            }
        }
    }

    // A call opened in reasoning: only the reasoning tokens before it are scored; the call markers,
    // its body and the stop token are not.
    const Json tools = Json::array(
        {{{"type", "function"},
          {"function", {{"name", "bash"}, {"parameters", {{"type", "object"}}}}}}});
    q4::PreparedPrompt reasoning;
    reasoning.reasoning  = q4::ReasoningMode::High;
    reasoning.tools_json = tools.dump();
    const std::vector<TokenId> lead = encode(tokenizer, "Let me run it.");
    std::vector<TokenId> ids        = lead;
    for (const TokenId id : encode(tokenizer, "<tool_call>\n<function=bash>\n</function>\n"
                                              "</tool_call><|im_end|>")) {
        ids.push_back(id);
    }
    for (const std::size_t round : {std::size_t{1}, std::size_t{5}, ids.size()}) {
        const Scored got = run_scored(frontend, reasoning, ids, round);
        check_entries(tokenizer, ids, got, "call in reasoning");
        check(got.text.calls.size() == 1 && got.entries.size() == lead.size() &&
                  index_of(got.entries.back()) == lead.size() - 1,
              "call in reasoning scored a call token, round " + std::to_string(round));
    }

    // The three byte tokens of one code point are released together, sharing its range.
    q4::PreparedPrompt off;
    off.reasoning  = q4::ReasoningMode::Off;
    off.tools_json = "[]";
    std::vector<TokenId> bytes;
    for (const unsigned char byte : std::string("\xe4\xb8\xad")) {
        bytes.push_back(tokenizer.token_id(byte_level_symbol(byte)));
    }
    bytes.push_back(encode(tokenizer, "!").front());
    {
        q4::GenerationOutput output = frontend.make_output_session(off, {});
        std::vector<TokenLogprob> entries;
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            const ops::LogprobRecord record = record_for(index, bytes[index]);
            (void)output.preview(std::span(bytes).subspan(index, 1), std::span(&record, 1),
                                 static_cast<std::uint32_t>(bytes.size() - index),
                                 FinishReason::OutputLimit);
            const q4::PublishedOutput published = output.commit_preview();
            std::size_t released            = 0;
            for (const OutputDelta& delta : published) {
                released += delta.logprobs.size();
                entries.insert(entries.end(), delta.logprobs.begin(), delta.logprobs.end());
            }
            check(released == (index < 2 ? 0U : index == 2 ? 3U : 1U),
                  "split code point released " + std::to_string(released) + " at token " +
                      std::to_string(index));
        }
        check(entries.size() == 4 && entries[0].text_begin == 0 && entries[0].text_end == 3 &&
                  entries[1].text_begin == 0 && entries[2].text_end == 3 &&
                  entries[0].bytes == "\xe4" && entries[3].text_begin == 3 &&
                  entries[3].text_end == 4,
              "split code point entries have the wrong ranges or bytes");
    }

    // A stop string cuts the entry that straddles it and drops the tokens past it.
    const std::vector<TokenId> words = encode(tokenizer, "alpha beta gamma delta");
    StopPolicy stop;
    stop.strings.push_back({.text = "ta gam", .channel = OutputChannel::Content});
    for (const std::size_t round : {std::size_t{1}, words.size()}) {
        const Scored got = run_scored(frontend, off, words, round, stop);
        check(got.text.finish == FinishReason::StopString && got.text.content == "alpha be",
              "stop string content: " + got.text.content);
        check_entries(tokenizer, words, got, "stop string round " + std::to_string(round));
        check(!got.entries.empty() && got.entries.back().text_end == got.text.content.size(),
              "the straddling entry was not cut at the stop string");
    }

    // Raw output publishes every token, control ids included, as content: one entry each.
    std::vector<TokenId> raw = encode(tokenizer, "<think>\nhm</think>\n\nanswer");
    raw.push_back(248046); // <|im_end|>
    for (const std::size_t round : {std::size_t{1}, raw.size()}) {
        const Scored got = run_scored(frontend, reasoning, raw, round, {}, {.raw = true});
        check_entries(tokenizer, raw, got, "raw round " + std::to_string(round));
        check(got.entries.size() == raw.size() && got.text.reasoning.empty(),
              "raw output scored " + std::to_string(got.entries.size()) + " of " +
                  std::to_string(raw.size()) + " tokens");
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
    test_logprobs(frontend, tokenizer, fixture);
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
