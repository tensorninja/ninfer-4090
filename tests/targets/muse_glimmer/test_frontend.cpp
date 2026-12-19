#include "ninfer/targets/muse_glimmer/frontend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
using namespace ninfer;
namespace muse = targets::muse_glimmer;
using Json     = nlohmann::ordered_json;
using Ids      = std::vector<TokenId>;

std::string read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), {}};
}

void check(bool ok, const std::string& context) {
    if (!ok) { throw std::runtime_error(context); }
}

template <class F>
void reject(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

PromptInput request(const Json& params) {
    PromptInput input;
    auto& options                 = input.options;
    options.add_generation_prompt = params.at("add_generation_prompt");
    const auto& effort            = params.at("reasoning_effort");
    if (effort == "low") { options.reasoning_effort = ReasoningEffort::Low; }
    if (effort == "medium") { options.reasoning_effort = ReasoningEffort::Medium; }
    if (effort == "high") { options.reasoning_effort = ReasoningEffort::High; }
    if (effort == "xhigh") { options.reasoning_effort = ReasoningEffort::XHigh; }
    for (const auto& tool : params.at("tools")) { options.tool_jsons.push_back(tool.dump()); }
    for (const auto& item : params.at("messages")) {
        auto& m             = input.messages.emplace_back();
        m.role              = item.at("role");
        m.reasoning_content = item.value("reasoning_content", "");
        m.tool_call_id      = item.value("tool_call_id", "");
        for (const auto& tc : item.value("tool_calls", Json::array())) {
            const auto& fn = tc.at("function");
            m.tool_calls.push_back({tc.at("id"), fn.at("name"), fn.at("arguments").dump()});
        }
        const auto& content = item.at("content");
        if (content.is_string()) {
            m.parts.push_back({.text = content});
        } else {
            for (const auto& part : content) {
                auto& p = m.parts.emplace_back();
                if (part.contains("text")) {
                    p.text = part.at("text");
                } else {
                    p.kind       = MessagePartKind::Media;
                    p.media.kind = part.at("type") == "video" ? MediaKind::Video : MediaKind::Image;
                    p.media.bytes.push_back(42);
                }
            }
        }
    }
    return input;
}

void test_encoder(const muse::Frontend& frontend, const Json& fixture) {
    const auto& tok = frontend.tokenizer();
    for (const auto& pair : fixture.at("texts")) {
        const std::string text = pair[0];
        const auto ids         = tok.encode(text);
        check(ids == pair[1].get<Ids>(), "tokenization: " + text + " got " + Json(ids).dump());
        check(tok.decode(ids) == text && frontend.count_text_tokens(text) == ids.size(), "decode");
    }
    std::size_t index = 0;
    for (const auto& chat : fixture.at("chats")) {
        const auto& params         = chat.at("params");
        const auto date            = params.at("current_date").get<std::string>();
        auto input                 = request(params);
        const auto prepared        = frontend.prepare(input, date);
        const auto rendered        = tok.decode(prepared.token_ids);
        const std::string expected = chat.at("text");
        auto diff =
            std::mismatch(rendered.begin(), rendered.end(), expected.begin(), expected.end());
        const auto pos = diff.first - rendered.begin();
        check(rendered == expected, "render " + std::to_string(index) + " at " +
                                        std::to_string(pos) + ": " + rendered.substr(pos, 90) +
                                        " expected " + expected.substr(pos, 90));
        check(prepared.token_ids == chat.at("ids").get<Ids>(),
              "chat token IDs " + std::to_string(index));
        input.options.preserve_thinking = true;
        check(frontend.prepare(input, date).token_ids == prepared.token_ids,
              "history reasoning changed");
        if (index == 1) {
            check(prepared.summary().has_media && prepared.media.size() == 3, "media count");
            const Ids placeholders{muse::kPatch, muse::kVideo, muse::kPatch};
            for (std::size_t i = 0; i < placeholders.size(); ++i) {
                const auto& span = prepared.media[i];
                check(prepared.token_ids.at(span.first_token) == placeholders[i] &&
                          span.token_count == 1 && span.input.bytes.at(0) == 42,
                      "media span");
            }
        }
        ++index;
    }
    const auto caps = frontend.prompt_capabilities();
    check(!caps.enable_thinking &&
              caps.reasoning_effort.default_effort == ReasoningEffort{ReasoningEffort::XHigh} &&
              caps.tool_call_format == ToolCallFormat::Native,
          "capabilities");
    for (const auto effort :
         {ReasoningEffort{ReasoningEffort::None}, ReasoningEffort{ReasoningEffort::Minimal},
          ReasoningEffort{ReasoningEffort::Max}, ReasoningEffort{0.25}}) {
        PromptInput input;
        input.options.reasoning_effort = effort;
        check(!caps.reasoning_effort.supports(effort), "invalid effort advertised");
        reject([&] { (void)frontend.prepare(input); });
    }
    PromptInput input;
    input.options.enable_thinking = false;
    reject([&] { (void)frontend.prepare(input); });
    reject([&] { (void)frontend.prepare_tokens({202048}); });
    input                                          = request(fixture.at("chats")[3].at("params"));
    input.messages[1].tool_calls[0].arguments_json = "[]";
    reject([&] { (void)frontend.prepare(input); });
}

void test_output(const muse::Frontend& frontend, const Json& fixture) {
    const auto prompt = frontend.prepare(request(fixture.at("chats")[3].at("params")));
    const auto& tok   = frontend.tokenizer();
    for (const auto& stream : fixture.at("streams")) {
        for (const auto field : {"ids", "full"}) {
            auto tokens = stream.at(field).get<Ids>();
            tokens.push_back(5);
            for (const std::size_t width : {std::size_t{1}, std::size_t{7}, tokens.size()}) {
                auto session = frontend.make_output_session(prompt, {});
                std::string reasoning, content;
                Json calls        = Json::array();
                std::size_t count = 0;
                while (count < tokens.size()) {
                    const auto ids =
                        std::span(tokens).subspan(count, std::min(width, tokens.size() - count));
                    const auto d = session.preview(ids, 4096, FinishReason::OutputLimit);
                    count += d.accepted_tokens;
                    for (const auto& delta : session.commit_preview()) {
                        if (delta.channel == OutputChannel::Reasoning) {
                            reasoning += delta.text;
                        } else if (delta.channel == OutputChannel::Content) {
                            content += delta.text;
                        } else {
                            calls.push_back(
                                {{"name", delta.tool_call.name},
                                 {"arguments", Json::parse(delta.tool_call.arguments_json)}});
                        }
                    }
                    if (d.finished()) {
                        check(d.finish_reason == FinishReason::StopToken, "stop");
                        break;
                    }
                }
                check(count == tokens.size() - 1, "EOT accepted suffix");
                check(reasoning == stream.at("reasoning").get<std::string>() &&
                          content == stream.at("content").get<std::string>(),
                      "stream text");
                check(calls == stream.at("calls"), "stream calls: " + calls.dump());
                check(session.reasoning_tokens() == tok.encode(reasoning).size(),
                      "reasoning count");
            }
        }
    }
    auto session   = frontend.make_output_session(prompt, {});
    auto ids       = tok.encode(" to=search<|message|>{\"q\":42}<|eom|><|start|>assistant "
                                      "to=user<|message|>abc<|reserved_special_token_2|><|end_of_text|>tail");
    const auto d   = session.preview(ids, 1024, FinishReason::OutputLimit);
    const auto out = session.commit_preview();
    check(d.finish_reason == FinishReason::StopToken && d.accepted_tokens + 1 == ids.size() &&
              out.size() == 2 && out[0].tool_call.name == "search" &&
              out[0].tool_call.arguments_json == "{\"q\":42}" && out[1].text == "abc",
          "JSON call / EOS");
    session = frontend.make_output_session(prompt, {.strings = {{.text = "abcdef"}}});
    ids     = tok.encode(" to=user<|message|>\xF0\x9F\xAB\xA0\nabcdef tail");
    std::string visible;
    std::size_t scored = 0;
    for (const auto id : ids) {
        const ops::LogprobRecord score{.lp = -1, .top_id = {-1}};
        const auto step = session.preview({&id, 1}, {&score, 1}, 100, FinishReason::OutputLimit);
        for (const auto& delta : session.commit_preview()) {
            visible += delta.text;
            for (const auto& entry : delta.logprobs) {
                check(entry.text_begin < entry.text_end && entry.text_end <= visible.size(),
                      "logprob range");
                ++scored;
            }
        }
        if (step.finished()) {
            check(step.finish_reason == FinishReason::StopString, "stop string");
            break;
        }
    }
    check(visible == "\xF0\x9F\xAB\xA0\n" && scored == tok.encode(visible).size(),
          "UTF-8 / stop / scores");
    session = frontend.make_output_session(prompt, {});
    ids = tok.encode(" to=search<|message|><atem:function_calls>\n<atem:invoke name=\"search\">");
    check(session.preview(ids, ids.size(), FinishReason::OutputLimit).finished() &&
              session.commit_preview().empty(),
          "truncated tool leaked");
}
} // namespace

int main() try {
    const auto* dir = std::getenv("NINFER_MUSE_GLIMMER_TOKENIZER_DIR");
    if (!dir || !*dir) {
        std::cout << "set NINFER_MUSE_GLIMMER_TOKENIZER_DIR to the checkpoint directory\n";
        return 77;
    }
    const std::filesystem::path path(dir);
    const auto config   = read(path / "generation_config.json");
    const auto defaults = muse::sampling_defaults(config);
    for (auto preset : {defaults.thinking, defaults.non_thinking}) {
        check(preset.temperature == 1.F && preset.top_k == 64 && preset.top_p == 0.95F,
              "sampling defaults");
    }
    const muse::Frontend frontend(
        {read(path / "tokenizer.json"), read(path / "tokenizer_config.json"), config}, true);
    const auto fixture =
        Json::parse(read(NINFER_SOURCE_DIR "/tests/fixtures/muse_glimmer_frontend.json"));
    test_encoder(frontend, fixture);
    test_output(frontend, fixture);
    return 0;
} catch (const std::exception& e) {

    std::cerr << e.what() << '\n';
    return 1;
}
