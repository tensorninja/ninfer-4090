#include "ninfer/targets/muse_glimmer/frontend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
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
                    const std::string ppm = "P6\n28 28\n255\n" + std::string(28 * 28 * 3, '*');
                    p.media.bytes.assign(ppm.begin(), ppm.end());
                    p.cache_breakpoint = true;
                }
            }
        }
    }
    return input;
}

void test_encoder(const muse::Frontend& frontend, const Json& fixture) {
    namespace processor = media::muse_glimmer;
    check(processor::sample_indices(198, 29.97) ==
              std::vector<int>{0, 17, 35, 53, 71, 89, 107, 125, 143, 161, 179, 197},
          "nonintegral fps, odd count and truncated linspace");
    check(processor::sample_indices(1500, 2).size() == 600, "video sampling cap");
    check(processor::sample_indices(1, 24) == std::vector<int>{0}, "single-frame sampling");
    // Both 2x2 and 3x3 are exact aspect matches. The pinned Python set visits 3x3 first.
    const std::string square = "P6\n57 57\n255\n" + std::string(57 * 57 * 3, '*');
    check(processor::preprocess(std::vector<std::uint8_t>(square.begin(), square.end()), false, 9)
                  .rows() == 9,
          "square resize tie");
    const auto& tok = frontend.tokenizer();
    for (const auto& pair : fixture.at("texts")) {
        const std::string text = pair[0];
        const auto ids         = tok.encode(text);
        check(ids == pair[1].get<Ids>(), "tokenization: " + text + " got " + Json(ids).dump());
        check(tok.decode(ids) == text && frontend.count_text_tokens(text) == ids.size(), "decode");
    }
    std::size_t index = 0;
    for (const auto& chat : fixture.at("chats")) {
        const auto& params   = chat.at("params");
        const auto date      = params.at("current_date").get<std::string>();
        auto input           = request(params);
        const auto prepared  = frontend.prepare(input, date);
        const auto rendered  = tok.decode(prepared.token_ids);
        std::string expected = chat.at("text");
        Ids expected_ids;
        for (auto id : chat.at("ids").get<Ids>()) {
            if (id == muse::kPatch) {
                expected_ids.insert(expected_ids.end(), {200080, id, 200081});
            } else if (id == muse::kVideo) {
                expected_ids.insert(expected_ids.end(),
                                    {200082, 2256, 38, 220, 28, 26, 28, 95, id, 200083});
            } else {
                expected_ids.push_back(id);
            }
        }
        if (index == 1) { expected = tok.decode(expected_ids); }
        auto diff =
            std::mismatch(rendered.begin(), rendered.end(), expected.begin(), expected.end());
        const auto pos = diff.first - rendered.begin();
        check(rendered == expected, "render " + std::to_string(index) + " at " +
                                        std::to_string(pos) + ": " + rendered.substr(pos, 90) +
                                        " expected " + expected.substr(pos, 90));
        check(prepared.token_ids == expected_ids, "chat token IDs " + std::to_string(index));
        input.options.preserve_thinking = true;
        check(frontend.prepare(input, date).token_ids == prepared.token_ids,
              "history reasoning changed");
        if (index == 1) {
            check(prepared.summary().has_media && prepared.media.size() == 3, "media count");
            const Ids placeholders{muse::kPatch, muse::kVideo, muse::kPatch};
            check(prepared.media[0].item.groups[0].identity ==
                          prepared.media[2].item.groups[0].identity &&
                      prepared.media[0].item.groups[0].identity !=
                          prepared.media[1].item.groups[0].identity,
                  "media identity must distinguish the modality");
            const auto one = std::string("P6\n28 28\n255\n") + std::string(28 * 28 * 3, '*');
            std::vector<std::uint8_t> rgb(one.begin(), one.end());
            reject([&] { (void)processor::preprocess(rgb, false, 0); });
            ++rgb.back();
            check(processor::preprocess(rgb, false, 1).groups[0].identity !=
                      prepared.media[0].item.groups[0].identity,
                  "media identity must distinguish changed pixels");
            for (std::size_t i = 0; i < placeholders.size(); ++i) {
                const auto& span = prepared.media[i];
                check(span.runs.size() == 1 && span.runs[0].count == 1 &&
                          prepared.token_ids.at(span.runs[0].token_begin) == placeholders[i] &&
                          span.item.patches.size() == 4 * 1176 && span.item.patches.front() == 42 &&
                          std::any_of(prepared.boundaries.begin(), prepared.boundaries.end(),
                                      [&](auto b) {
                                          return b.publish &&
                                                 b.depth == span.first_token + span.token_count;
                                      }),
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

// Decision layouts against the contract's own encoding (frontend_fixtures.py): every text
// kev-escaped and encoded alone with added-token parsing. A state split at "\n\n" into user items
// joins back.
void test_decisions(const muse::Frontend& frontend, const Json& fixture) {
    for (const auto& record : fixture.at("decisions")) {
        DecisionInput input;
        const std::string state = record.at("state");
        const auto split        = state.find("\n\n");
        for (const std::string& text :
             split == std::string::npos
                 ? std::vector<std::string>{state}
                 : std::vector<std::string>{state.substr(0, split), state.substr(split + 2)}) {
            input.state.push_back({.parts = {{.text = text}}});
        }
        for (const auto& question : record.at("questions")) {
            input.questions.push_back(
                {.instructions = {{.text = question.at("instructions").get<std::string>()}},
                 .options      = question.at("options").get<std::vector<std::string>>()});
        }
        const muse::DecisionPrompt prompt = frontend.prepare_decision(input);
        check(prompt.state.token_ids == record.at("state_ids").get<Ids>(), "decision state ids");
        check(prompt.state_tokens() == prompt.state.token_ids.size(), "decision state length");
        const auto& branches = record.at("branches");
        check(prompt.branches.size() == branches.size(), "decision branch count");
        for (std::size_t i = 0; i < branches.size(); ++i) {
            const DecisionBranch& branch = prompt.branches[i];
            const Ids ids(prompt.branch_tokens.begin() + branch.begin,
                          prompt.branch_tokens.begin() + branch.begin + branch.length);
            check(ids == branches[i].at("ids").get<Ids>(), "decision branch ids");
            check(branch.option_readouts ==
                      branches[i].at("options").get<std::vector<std::uint32_t>>(),
                  "decision option readouts");
        }
    }
    // A text breakpoint snaps back to the last token ending inside its part.
    DecisionInput marked;
    marked.state.push_back(
        {.parts = {{.text = "alpha beta", .cache_breakpoint = true}, {.text = " gamma"}}});
    marked.questions.push_back({.instructions = {{.text = "q"}}, .options = {"a", "b"}});
    const muse::DecisionPrompt prompt = frontend.prepare_decision(marked);
    const auto& tok                   = frontend.tokenizer();
    const auto opening                = frontend.prepare_decision(
        {.state = {{.parts = {{.text = "alpha beta"}}}}, .questions = marked.questions});
    check(
        prompt.cache_breakpoints == std::vector<std::uint32_t>{static_cast<std::uint32_t>(
                                        opening.state.token_ids.size())} &&
            tok.decode(std::span(prompt.state.token_ids).subspan(opening.state.token_ids.size())) ==
                " gamma",
        "decision text breakpoint");
    // A transcript closes every turn and keeps the compact system turn.
    DecisionInput transcript;
    transcript.state.push_back(
        {.kind = DecisionItemKind::Developer, .parts = {{.text = "Be terse"}}});
    transcript.state.push_back({.parts = {{.text = "Hi <|eot|>"}}});
    transcript.state.push_back({.kind = DecisionItemKind::Assistant, .parts = {{.text = "Hello"}}});
    transcript.questions = marked.questions;
    const auto rendered  = frontend.prepare_decision(transcript);
    check(tok.decode(rendered.state.token_ids) ==
              "<|begin_of_text|><|start|>system<|message|>You are an open source large language "
              "model trained by Meta Superintelligence Labs\n\nBe terse<|eot|><|start|>user"
              "<|message|>Hi <\xC2\xA6"
              "eot\xC2\xA6><|eot|><|start|>assistant to=user<|message|>Hello<|eot|>",
          "decision transcript");
    // Adjacent text parts are escaped as one string, so a control token split across them stays
    // text in both state forms and a split <|patch|> opens no image.
    const auto split_controls = [&](const muse::DecisionPrompt& split,
                                    const muse::DecisionPrompt& whole, const char* form) {
        check(split.state.token_ids == whole.state.token_ids && split.state.media.empty(),
              std::string(form) + " split control token");
        check(std::ranges::count(split.state.token_ids, muse::kPatch) == 0,
              std::string(form) + " split patch placeholder");
    };
    const auto split_state = [&](std::vector<DecisionItem> leading) {
        DecisionInput split{.state = leading, .questions = marked.questions};
        DecisionInput whole{.state = std::move(leading), .questions = marked.questions};
        split.state.push_back(
            {.parts = {{.text = "a<"}, {.text = "|eot|> b <|pat"}, {.text = "ch|> c"}}});
        whole.state.push_back({.parts = {{.text = "a<|eot|> b <|patch|> c"}}});
        return std::pair{frontend.prepare_decision(split), frontend.prepare_decision(whole)};
    };
    const auto [user_split, user_whole] = split_state({});
    split_controls(user_split, user_whole, "user-only");
    check(std::ranges::count(user_split.state.token_ids, muse::kEot) == 1, "user-only eot count");
    const auto [turn_split, turn_whole] =
        split_state({{.kind = DecisionItemKind::Developer, .parts = {{.text = "Be terse"}}}});
    split_controls(turn_split, turn_whole, "transcript");
    check(std::ranges::count(turn_split.state.token_ids, muse::kEot) == 2, "transcript eot count");
    // Function arguments the wire accepts but that are not a JSON object render as no arguments.
    const auto with_call = [&](std::string arguments) {
        DecisionInput input{.questions = marked.questions};
        input.state = {{.parts = {{.text = "Look it up"}}},
                       {.kind      = DecisionItemKind::FunctionCall,
                        .call_id   = "c1",
                        .name      = "search",
                        .arguments = std::move(arguments)}};
        return frontend.prepare_decision(input).state.token_ids;
    };
    const Ids no_arguments = with_call("{}");
    for (const char* arguments : {"[]", "null", "\"q\"", "{\"q\":", "not json"}) {
        check(with_call(arguments) == no_arguments,
              std::string("non-object arguments render as none: ") + arguments);
    }
    const Ids escaped = with_call(R"({"q":"<|eot|>"})");
    check(escaped != no_arguments && std::ranges::count(escaped, muse::kEot) ==
                                         std::ranges::count(no_arguments, muse::kEot),
          "object arguments render escaped");
}

// Embedding layouts against the contract's own encoding (frontend_fixtures.py): the state is
// BOS, the system turn holding the escaped instruction (none when empty) and the user opener;
// each item is its coalesced, escaped text, <|eot|> and the pooling <|end_of_text|>.
void test_embeddings(const muse::Frontend& frontend, const Json& fixture) {
    for (const auto& record : fixture.at("embeddings")) {
        EmbeddingInput input{.instruction = record.at("instruction")};
        for (const auto& parts : record.at("items")) {
            auto& item = input.items.emplace_back();
            for (const auto& text : parts) { item.parts.push_back({.text = text}); }
        }
        const muse::DecisionPrompt prompt = frontend.prepare_embedding(input);
        check(prompt.state.token_ids == record.at("state_ids").get<Ids>(), "embedding state ids");
        const auto& items = record.at("item_ids");
        check(prompt.branches.size() == items.size(), "embedding item count");
        for (std::size_t i = 0; i < items.size(); ++i) {
            const DecisionBranch& branch = prompt.branches[i];
            const Ids ids(prompt.branch_tokens.begin() + branch.begin,
                          prompt.branch_tokens.begin() + branch.begin + branch.length);
            check(ids == items[i].get<Ids>(), "embedding item ids");
        }
    }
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
        {read(path / "tokenizer.json"), read(path / "tokenizer_config.json"), config}, true,
        read(path / "processor_config.json"));
    const auto fixture =
        Json::parse(read(NINFER_SOURCE_DIR "/tests/fixtures/muse_glimmer_frontend.json"));
    test_encoder(frontend, fixture);
    test_decisions(frontend, fixture);
    test_embeddings(frontend, fixture);
    if (const auto* root = std::getenv("NINFER_MUSE_GLIMMER_VISION_FIXTURES")) {
        const auto batch = read(std::filesystem::path(root) / "batch.mkv");
        PromptInput input;
        auto& user       = input.messages.emplace_back();
        user.role        = "user";
        auto& video      = user.parts.emplace_back();
        video.kind       = MessagePartKind::Media;
        video.media.kind = MediaKind::Video;
        video.media.bytes.assign(batch.begin(), batch.end());
        const auto prepared = frontend.prepare(std::move(input));
        const auto& span    = prepared.media.at(0);
        // Tokenizer.json BPE ids for Time: {0..15}.0s, one group per second.
        constexpr TokenId seconds[]{28, 29, 30,  31,  32,  33,  34,  35,
                                    36, 37, 580, 825, 738, 974, 981, 859};
        Ids expected{200082};
        for (std::size_t i = 0; i < 16; ++i) {
            expected.insert(expected.end(), {2256, 38, 220, seconds[i], 26, 28, 95});
            const auto& run = span.runs.at(i);
            check(run.token_begin == span.first_token + expected.size() && run.count == 256 &&
                      run.group == i && run.feature_row == 256 * i,
                  "video feature rows");
            expected.insert(expected.end(), 256, muse::kVideo);
            expected.push_back(i == 15 ? 200083 : 200087);
        }
        check(expected.size() == span.token_count &&
                  std::equal(expected.begin(), expected.end(),
                             prepared.token_ids.begin() + span.first_token),
              "video group timestamps and separators");
    }
    test_output(frontend, fixture);
    return 0;
} catch (const std::exception& e) {

    std::cerr << e.what() << '\n';
    return 1;
}
