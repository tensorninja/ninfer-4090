// Run with NINFER_QWEN4_TOKENIZER_DIR pointing at the checkpoint (not tokenizer-compat/).
#include "targets/qwen4/impl/frontend/encoder.h"
#include "targets/qwen4/impl/frontend/output_session.h"
#include "ninfer/targets/qwen4/frontend.h"

#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {
using namespace ninfer;
namespace q4 = targets::qwen4;
using Json   = nlohmann::json;

std::string read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

void check(bool ok, const std::string& context) {
    if (!ok) throw std::runtime_error(context);
}

q4::ReasoningMode mode(const Json& item) {
    const auto name = item.at("effort");
    if (name == "low") return q4::ReasoningMode::Low;
    if (name == "off") return q4::ReasoningMode::Off;
    if (name == "xhigh") return q4::ReasoningMode::XHigh;
    return q4::ReasoningMode::High;
}

struct Accumulator {
    std::string reasoning, content;
    Json calls = Json::array();

    void append(const q4::ParsedDelta& d) {
        reasoning += d.reasoning;
        content += d.content;
        for (const auto& c : d.calls) { calls.push_back({c.index, c.name, c.arguments_json}); }
    }

    Json value() const { return {reasoning, content, calls}; }
};

void test_parser(const text::BytePairTokenizer& tok, const Json& item) {
    const auto ids         = item.at("ids").get<std::vector<TokenId>>();
    const std::string name = item.at("name");
    const auto tools       = text::pyjson::parse(item.at("tools").get<std::string>());
    // Round at every possible token boundary, including the empty first/last round.
    for (std::size_t split = 0; split <= ids.size(); ++split) {
        q4::OutputSession s(tok, mode(item), tools);
        Accumulator total;
        total.append(s.push(std::span(ids).first(split)));
        total.append(s.push(std::span(ids).subspan(split)));
        total.append(s.finish());
        check(total.value() == item.at("final"),
              name + " split " + std::to_string(split) + ": " + total.value().dump());
        check(s.stop_token().value_or(-1) == item.at("stop"), name + " stop id");
    }
    q4::OutputSession s(tok, mode(item), tools);
    const auto& deltas = item.at("deltas");
    for (std::size_t i = 0; i <= ids.size(); ++i) {
        Accumulator got;
        got.append(i == ids.size() ? s.finish() : s.push(std::span(ids).subspan(i, 1)));
        check(got.value() == deltas.at(i), name + " delta " + std::to_string(i) + ": " +
                                               got.value().dump() + " expected " +
                                               deltas.at(i).dump());
    }
}
} // namespace

int main() {
    const char* dir = std::getenv("NINFER_QWEN4_TOKENIZER_DIR");
    if (!dir) {
        std::cout << "skip: set NINFER_QWEN4_TOKENIZER_DIR\n";
        return 77;
    }
    std::filesystem::path root(dir);
    const auto generation = read(root / "generation_config.json");
    const text::BytePairTokenizer tok(
        {.tokenizer_json         = read(root / "tokenizer-compat/tokenizer.json"),
         .tokenizer_config_json  = read(root / "tokenizer_config.json"),
         .generation_config_json = generation});
    const auto config = Json::parse(generation);
    check(config.at("eos_token_id") == Json(q4::kStopIds) &&
              q4::kSamplingDefaults.thinking.top_k == config.at("top_k").get<int>() &&
              q4::kSamplingDefaults.thinking.temperature == config.at("temperature").get<float>() &&
              q4::kSamplingDefaults.thinking.top_p == config.at("top_p").get<float>(),
          "generation defaults");
    const auto fixture = Json::parse(
        read(std::filesystem::path(NINFER_SOURCE_DIR) / "tests/targets/qwen4/frontend.json"));
    q4::Qwen4ChatEncoder encoder(tok);
    for (const auto& item : fixture.at("encoder")) {
        const auto messages = text::pyjson::parse(item.at("messages").get<std::string>()),
                   tools    = text::pyjson::parse(item.at("tools").get<std::string>());
        const q4::EncodeOptions opts{mode(item), item.at("generation"), item.at("preserve")};
        const auto chat     = encoder.render_tokens(messages, tools, opts);
        const auto training = encoder.render_tokens_and_labels(messages, tools, opts);
        std::string name    = item.at("name");
        check(chat.ids == item.at("ids").get<std::vector<TokenId>>() &&
                  training.chat.ids == chat.ids &&
                  training.labels == item.at("labels").get<std::vector<TokenId>>(),
              name + " token ids or labels");
        Json media = Json::array();
        for (const auto& p : chat.media) {
            media.push_back({p.pad_offset, p.message_index, p.part_index,
                             p.kind == MediaKind::Image ? "image" : "video"});
        }
        check(media == item.at("media"), name + " placeholder binding");
        if (name.starts_with("plain-")) {
            // Same Python ids through the product overload, including the lossy effort map.
            const ChatMessage user{
                .role = "user", .parts = {{.text = messages.items()[0].find("content")->text()}}};
            for (const auto& [effort, expected] :
                 std::initializer_list<std::pair<ReasoningEffort::Level, std::string_view>>{
                     {ReasoningEffort::None, "off"},
                     {ReasoningEffort::Minimal, "off"},
                     {ReasoningEffort::Low, "low"},
                     {ReasoningEffort::Medium, "high"},
                     {ReasoningEffort::High, "high"},
                     {ReasoningEffort::XHigh, "xhigh"}}) {
                if (expected != item.at("effort").get<std::string>()) continue;
                PromptOptions product;
                product.reasoning_effort = ReasoningEffort(effort);
                check(encoder.render_tokens(std::span(&user, 1), product).ids == chat.ids,
                      name + " product request");
            }
        }
    }
    for (const auto& item : fixture.at("parser")) { test_parser(tok, item); }
    q4::OutputSession literal(tok, q4::ReasoningMode::Off);
    Accumulator output;
    output.append(literal.push(fixture.at("literal_call").at("ids").get<std::vector<TokenId>>()));
    output.append(literal.finish());
    check(output.content == fixture.at("literal_call").at("content").get<std::string>() &&
              output.calls.empty(),
          "ordinary-token call spelling must not invoke a function");
    // Embedding framing: the trainer's ids for its default instruction and item "hello".
    const auto frontend = q4::make_frontend(
        {.tokenizer_json                 = read(root / "tokenizer-compat/tokenizer.json"),
         .tokenizer_config_json          = read(root / "tokenizer_config.json"),
         .generation_config_json         = generation,
         .preprocessor_config_json       = read(root / "preprocessor_config.json"),
         .video_preprocessor_config_json = read(root / "video_preprocessor_config.json")});
    const std::string tagged = "a <think> b <tool_call> c";
    const EmbeddingInput embedding{
        .instruction = "Represent this document for retrieval.",
        .items       = {{.parts = {{.text = "hello"}}}, {.parts = {{.text = tagged}}}}};
    const auto embedded = frontend.prepare_embedding(embedding);
    check(embedded.state.token_ids ==
              std::vector<TokenId>{248045, 8678, 198,    24342, 286,    4879, 369,    716,   310,
                                   974,    13,   248046, 198,   248045, 8678, 198,    63527, 411,
                                   2128,   364,  54476,  13,    248046, 198,  248045, 846,   198},
          "embedding state ids");
    const auto item = [&](std::size_t i) {
        const auto& b = embedded.branches.at(i);
        return std::vector<TokenId>(embedded.branch_tokens.begin() + b.begin,
                                    embedded.branch_tokens.begin() + b.begin + b.length);
    };
    check(item(0) == std::vector<TokenId>{14556, 248046, 248044}, "embedding item ids");
    // Caller text is kev-v1 escaped and encoded with added-token parsing, as on every family, so
    // <think> and <tool_call> in an item are their special ids 248068 and 248058.
    check(item(1) == std::vector<TokenId>{64, 220, 248068, 292, 220, 248058, 272, 248046, 248044},
          "embedding item special-token ids");
    std::cout << fixture.at("encoder").size() << " exact encoder ids/labels/media; "
              << fixture.at("parser").size()
              << " exact output sessions (each token delta and all two-round splits); "
                 "embedding state and item ids\n";
}
