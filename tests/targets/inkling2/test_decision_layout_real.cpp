#include <ninfer/targets/inkling2/frontend.h>

#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::targets::inkling2;
namespace fi = frontend_internal;

#define CHECK(...)                                                                                 \
    do {                                                                                           \
        if (!(__VA_ARGS__)) { throw std::runtime_error(#__VA_ARGS__); }                            \
    } while (false)

DecisionItem user_item(std::vector<DecisionPart> parts) { return {.parts = std::move(parts)}; }

std::vector<DecisionPart> text_parts(std::string text) { return {{.text = std::move(text)}}; }

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void check_layout(const Frontend& frontend, const fi::Tokenizer& tokenizer) {
    for (TokenId id = 200011; id <= 200015; ++id) {
        const std::string name = "<|unused_" + std::to_string(id) + "|>";
        CHECK(tokenizer.is_special(id));
        CHECK(tokenizer.encode(name) == std::vector<TokenId>{id});
        CHECK(std::ranges::none_of(tokenizer.encode(name, fi::AddedTokens::Literal),
                                   [&](TokenId token) { return tokenizer.is_added(token); }));
    }

    // Independent HF tokenizer.json layout of a rendered TypeSafe state and two branches.
    DecisionInput input{.state     = {user_item({{.text = "note: <|message_user|>"}})},
                        .questions = {{text_parts("Match?"), {"no", "yes"}},
                                      {text_parts("Pick"), {"<|unused_200015|>", "other"}}}};
    const auto prompt = frontend.prepare_decision(input);
    CHECK(prompt.state.token_ids ==
          std::vector<TokenId>{200011, 1961, 25, 196982, 5131, 65752, 62, 2986, 5131, 29});
    CHECK(prompt.branch_tokens ==
          std::vector<TokenId>{200012, 31749,  30,    200013, 316,    200014, 200013, 4298,  200014,
                               200015, 200012, 33836, 200013, 27,     5131,   130041, 62,    68058,
                               79130,  5131,   29,    200014, 200013, 995,    200014, 200015});
    CHECK(prompt.branches.size() == 2);
    CHECK(prompt.branches[0].begin == 0 && prompt.branches[0].length == 10);
    CHECK(prompt.branches[1].begin == 10 && prompt.branches[1].length == 16);
    CHECK(prompt.branches[0].option_readouts == std::vector<std::uint32_t>{5, 8});
    CHECK(prompt.branches[1].option_readouts == std::vector<std::uint32_t>{11, 14});
    CHECK(prompt.state_tokens() == 10 && decision_context_tokens(prompt) == 26);
    CHECK(prompt.summary.input_tokens() == 36 && prompt.summary.options == 4 &&
          !prompt.state.has_media());
    input.state = {user_item({{.text = "note: <|message"}, {.text = "_user|>"}})};
    CHECK(frontend.prepare_decision(input).state.preprocessing_digest ==
          prompt.state.preprocessing_digest);
    input.state.front().parts.front().text += " ";
    CHECK(frontend.prepare_decision(input).state.preprocessing_digest !=
          prompt.state.preprocessing_digest);
}

std::string xs(std::size_t count) {
    std::string text;
    text.reserve(2 * count);
    while (count--) { text += " x"; }
    return text;
}

void check_limits(const Frontend& frontend) {
    // Each ` x` is one token; with one empty option the branch has four delimiters.
    DecisionInput input{.state     = {user_item({{.text = xs(65535)}})},
                        .questions = {{text_parts(xs(8188)), {""}}},
                        .overflow  = DecisionStateOverflow::Reject};
    const auto exact = frontend.prepare_decision(input);
    CHECK(exact.state_tokens() == 65536 && !exact.summary.state_truncated());
    CHECK(decision_context_tokens(exact) == 73728);
    input.questions[0].instructions[0].text += " x";
    try {
        (void)frontend.prepare_decision(input);
        CHECK(false);
    } catch (const DecisionInputError& error) {
        CHECK(std::string_view(error.what()).starts_with("branch too long:"));
    }
    input.questions[0].instructions[0].text.clear();
    input.state[0].parts[0].text += " discarded";
    try {
        (void)frontend.prepare_decision(input);
        CHECK(false);
    } catch (const DecisionInputError& error) {
        CHECK(std::string_view(error.what()).starts_with("state too long:"));
    }
    input.overflow       = DecisionStateOverflow::TruncateText;
    const auto truncated = frontend.prepare_decision(input);
    CHECK(truncated.summary.state_truncated() &&
          truncated.state.token_ids == exact.state.token_ids);
    CHECK(truncated.state.preprocessing_digest == exact.state.preprocessing_digest);
}

DecisionPart image(int width, int height, std::uint8_t pixel) {
    DecisionPart part{.kind = DecisionPartKind::Image};
    const auto header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    part.image.bytes.assign(header.begin(), header.end());
    part.image.bytes.insert(part.image.bytes.end(), width * height * 3, pixel);
    return part;
}

void check_images(const Frontend& frontend, const Frontend& text_only) {
    DecisionInput input{
        .state     = {user_item(
            {{.text = "A"}, image(41, 1, 17), {.text = "B"}, image(40, 81, 31), {.text = "C"}})},
        .questions = {{text_parts("Compare"), {"no", "yes"}}},
        .overflow  = DecisionStateOverflow::Reject};
    const auto prompt = frontend.prepare_decision(input);
    CHECK(prompt.state.token_ids == std::vector<TokenId>{200011, 32, 200005, 200054, 200054, 33,
                                                         200005, 200054, 200054, 200054, 34});
    CHECK(prompt.summary.images == 2 && prompt.summary.vision_tokens == 5 &&
          prompt.state.has_media());
    CHECK(prompt.state.media.at(0).first_pad == 3 && prompt.state.media.at(1).first_pad == 7);
    CHECK(prompt.state.images.at(0).patch_width == 4 &&
          prompt.state.images.at(0).patch_height == 2);
    CHECK(prompt.state.images.at(1).patch_width == 2 &&
          prompt.state.images.at(1).patch_height == 6);
    std::vector<DecisionPart>& parts = input.state[0].parts;
    input.questions[0].instructions  = text_parts("Something else");
    parts[1].detail                  = ImageDetail::Original;
    parts[3].detail                  = ImageDetail::Low;
    CHECK(frontend.prepare_decision(input).state.preprocessing_digest ==
          prompt.state.preprocessing_digest);
    ++parts[1].image.bytes.back();
    const auto changed = frontend.prepare_decision(input);
    CHECK(changed.state.token_ids == prompt.state.token_ids &&
          changed.state.preprocessing_digest != prompt.state.preprocessing_digest);
    CHECK(changed.state.media[0] != prompt.state.media[0] &&
          changed.state.media[1] == prompt.state.media[1]);
    try {
        (void)text_only.prepare_decision(input);
        CHECK(false);
    } catch (const RequestError& error) { CHECK(error.kind() == RequestErrorKind::Unavailable); }
    parts.push_back(image(1, 1, 0));
    try {
        (void)frontend.prepare_decision(input);
        CHECK(false);
    } catch (const DecisionMediaError& error) {
        CHECK(error.kind() == DecisionMediaErrorKind::BudgetExceeded && error.image_index() == 2);
    }
    parts.pop_back();
    parts[3].image.bytes.clear();
    try {
        (void)frontend.prepare_decision(input);
        CHECK(false);
    } catch (const DecisionMediaError& error) {
        CHECK(error.kind() == DecisionMediaErrorKind::InvalidMedia && error.image_index() == 1);
    }
}

} // namespace

int main() {
    const char* dir = std::getenv("NINFER_INKLING2_CHECKPOINT");
    if (!dir) {
        std::cout << "skip: NINFER_INKLING2_CHECKPOINT is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(dir);
        const auto tokenizer = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
            read_file(root / "tokenizer.json"), read_file(root / "tokenizer_config.json"),
            read_file(root / "generation_config.json")});
        const FrontendResources resources{.chat_template_jinja =
                                              read_file(root / "chat_template.jinja")};
        const auto text_only = make_frontend(resources, tokenizer);
        check_layout(text_only, *tokenizer);
        check_limits(text_only);
        check_images(make_frontend(resources, tokenizer, {.vision = true, .vision_max_tokens = 5}),
                     text_only);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
