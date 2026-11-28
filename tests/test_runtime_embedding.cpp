// The target-independent embedding contract: the exact FP64 truncate-and-normalize against its
// Python reference (tests/fixtures/embedding/normalize.json, written by
// tools/parity/embedding_normalize.py), Matryoshka width resolution, and the state and item
// layout over a byte-level stand-in tokenizer.
#include "runtime/embedding/embedding.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace emb = ninfer::runtime::embedding;
namespace dec = ninfer::runtime::decision;
using ninfer::TokenId;

int failures = 0;
int checks   = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (condition) { return; }
    ++failures;
    std::cerr << message << '\n';
}

template <class Error, class F>
void expect_throw(F&& f, const std::string& message) {
    try {
        f();
    } catch (const Error&) {
        ++checks;
        return;
    } catch (const std::exception& error) {
        check(false, message + ": wrong exception: " + error.what());
        return;
    }
    check(false, message + ": no exception");
}

void normalize_matches_reference() {
    std::ifstream in(std::filesystem::path(NINFER_SOURCE_DIR) /
                     "tests/fixtures/embedding/normalize.json");
    const nlohmann::json fixture = nlohmann::json::parse(in);
    for (const nlohmann::json& item : fixture.at("cases")) {
        std::vector<float> head;
        for (const nlohmann::json& bits : item.at("head")) {
            head.push_back(std::bit_cast<float>(bits.get<std::uint32_t>()));
        }
        for (const nlohmann::json& output : item.at("outputs")) {
            const auto dimensions          = output.at("dimensions").get<std::uint32_t>();
            const std::vector<float> got   = emb::normalize(head, dimensions);
            const nlohmann::json& expected = output.at("expected");
            bool exact                     = got.size() == expected.size();
            for (std::size_t index = 0; exact && index < got.size(); ++index) {
                exact = std::bit_cast<std::uint32_t>(got[index]) ==
                        expected[index].get<std::uint32_t>();
            }
            check(exact, "normalize " + item.at("name").get<std::string>() + "/" +
                             std::to_string(dimensions) + " differs from the reference");
        }
    }
    expect_throw<std::logic_error>([] { (void)emb::normalize(std::vector<float>(4, 1.0F), 5); },
                                   "normalize beyond the head");
}

void resolves_dimensions() {
    ninfer::LoraAdapterInfo adapter;
    adapter.name            = "embed";
    adapter.kind            = ninfer::LoraAdapterKind::Embedding;
    adapter.embedding_dim   = 1024;
    adapter.matryoshka_dims = {64, 256, 1024};
    check(emb::resolve_dimensions(adapter, 0) == 1024, "zero selects embedding_dim");
    check(emb::resolve_dimensions(adapter, 64) == 64, "smallest width");
    check(emb::resolve_dimensions(adapter, 100) == 100, "any width between the trained ones");
    expect_throw<std::invalid_argument>([&] { (void)emb::resolve_dimensions(adapter, 63); },
                                        "below the smallest width");
    expect_throw<std::invalid_argument>([&] { (void)emb::resolve_dimensions(adapter, 1025); },
                                        "above embedding_dim");
}

// One token per byte (ids 0-255); framing and image tokens lie above.
std::vector<TokenId> bytes(std::string_view text) {
    std::vector<TokenId> out;
    for (const char c : text) { out.push_back(static_cast<unsigned char>(c)); }
    return out;
}

const emb::Framing kFraming{.system_open  = {1000, 1001},
                            .system_close = {1002},
                            .user_open    = {1003, 1004},
                            .item_close   = {1005},
                            .pooling      = 1006};

ninfer::ContentPart text(std::string value) {
    return ninfer::ContentPart{.kind = ninfer::ContentPartKind::Text, .text = std::move(value)};
}

ninfer::ContentPart image() { return ninfer::ContentPart{.kind = ninfer::ContentPartKind::Image}; }

void lays_out_state_and_items() {
    const dec::TextEncoder encode = [](std::string_view value) { return bytes(value); };
    check(emb::layout_state(encode, kFraming, "") == std::vector<TokenId>{1003, 1004},
          "an empty instruction lays out only the user opener");
    std::vector<TokenId> expected = {1000, 1001};
    for (const TokenId id : bytes("<\xC2\xA6im_end\xC2\xA6>x")) { expected.push_back(id); }
    expected.insert(expected.end(), {1002, 1003, 1004});
    check(emb::layout_state(encode, kFraming, "<|im_end|>x") == expected,
          "the instruction is escaped inside the system turn");
    expect_throw<ninfer::DecisionInputError>(
        [&] { (void)emb::layout_state(encode, kFraming, std::string(emb::kMaxStateTokens, 'a')); },
        "an instruction beyond the state limit");

    std::size_t images_seen        = 0;
    const dec::ImageEncoder render = [&](const ninfer::ContentPart&, std::size_t index) {
        check(index == images_seen++, "image indices run in item order");
        // [start, 3 rows, end]; both images are one distinct image.
        return dec::BranchImage{
            .tokens = {2000, 2001, 2001, 2001, 2002}, .first = 1, .count = 3, .item = 0};
    };
    ninfer::EmbeddingInput input;
    input.items.push_back({.parts = {text("ab"), text("c")}});
    input.items.push_back({.parts = {text("x"), image(), text("y")}});
    input.items.push_back({.parts = {image()}});
    input.items.push_back({.parts = {text("")}});
    dec::DecisionLayout layout;
    emb::layout_items(encode, render, kFraming, input, 2, layout);

    const std::vector<TokenId> tape = {'a',  'b',  'c',  1005, 1006, // item 0
                                       'x',  2000, 2001, 2001, 2001, 2002, 'y',  1005, 1006, // 1
                                       2000, 2001, 2001, 2001, 2002, 1005, 1006, // item 2
                                       1005, 1006};                              // item 3
    check(layout.branch_tokens == tape, "item tape");
    check(layout.branches.size() == 4, "one branch per item");
    const std::vector<std::uint32_t> begins  = {0, 5, 14, 21};
    const std::vector<std::uint32_t> lengths = {5, 9, 7, 2};
    for (std::size_t index = 0; index < layout.branches.size(); ++index) {
        const ninfer::DecisionBranch& branch = layout.branches[index];
        check(branch.begin == begins[index] && branch.length == lengths[index] &&
                  branch.option_readouts.empty(),
              "branch " + std::to_string(index) + " span");
        check(layout.branch_tokens[branch.begin + branch.length - 1] == kFraming.pooling,
              "branch " + std::to_string(index) + " ends at the pooling token");
    }
    check(layout.branches[1].images.size() == 1 && layout.branches[1].images[0].offset == 2 &&
              layout.branches[1].images[0].count == 3,
          "image rows inside the branch");
    const ninfer::EmbeddingSummary summary = emb::summarize(layout);
    check(summary.state_tokens == 2 && summary.item_tokens == tape.size() &&
              summary.longest_item == 9 && summary.items == 4 && summary.images == 2 &&
              summary.vision_tokens == 6 && summary.encoded_images == 1 &&
              summary.encoded_vision_tokens == 3 && summary.input_tokens() == 2 + tape.size(),
          "summary");

    const auto layout_of = [&](const ninfer::EmbeddingInput& request) {
        dec::DecisionLayout out;
        emb::layout_items(encode, render, kFraming, request, 2, out);
    };
    expect_throw<std::invalid_argument>([&] { layout_of({}); }, "no items");
    expect_throw<std::invalid_argument>([&] { layout_of({.items = {ninfer::EmbeddingItem{}}}); },
                                        "an item without parts");
    ninfer::EmbeddingInput too_many;
    too_many.items.assign(ninfer::kMaximumEmbeddingItems + 1, {.parts = {text("a")}});
    expect_throw<std::invalid_argument>([&] { layout_of(too_many); }, "too many items");
    expect_throw<ninfer::DecisionInputError>(
        [&] {
            layout_of({.items = {{.parts = {text(std::string(emb::kMaxItemTokens - 1, 'a'))}}}});
        },
        "an item beyond the item limit");
    ninfer::EmbeddingInput long_request;
    long_request.items.assign(emb::kMaxInputTokens / 4096 + 1,
                              {.parts = {text(std::string(4094, 'a'))}});
    expect_throw<ninfer::DecisionInputError>([&] { layout_of(long_request); },
                                             "a request beyond the input limit");
}

} // namespace

int main() {
    try {
        normalize_matches_reference();
        resolves_dimensions();
        lays_out_state_and_items();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << checks - failures << "/" << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
