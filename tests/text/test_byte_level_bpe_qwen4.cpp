// Exact ids of the byte-level BPE against the pinned Qwen4 reference tokenizer
// (`tokenization_qwen4.py` `tokenize_segment` over tiktoken), with and without added-token parsing.
// The fixture comes from tests/text/qwen4_tokenize_segment.py, which also checks that the tiktoken
// ranks equal the Qwen3.8 tokenizer.json vocab. The test therefore loads that vocab with the null
// normalizer a tiktoken vocabulary implies, and checks that Qwen3.8's own NFC normalizer still
// applies. Opt-in through NINFER_QWEN3_8_TOKENIZER_DIR.
#include "text/byte_level_bpe.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

std::string format_ids(const std::vector<int>& ids) {
    std::string out;
    for (const int id : ids) { out += (out.empty() ? "" : " ") + std::to_string(id); }
    return out;
}

} // namespace

int main() {
    const char* dir = std::getenv("NINFER_QWEN3_8_TOKENIZER_DIR");
    if (dir == nullptr) {
        std::cout << "skip: NINFER_QWEN3_8_TOKENIZER_DIR is not set\n";
        return 77;
    }
    const std::filesystem::path root(dir);
    const std::string tokenizer_json = read_file(root / "tokenizer.json");
    const std::string config_json    = read_file(root / "tokenizer_config.json");
    const std::string generation     = read_file(root / "generation_config.json");

    Json unnormalized               = Json::parse(tokenizer_json);
    unnormalized["normalizer"]      = nullptr;
    const std::string tiktoken_json = unnormalized.dump();

    const ninfer::text::BytePairTokenizer tiktoken_vocab(ninfer::text::TokenizerResources{
        .tokenizer_json         = tiktoken_json,
        .tokenizer_config_json  = config_json,
        .generation_config_json = generation,
    });
    const ninfer::text::BytePairTokenizer qwen3_8(ninfer::text::TokenizerResources{
        .tokenizer_json         = tokenizer_json,
        .tokenizer_config_json  = config_json,
        .generation_config_json = generation,
    });

    const Json fixture =
        Json::parse(read_file(std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "text" /
                              "fixtures" / "qwen4_tokenize_segment.json"));
    int failures              = 0;
    std::size_t nfc_differing = 0;
    for (const Json& item : fixture.at("cases")) {
        const std::string text = item.at("text").get<std::string>();
        for (const bool parse : {false, true}) {
            const auto expected = item.at(parse ? "special" : "plain").get<std::vector<int>>();
            const std::vector<int> ids = tiktoken_vocab.encode(text, {.parse_added_tokens = parse});
            if (ids != expected) {
                std::cerr << "mismatch (parse_added_tokens=" << parse << ") for " << Json(text)
                          << "\n  expected " << format_ids(expected) << "\n  got      "
                          << format_ids(ids) << '\n';
                ++failures;
            }
            if (tiktoken_vocab.decode(ids) != text) {
                std::cerr << "decode does not round-trip " << Json(text) << '\n';
                ++failures;
            }
        }
        if (qwen3_8.encode(text, {.parse_added_tokens = false}) !=
            item.at("plain").get<std::vector<int>>()) {
            ++nfc_differing;
        }
    }
    // The fixture's decomposed combining-mark cases encode differently once NFC composes them.
    if (nfc_differing == 0) {
        std::cerr << "Qwen3.8's NFC normalizer changed no fixture case\n";
        ++failures;
    }
    if (failures != 0) { return 1; }
    std::cout << fixture.at("cases").size() << " cases exact; NFC changes " << nfc_differing
              << "\nok\n";
    return 0;
}
