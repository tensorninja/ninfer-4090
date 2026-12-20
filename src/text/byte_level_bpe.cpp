#include "text/byte_level_bpe.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::text {
namespace {

using Json    = nlohmann::json;
namespace uni = unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

struct VocabMetadata {
    std::vector<std::string> id_to_bytes;
    std::vector<int> outside_byte_alphabet;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

constexpr bool visible_byte(int byte) {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
           (byte >= 174 && byte <= 255);
}

// Store the inverse vocabulary in its output representation. The JSON parser already validated
// UTF-8; every byte-level alphabet character has a one- or two-byte encoding. Added tokens are
// inserted later as literal bytes rather than passed through this alphabet.
bool decode_vocab_piece(std::string_view piece, std::string& bytes) {
    static constexpr auto decoder = [] {
        std::array<int, 512> table{};
        table.fill(-1);
        int next = 256;
        for (int b = 0; b < 256; ++b) { table[visible_byte(b) ? b : next++] = b; }
        return table;
    }();
    bytes.reserve(piece.size());
    for (std::size_t i = 0; i < piece.size();) {
        unsigned cp = static_cast<unsigned char>(piece[i++]);
        if (cp >= 128) {
            if (cp >= 0xc8) { return false; } // U+0200 or higher
            cp = ((cp & 7U) << 6) | (static_cast<unsigned char>(piece[i++]) & 63U);
        }
        const int byte = decoder[cp];
        if (byte < 0) { return false; }
        bytes.push_back(static_cast<char>(byte));
    }
    return true;
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_bytes.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!decode_vocab_piece(item.key(), metadata.id_to_bytes[static_cast<std::size_t>(id)])) {
            metadata.outside_byte_alphabet.push_back(id);
        }
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument(
            "BytePairTokenizer only supports added tokens with single_word=false, "
            "lstrip=false, rstrip=false, and normalized=false in " +
            std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label);
        const auto index = static_cast<std::size_t>(token.id);
        if (occupied_vocab_ids.contains(token.id)) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if (occupied_vocab_tokens.contains(token.content) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens) {
    // Transformers' tokenizers backend stores the complete added-token table in tokenizer.json.
    if (!root.contains("added_tokens_decoder") && root.value("backend", "") == "tokenizers") {
        return;
    }
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (occupied_vocab_ids.contains(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::string merge_pair_key(std::string_view left, std::string_view right) {
    std::string key;
    key.reserve(left.size() + 1 + right.size());
    key.append(left);
    key.push_back('\0');
    key.append(right);
    return key;
}

std::unordered_map<std::string, int> load_bpe_merge_ranks(const Json& model,
                                                          std::string_view label) {
    const Json& merges = require_array_field(model, "merges", label);
    std::unordered_map<std::string, int> ranks;
    ranks.reserve(merges.size());
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto [_, inserted] = ranks.emplace(merge_pair_key(left, right), rank++);
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return ranks;
}

std::unordered_map<unsigned char, std::string> build_byte_level_encoder() {
    std::unordered_map<unsigned char, std::string> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const std::uint32_t codepoint =
            visible_byte(byte) ? static_cast<std::uint32_t>(byte) : next++;
        encoder.emplace(static_cast<unsigned char>(byte),
                        uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint)));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

std::size_t span_end_offset(std::string_view text, const std::vector<uni::CodepointSpan>& spans,
                            std::size_t end) {
    if (end == spans.size()) { return text.size(); }
    return spans.at(end).offset;
}

bool uses_o200k(const Json& root) {
    constexpr std::string_view pattern =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
        R"(\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    const Json::json_pointer path("/pre_tokenizer/pretokenizers/0/pattern/Regex");
    return root.contains(path) && root.at(path) == pattern;
}

// The first two o200k alternatives are prefix? U* L+ and prefix? U+ L*. The two classes
// overlap on marks and uncased letters. If the greedy U* left no L, backtrack to the
// rightmost overlap before trying the second alternative.
std::size_t o200k_word_end(std::span<const uni::CodepointSpan> spans, std::size_t i) {
    const auto overlap = [](utf8proc_category_t category) {
        return category == UTF8PROC_CATEGORY_LM || category == UTF8PROC_CATEGORY_LO ||
               category == UTF8PROC_CATEGORY_MN || category == UTF8PROC_CATEGORY_MC ||
               category == UTF8PROC_CATEGORY_ME;
    };
    const auto upper = [overlap](int cp) {
        const auto category = utf8proc_category(cp);
        return category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LT ||
               overlap(category);
    };
    const auto lower = [overlap](int cp) {
        const auto category = utf8proc_category(cp);
        return category == UTF8PROC_CATEGORY_LL || overlap(category);
    };
    std::size_t start = i;
    if (is_non_newline_non_letter_non_number(spans[i].value) && i + 1 < spans.size() &&
        is_letter_or_mark(spans[i + 1].value)) {
        ++start;
    }
    std::size_t end = start;
    while (end < spans.size() && upper(spans[end].value)) { ++end; }
    const std::size_t pivot = end;
    while (end < spans.size() && lower(spans[end].value)) { ++end; }
    if (end != pivot) { return end; }
    while (end > i && !lower(spans[end - 1].value)) { --end; }
    return end > i ? end : pivot;
}

std::vector<std::string_view> split_words(std::string_view text, bool o200k) {
    const std::vector<uni::CodepointSpan> spans =
        uni::utf8_codepoints(text, "BytePairTokenizer::encode input");
    // Oniguruma's Unicode \s also includes NEXT LINE, a control rather than a separator.
    const auto whitespace = [o200k](int ch) {
        return uni::is_whitespace(ch) || (o200k && ch == 0x85);
    };
    const auto punctuation = [o200k, whitespace](int ch) {
        if (o200k) { return !whitespace(ch) && !uni::is_letter(ch) && !uni::is_number(ch); }
        return is_non_space_non_letter_mark_number(ch);
    };
    std::vector<std::string_view> words;
    for (std::size_t i = 0; i < spans.size();) {
        const std::size_t begin_offset = spans[i].offset;
        const std::int32_t cp          = spans[i].value;

        constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        if (!o200k && cp == '\'') {
            for (std::string_view suffix : suffixes) {
                if (ascii_ci_matches(text, begin_offset + 1, suffix)) {
                    std::size_t end = i + 1;
                    while (end < spans.size() &&
                           spans[end].offset < begin_offset + 1 + suffix.size()) {
                        ++end;
                    }
                    words.emplace_back(text.substr(begin_offset, span_end_offset(text, spans, end) -
                                                                     begin_offset));
                    i = end;
                    goto next_word;
                }
            }
        }

        if (is_letter_or_mark(cp) ||
            (is_non_newline_non_letter_non_number(cp) && i + 1 < spans.size() &&
             is_letter_or_mark(spans[i + 1].value))) {
            std::size_t end = i;
            if (o200k) {
                end = o200k_word_end(spans, i);
                if (end < spans.size() && spans[end].value == '\'') {
                    for (auto suffix : suffixes) {
                        // U+017F (long s) also matches the case-insensitive 's alternative.
                        if (ascii_ci_matches(text, spans[end].offset + 1, suffix) ||
                            (suffix == "s" && end + 1 < spans.size() &&
                             spans[end + 1].value == 0x17f)) {
                            end += 1 + suffix.size();
                            break;
                        }
                    }
                }
            } else {
                if (!is_letter_or_mark(spans[end].value)) { ++end; }
                while (end < spans.size() && is_letter_or_mark(spans[end].value)) { ++end; }
            }
            words.emplace_back(
                text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
            i = end;
            goto next_word;
        }

        if (uni::is_number(cp)) {
            std::size_t end = i + 1;
            while (o200k && end < spans.size() && end < i + 3 && uni::is_number(spans[end].value)) {
                ++end;
            }
            words.emplace_back(
                text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
            i = end;
            goto next_word;
        }

        if ((cp == ' ' && i + 1 < spans.size() && punctuation(spans[i + 1].value)) ||
            punctuation(cp)) {
            std::size_t end = i;
            if (spans[end].value == ' ') { ++end; }
            while (end < spans.size() && punctuation(spans[end].value)) { ++end; }
            while (end < spans.size() &&
                   (is_newline(spans[end].value) || (o200k && spans[end].value == '/'))) {
                ++end;
            }
            words.emplace_back(
                text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
            i = end;
            goto next_word;
        }

        if (whitespace(cp)) {
            std::size_t run_end      = i;
            std::size_t last_newline = std::string_view::npos;
            while (run_end < spans.size() && whitespace(spans[run_end].value)) {
                if (is_newline(spans[run_end].value)) { last_newline = run_end; }
                ++run_end;
            }
            if (last_newline != std::string_view::npos) {
                const std::size_t end = last_newline + 1;
                words.emplace_back(
                    text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
                i = end;
                goto next_word;
            }

            if (run_end == spans.size()) {
                words.emplace_back(text.substr(begin_offset));
                i = run_end;
                goto next_word;
            }

            if (run_end - i >= 2) {
                const std::size_t end = run_end - 1;
                words.emplace_back(
                    text.substr(begin_offset, span_end_offset(text, spans, end) - begin_offset));
                i = end;
                goto next_word;
            }

            words.emplace_back(
                text.substr(begin_offset, span_end_offset(text, spans, run_end) - begin_offset));
            i = run_end;
            goto next_word;
        }

        words.emplace_back(text.substr(begin_offset, spans[i].length));
        ++i;

    next_word:;
    }
    return words;
}

std::string byte_level_encode(std::string_view text) {
    static const std::unordered_map<unsigned char, std::string> byte_encoder =
        build_byte_level_encoder();
    std::string encoded;
    encoded.reserve(text.size());
    for (const unsigned char byte : text) { encoded += byte_encoder.at(byte); }
    return encoded;
}

std::vector<std::string> byte_level_symbols(std::string_view text) {
    const std::vector<uni::CodepointSpan> spans =
        uni::utf8_codepoints(text, "BytePairTokenizer::encode byte-level text");
    std::vector<std::string> symbols;
    symbols.reserve(spans.size());
    for (const uni::CodepointSpan& span : spans) {
        symbols.emplace_back(text.substr(span.offset, span.length));
    }
    return symbols;
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

void append_symbol_id(std::vector<int>& ids,
                      const std::unordered_map<std::string, int>& token_to_id,
                      std::string_view symbol) {
    const auto direct = token_to_id.find(std::string(symbol));
    if (direct != token_to_id.end()) {
        ids.push_back(direct->second);
        return;
    }

    const std::vector<std::string> bytes = byte_level_symbols(symbol);
    if (bytes.size() <= 1) {
        throw std::invalid_argument(
            "BytePairTokenizer::encode produced token outside vocabulary: " + std::string(symbol));
    }
    for (const std::string& byte_symbol : bytes) {
        const auto byte_id = token_to_id.find(byte_symbol);
        if (byte_id == token_to_id.end()) {
            throw std::invalid_argument(
                "BytePairTokenizer::encode produced byte symbol outside vocabulary: " +
                byte_symbol);
        }
        ids.push_back(byte_id->second);
    }
}

bool load_normalizer(const Json& root, std::string_view label) {
    const auto normalizer = root.find("normalizer");
    if (normalizer == root.end() || normalizer->is_null()) { return false; }
    if (normalizer->is_object() && normalizer->size() == 1 && normalizer->contains("type") &&
        normalizer->at("type") == "NFC") {
        return true;
    }
    throw std::invalid_argument(std::string(label) +
                                ".normalizer must be null or {\"type\": \"NFC\"}");
}

void append_bpe_ids(std::vector<int>& ids, std::string_view text, bool normalize_nfc, bool o200k,
                    bool has_bpe_merges, const std::unordered_map<std::string, int>& merge_ranks,
                    const std::unordered_map<std::string, int>& token_to_id) {
    if (text.empty()) { return; }
    if (!has_bpe_merges) {
        throw std::invalid_argument(
            "BytePairTokenizer::encode ordinary BPE text requires embedded merges.txt");
    }

    std::string composed;
    if (normalize_nfc) { composed = uni::normalize_nfc(text); }
    for (const std::string_view word : split_words(normalize_nfc ? composed : text, o200k)) {
        std::vector<std::string> symbols = byte_level_symbols(byte_level_encode(word));
        while (symbols.size() > 1) {
            int best_rank              = std::numeric_limits<int>::max();
            std::size_t best_pair_left = symbols.size();
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto rank = merge_ranks.find(merge_pair_key(symbols[i], symbols[i + 1]));
                if (rank != merge_ranks.end() && rank->second < best_rank) {
                    best_rank      = rank->second;
                    best_pair_left = i;
                }
            }
            if (best_pair_left == symbols.size()) { break; }
            symbols[best_pair_left] += symbols[best_pair_left + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pair_left + 1));
        }
        for (const std::string& symbol : symbols) { append_symbol_id(ids, token_to_id, symbol); }
    }
}

} // namespace

BytePairTokenizer::BytePairTokenizer(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    id_to_bytes_                 = std::move(vocab_metadata.id_to_bytes);
    vocab_token_to_id_           = std::move(vocab_metadata.token_to_id);
    added_tokens_                = load_added_tokens(root, tokenizer_label, id_to_bytes_,
                                                     vocab_metadata.occupied_ids, vocab_token_to_id_);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, id_to_bytes_,
                               vocab_metadata.occupied_ids, vocab_token_to_id_, added_tokens_);
    token_kinds_.resize(id_to_bytes_.size(), TokenKind::Hole);
    for (const int id : vocab_metadata.occupied_ids) {
        token_kinds_.at(static_cast<std::size_t>(id)) = TokenKind::Ordinary;
    }
    for (const int id : vocab_metadata.outside_byte_alphabet) {
        token_kinds_.at(static_cast<std::size_t>(id)) = TokenKind::OutsideByteAlphabet;
    }
    for (const AddedToken& token : added_tokens_) {
        token_kinds_.at(static_cast<std::size_t>(token.id)) =
            token.special ? TokenKind::Special : TokenKind::Ordinary;
    }
    normalize_nfc_          = load_normalizer(root, tokenizer_label);
    o200k_                  = uses_o200k(root);
    bpe_merge_ranks_        = load_bpe_merge_ranks(model, tokenizer_label);
    has_bpe_merges_         = true;
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

void BytePairTokenizer::encode_added_token_segments(
    std::string_view text, std::vector<int>& ids,
    std::vector<SegmentedEncoding::Segment>* segments) const {
    const auto emit = [&](std::size_t byte_begin, std::size_t byte_end, std::size_t token_begin) {
        if (segments != nullptr) {
            segments->push_back({.byte_begin  = byte_begin,
                                 .byte_end    = byte_end,
                                 .token_begin = token_begin,
                                 .token_end   = ids.size()});
        }
    };
    // The next occurrence of each added token at or past the scan position. An occurrence found
    // from an earlier position stays the next one until the scan passes it, and a token absent
    // from one suffix is absent from every later suffix, so each token is searched once per
    // occurrence rather than once per segment.
    std::vector<std::size_t> next_occurrence(added_tokens_.size(), std::string_view::npos);
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        if (!added_tokens_[index].content.empty()) {
            next_occurrence[index] = text.find(added_tokens_[index].content);
        }
    }
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t match_pos         = std::string_view::npos;
        const AddedToken* match_token = nullptr;
        for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
            std::size_t& found = next_occurrence[index];
            if (found != std::string_view::npos && found < pos) {
                found = text.find(added_tokens_[index].content, pos);
            }
            if (found == std::string_view::npos) { continue; }
            const AddedToken& token = added_tokens_[index];
            if (match_token == nullptr || found < match_pos) {
                match_pos   = found;
                match_token = &token;
            }
        }

        if (match_token == nullptr) {
            const std::size_t token_begin = ids.size();
            append_bpe_ids(ids, text.substr(pos), normalize_nfc_, o200k_, has_bpe_merges_,
                           bpe_merge_ranks_, vocab_token_to_id_);
            emit(pos, text.size(), token_begin);
            break;
        }
        if (match_pos > pos) {
            const std::size_t token_begin = ids.size();
            append_bpe_ids(ids, text.substr(pos, match_pos - pos), normalize_nfc_, o200k_,
                           has_bpe_merges_, bpe_merge_ranks_, vocab_token_to_id_);
            emit(pos, match_pos, token_begin);
        }

        const std::size_t token_begin = ids.size();
        ids.push_back(match_token->id);
        pos = match_pos + match_token->content.size();
        emit(match_pos, pos, token_begin);
    }
}

std::vector<int> BytePairTokenizer::encode(std::string_view text, EncodeOptions options) const {
    if (text.empty()) { return {}; }
    std::vector<int> ids;
    if (!options.parse_added_tokens) {
        append_bpe_ids(ids, text, normalize_nfc_, o200k_, has_bpe_merges_, bpe_merge_ranks_,
                       vocab_token_to_id_);
        return ids;
    }
    encode_added_token_segments(text, ids, nullptr);
    return ids;
}

SegmentedEncoding BytePairTokenizer::encode_segmented(std::string_view text) const {
    SegmentedEncoding encoding;
    encoding.tokenizer_ = this;
    encoding.text_      = text;
    encode_added_token_segments(text, encoding.ids_, &encoding.segments_);
    return encoding;
}

SegmentedEncoding::PrefixRelation SegmentedEncoding::prefix(std::size_t cut) const {
    if (cut > text_.size()) { throw std::out_of_range("prefix cut exceeds the encoded text"); }
    if (cut == 0) { return {.common_tokens = 0, .exact = true}; }
    // Segments partition the text in order; the cut belongs to the first one ending at or past it.
    const auto segment = std::lower_bound(
        segments_.begin(), segments_.end(), cut,
        [](const Segment& candidate, std::size_t value) { return candidate.byte_end < value; });
    if (segment == segments_.end()) {
        throw std::logic_error("segmented encoding does not cover the cut");
    }
    if (cut == segment->byte_end) { return {.common_tokens = segment->token_end, .exact = true}; }
    // Every earlier segment is shared, so encode(text[0, cut)) is their tokens followed by the
    // added-token parse of the partial segment, which is what a scan of the shorter text would
    // have produced from the same position.
    const std::vector<int> partial =
        tokenizer_->encode(text_.substr(segment->byte_begin, cut - segment->byte_begin));
    const auto divergence =
        std::mismatch(partial.begin(), partial.end(),
                      ids_.begin() + static_cast<std::ptrdiff_t>(segment->token_begin), ids_.end());
    const std::size_t common = static_cast<std::size_t>(divergence.first - partial.begin());
    return {.common_tokens = segment->token_begin + common, .exact = common == partial.size()};
}

std::string BytePairTokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    (void)uni::utf8_codepoints(text, "BytePairTokenizer::decode reconstructed output");
    return text;
}

std::string BytePairTokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    if (id < 0) {
        throw std::invalid_argument("BytePairTokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (!is_valid_token(id)) {
        throw std::out_of_range("BytePairTokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }

    const TokenKind kind = token_kinds_[index];
    if (skip_special_tokens && kind == TokenKind::Special) { return {}; }
    if (kind == TokenKind::OutsideByteAlphabet) {
        throw std::invalid_argument("BytePairTokenizer::decode token id " + std::to_string(id) +
                                    " contains a character outside the byte-level alphabet");
    }
    return id_to_bytes_[index];
}

int BytePairTokenizer::token_id(std::string_view content) const {
    for (const AddedToken& token : added_tokens_) {
        if (token.content == content) { return token.id; }
    }
    const auto found = vocab_token_to_id_.find(std::string(content));
    if (found != vocab_token_to_id_.end()) { return found->second; }
    throw std::out_of_range("tokenizer has no token '" + std::string(content) + "'");
}

bool BytePairTokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < token_kinds_.size() &&
           token_kinds_[static_cast<std::size_t>(id)] == TokenKind::Special;
}

bool BytePairTokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < token_kinds_.size() &&
           token_kinds_[static_cast<std::size_t>(id)] != TokenKind::Hole;
}

bool BytePairTokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return token_kinds_.size() == size && std::find(token_kinds_.begin(), token_kinds_.end(),
                                                    TokenKind::Hole) == token_kinds_.end();
}

} // namespace ninfer::text
