#include "targets/inkling2/impl/frontend/tokenizer.h"

#include "targets/inkling2/impl/frontend/utf8.h"
#include "runtime/generation/output_stream.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace ninfer::targets::inkling2::frontend_internal {
namespace {

using Json = nlohmann::json;

// tokenizer.json pre_tokenizer[0].pattern.Regex: tiktoken's o200k_base split pattern.
constexpr std::string_view kSplitPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+"
    "[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

Json parse_json(std::string_view text, std::string_view label) {
    try {
        return Json::parse(text);
    } catch (const Json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + error.what());
    }
}

[[noreturn]] void unsupported(std::string_view what) {
    throw std::invalid_argument("unsupported Inkling tokenizer.json: " + std::string(what));
}

void require(bool condition, std::string_view what) {
    if (!condition) { unsupported(what); }
}

bool json_is(const Json& object, const char* key, const Json& expected) {
    return object.is_object() && object.contains(key) && object.at(key) == expected;
}

bool json_null_or_empty(const Json& object, const char* key) {
    if (!object.contains(key)) { return true; }
    const Json& value = object.at(key);
    return value.is_null() || (value.is_string() && value.get_ref<const std::string&>().empty());
}

// GPT-2's byte-level alphabet: printable Latin-1 bytes stand for themselves, the other 68 bytes
// for code points from U+0100 upward in byte order.
std::array<std::uint32_t, 256> byte_level_alphabet() {
    std::array<std::uint32_t, 256> alphabet{};
    std::uint32_t next = 256;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        alphabet[byte] = visible ? byte : next++;
    }
    return alphabet;
}

// The raw bytes a byte-level vocabulary string stands for.
std::string byte_level_to_bytes(std::string_view token) {
    static const auto reverse = [] {
        std::unordered_map<std::uint32_t, char> map;
        const auto alphabet = byte_level_alphabet();
        for (std::uint32_t byte = 0; byte < 256; ++byte) {
            map.emplace(alphabet[byte], static_cast<char>(static_cast<unsigned char>(byte)));
        }
        return map;
    }();
    std::vector<Codepoint> codepoints;
    decode_utf8(token, "tokenizer.json vocabulary", codepoints);
    std::string bytes;
    bytes.reserve(codepoints.size());
    for (const Codepoint& codepoint : codepoints) {
        const auto found = reverse.find(codepoint.value);
        if (found == reverse.end()) { unsupported("vocabulary entry outside the byte alphabet"); }
        bytes.push_back(found->second);
    }
    return bytes;
}

// Character classes of the split pattern, one table for every code point.
enum ClassBit : std::uint8_t {
    kUpperish = 1U << 0U, // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    kLowerish = 1U << 1U, // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    kLetter   = 1U << 2U, // \p{L}
    kNumber   = 1U << 3U, // \p{N}
    kSpace    = 1U << 4U, // \s: the White_Space property, as Oniguruma defines it
    kNewline  = 1U << 5U, // [\r\n]
};

bool is_white_space(std::uint32_t cp) noexcept {
    return (cp >= 0x09U && cp <= 0x0DU) || cp == 0x20U || cp == 0x85U || cp == 0xA0U ||
           cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) || cp == 0x2028U || cp == 0x2029U ||
           cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

const std::vector<std::uint8_t>& class_table() {
    static const std::vector<std::uint8_t> table = [] {
        std::vector<std::uint8_t> classes(0x110000U, 0);
        for (std::uint32_t cp = 0; cp < 0x110000U; ++cp) {
            std::uint8_t bits = 0;
            switch (utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
            case UTF8PROC_CATEGORY_LU:
            case UTF8PROC_CATEGORY_LT:
                bits = kUpperish | kLetter;
                break;
            case UTF8PROC_CATEGORY_LL:
                bits = kLowerish | kLetter;
                break;
            case UTF8PROC_CATEGORY_LM:
            case UTF8PROC_CATEGORY_LO:
                bits = kUpperish | kLowerish | kLetter;
                break;
            case UTF8PROC_CATEGORY_MN:
            case UTF8PROC_CATEGORY_MC:
            case UTF8PROC_CATEGORY_ME:
                bits = kUpperish | kLowerish;
                break;
            case UTF8PROC_CATEGORY_ND:
            case UTF8PROC_CATEGORY_NL:
            case UTF8PROC_CATEGORY_NO:
                bits = kNumber;
                break;
            default:
                break;
            }
            if (is_white_space(cp)) { bits |= kSpace; }
            if (cp == '\r' || cp == '\n') { bits |= kNewline; }
            classes[cp] = bits;
        }
        return classes;
    }();
    return table;
}

// The split pattern's alternatives, evaluated with the backtracking semantics of the regex
// engine HF uses: the first alternative that matches at a position wins, greedy quantifiers
// backtrack only as far as a later element requires.
class Splitter {
public:
    Splitter(const std::vector<Codepoint>& codepoints, std::size_t bytes)
        : cps_(codepoints), bytes_(bytes), table_(class_table()) {}

    // End (exclusive, in code points) of the match starting at `i`.
    [[nodiscard]] std::size_t match(std::size_t i) const {
        if (const std::size_t end = letters_lower(i); end != 0) { return end; }
        if (const std::size_t end = letters_upper(i); end != 0) { return end; }
        if (has(i, kNumber)) {
            std::size_t end = i + 1;
            while (end < i + 3 && has(end, kNumber)) { ++end; }
            return end;
        }
        if (const std::size_t end = punctuation(i); end != 0) { return end; }
        if (!has(i, kSpace)) { return i + 1; } // unreachable: every code point is classified
        std::size_t run          = i;
        std::size_t last_newline = 0;
        bool newline             = false;
        while (has(run, kSpace)) {
            if (has(run, kNewline)) {
                last_newline = run;
                newline      = true;
            }
            ++run;
        }
        if (newline) { return last_newline + 1; } // \s*[\r\n]+
        if (run == cps_.size()) { return run; }   // \s+(?!\S) at the end
        if (run - i >= 2) { return run - 1; }     // \s+(?!\S)
        return run;                               // \s+
    }

    [[nodiscard]] std::size_t byte_offset(std::size_t index) const noexcept {
        return index < cps_.size() ? cps_[index].offset : bytes_;
    }

private:
    [[nodiscard]] std::uint8_t bits(std::size_t i) const noexcept {
        return i < cps_.size() ? table_[cps_[i].value] : 0;
    }

    [[nodiscard]] bool has(std::size_t i, std::uint8_t bit) const noexcept {
        return (bits(i) & bit) != 0;
    }

    // [^\r\n\p{L}\p{N}]
    [[nodiscard]] bool prefix_class(std::size_t i) const noexcept {
        return i < cps_.size() && (bits(i) & (kNewline | kLetter | kNumber)) == 0;
    }

    // [^\s\p{L}\p{N}]
    [[nodiscard]] bool symbol_class(std::size_t i) const noexcept {
        return i < cps_.size() && (bits(i) & (kSpace | kLetter | kNumber)) == 0;
    }

    [[nodiscard]] std::size_t run(std::size_t i, std::uint8_t bit) const noexcept {
        std::size_t end = i;
        while (has(end, bit)) { ++end; }
        return end;
    }

    [[nodiscard]] bool letter_is(std::size_t i, char lower) const noexcept {
        if (i >= cps_.size()) { return false; }
        const std::uint32_t cp = cps_[i].value;
        if (cp == static_cast<std::uint32_t>(lower) ||
            cp == static_cast<std::uint32_t>(lower - 'a' + 'A')) {
            return true;
        }
        // Case-insensitive matching uses Unicode simple case folding: U+017F folds to 's'.
        return lower == 's' && cp == 0x017FU;
    }

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    [[nodiscard]] std::size_t contraction(std::size_t end) const noexcept {
        if (end >= cps_.size() || cps_[end].value != '\'') { return end; }
        constexpr std::string_view kSuffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (const std::string_view suffix : kSuffixes) {
            bool matched = true;
            for (std::size_t k = 0; k < suffix.size() && matched; ++k) {
                matched = letter_is(end + 1 + k, suffix[k]);
            }
            if (matched) { return end + 1 + suffix.size(); }
        }
        return end;
    }

    // [^\r\n\p{L}\p{N}]?[Upperish]*[Lowerish]+(contraction)?
    [[nodiscard]] std::size_t letters_lower(std::size_t i) const noexcept {
        for (const std::size_t prefix : {std::size_t{1}, std::size_t{0}}) {
            if (prefix == 1 && !prefix_class(i)) { continue; }
            const std::size_t start = i + prefix;
            const std::size_t upper = run(start, kUpperish);
            for (std::size_t split = upper + 1; split-- > start;) {
                if (has(split, kLowerish)) { return contraction(run(split, kLowerish)); }
            }
        }
        return 0;
    }

    // [^\r\n\p{L}\p{N}]?[Upperish]+[Lowerish]*(contraction)?
    [[nodiscard]] std::size_t letters_upper(std::size_t i) const noexcept {
        for (const std::size_t prefix : {std::size_t{1}, std::size_t{0}}) {
            if (prefix == 1 && !prefix_class(i)) { continue; }
            const std::size_t start = i + prefix;
            const std::size_t upper = run(start, kUpperish);
            if (upper > start) { return contraction(run(upper, kLowerish)); }
        }
        return 0;
    }

    // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
    [[nodiscard]] std::size_t punctuation(std::size_t i) const noexcept {
        std::size_t start = i;
        if (cps_[i].value == ' ' && symbol_class(i + 1)) {
            start = i + 1;
        } else if (!symbol_class(i)) {
            return 0;
        }
        std::size_t end = start;
        while (symbol_class(end)) { ++end; }
        while (end < cps_.size() &&
               (cps_[end].value == '\r' || cps_[end].value == '\n' || cps_[end].value == '/')) {
            ++end;
        }
        return end;
    }

    const std::vector<Codepoint>& cps_;
    std::size_t bytes_ = 0;
    const std::vector<std::uint8_t>& table_;
};

std::uint64_t pair_key(TokenId left, TokenId right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources) {
    const Json root       = parse_json(resources.tokenizer_json, "tokenizer.json");
    const Json config     = parse_json(resources.tokenizer_config_json, "tokenizer_config.json");
    const Json generation = parse_json(resources.generation_config_json, "generation_config.json");

    require(root.is_object() && root.contains("normalizer") && root.at("normalizer").is_null(),
            "a normalizer");
    const Json& pre = root.value("pre_tokenizer", Json());
    require(json_is(pre, "type", "Sequence") && pre.contains("pretokenizers") &&
                pre.at("pretokenizers").is_array() && pre.at("pretokenizers").size() == 2,
            "pre_tokenizer");
    const Json& split = pre.at("pretokenizers")[0];
    require(json_is(split, "type", "Split") && json_is(split, "behavior", "Isolated") &&
                json_is(split, "invert", false) && split.contains("pattern") &&
                json_is(split.at("pattern"), "Regex", std::string(kSplitPattern)),
            "split pre-tokenizer");
    const Json& level = pre.at("pretokenizers")[1];
    require(json_is(level, "type", "ByteLevel") && json_is(level, "add_prefix_space", false) &&
                json_is(level, "use_regex", false),
            "byte-level pre-tokenizer");
    require(json_is(root.value("decoder", Json()), "type", "ByteLevel"), "decoder");

    const Json& model = root.value("model", Json());
    require(json_is(model, "type", "BPE") && json_is(model, "ignore_merges", true) &&
                json_is(model, "byte_fallback", false) && json_is(model, "fuse_unk", false) &&
                model.contains("dropout") && model.at("dropout").is_null() &&
                model.contains("unk_token") && model.at("unk_token").is_null() &&
                json_null_or_empty(model, "continuing_subword_prefix") &&
                json_null_or_empty(model, "end_of_word_suffix"),
            "BPE model options");

    const Json& vocab = model.value("vocab", Json());
    require(vocab.is_object() && !vocab.empty(), "vocabulary");
    token_bytes_.resize(vocab.size());
    std::vector<bool> seen(vocab.size(), false);
    for (const auto& [token, id_value] : vocab.items()) {
        require(id_value.is_number_unsigned(), "vocabulary id");
        const auto id = id_value.get<std::uint64_t>();
        require(id < vocab.size() && !seen[id], "dense vocabulary ids");
        seen[id]          = true;
        std::string bytes = byte_level_to_bytes(token);
        require(bytes_to_id_.emplace(bytes, static_cast<TokenId>(id)).second,
                "two vocabulary entries with the same bytes");
        token_bytes_[id] = std::move(bytes);
    }
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const auto found = bytes_to_id_.find(std::string(1, static_cast<char>(byte)));
        require(found != bytes_to_id_.end(), "a byte missing from the vocabulary");
        byte_ids_[byte] = found->second;
    }

    const Json& merges = model.value("merges", Json());
    require(merges.is_array(), "merges");
    merges_.reserve(merges.size());
    std::int32_t rank = 0;
    for (const Json& merge : merges) {
        std::string left;
        std::string right;
        if (merge.is_array() && merge.size() == 2 && merge[0].is_string() && merge[1].is_string()) {
            left  = merge[0].get<std::string>();
            right = merge[1].get<std::string>();
        } else if (merge.is_string()) {
            const std::string& pair = merge.get_ref<const std::string&>();
            const std::size_t space = pair.find(' ');
            require(space != std::string::npos && pair.find(' ', space + 1) == std::string::npos,
                    "merge entry");
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            unsupported("merge entry");
        }
        const std::string left_bytes  = byte_level_to_bytes(left);
        const std::string right_bytes = byte_level_to_bytes(right);
        const auto left_id            = bytes_to_id_.find(left_bytes);
        const auto right_id           = bytes_to_id_.find(right_bytes);
        const auto merged             = bytes_to_id_.find(left_bytes + right_bytes);
        require(left_id != bytes_to_id_.end() && right_id != bytes_to_id_.end() &&
                    merged != bytes_to_id_.end(),
                "merge outside the vocabulary");
        // HF keeps the first rank of a repeated pair.
        merges_.emplace(pair_key(left_id->second, right_id->second),
                        Merge{.rank = rank, .merged = merged->second});
        ++rank;
    }

    first_added_      = static_cast<TokenId>(token_bytes_.size());
    const Json& added = root.value("added_tokens", Json());
    require(added.is_array(), "added_tokens");
    for (const Json& item : added) {
        require(item.is_object() && item.value("id", Json()).is_number_unsigned() &&
                    item.value("content", Json()).is_string() &&
                    json_is(item, "single_word", false) && json_is(item, "lstrip", false) &&
                    json_is(item, "rstrip", false) && json_is(item, "normalized", false) &&
                    item.value("special", Json()).is_boolean(),
                "added token options");
        const auto id = item.at("id").get<std::uint64_t>();
        require(id == first_added_ + added_.size(), "added token ids past the vocabulary");
        AddedToken token{.id      = static_cast<TokenId>(id),
                         .content = item.at("content").get<std::string>(),
                         .special = item.at("special").get<bool>()};
        // Every spelling byte must stand for itself in the byte alphabet, so the byte-level
        // decoder reproduces the spelling.
        require(!token.content.empty() && std::all_of(token.content.begin(), token.content.end(),
                                                      [](char c) { return c >= 33 && c <= 126; }),
                "added token spelling");
        require(added_by_content_.emplace(token.content, token.id).second, "duplicate added token");
        added_.push_back(std::move(token));
    }
    const Json& decoder = config.value("added_tokens_decoder", Json());
    require(decoder.is_object() && decoder.size() == added_.size(),
            "tokenizer_config.json added_tokens_decoder");
    for (const AddedToken& token : added_) {
        const std::string key = std::to_string(token.id);
        require(decoder.contains(key) && json_is(decoder.at(key), "content", token.content) &&
                    json_is(decoder.at(key), "special", token.special),
                "tokenizer_config.json added token " + key);
    }
    for (std::size_t index = 0; index < added_.size(); ++index) {
        added_by_length_.push_back(index);
        token_bytes_.push_back(added_[index].content);
    }
    std::stable_sort(added_by_length_.begin(), added_by_length_.end(),
                     [this](std::size_t lhs, std::size_t rhs) {
                         return added_[lhs].content.size() > added_[rhs].content.size();
                     });

    const Json& eos = generation.value("eos_token_id", Json());
    if (eos.is_number_unsigned()) {
        eos_.push_back(static_cast<TokenId>(eos.get<std::uint64_t>()));
    } else if (eos.is_array()) {
        for (const Json& item : eos) {
            if (!item.is_number_unsigned()) { break; }
            eos_.push_back(static_cast<TokenId>(item.get<std::uint64_t>()));
        }
        if (eos_.size() != eos.size()) { eos_.clear(); }
    }
    if (eos_.empty() ||
        !std::all_of(eos_.begin(), eos_.end(), [this](TokenId id) { return is_valid(id); })) {
        throw std::invalid_argument("generation_config.json eos_token_id must name vocabulary "
                                    "tokens");
    }
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, AddedTokens added) const {
    std::vector<TokenId> ids;
    encode_into(text, added, ids);
    return ids;
}

void Tokenizer::encode_into(std::string_view text, AddedTokens added,
                            std::vector<TokenId>& ids) const {
    if (added == AddedTokens::Literal) {
        encode_ordinary(text, ids);
        return;
    }
    // Leftmost-longest added-token matching. Every spelling begins with '<', so only those
    // positions are candidates.
    std::size_t segment = 0;
    std::size_t pos     = text.find('<');
    while (pos != std::string_view::npos) {
        const AddedToken* match = nullptr;
        for (const std::size_t index : added_by_length_) {
            const AddedToken& token = added_[index];
            if (text.substr(pos, token.content.size()) == token.content) {
                match = &token;
                break;
            }
        }
        if (match == nullptr) {
            pos = text.find('<', pos + 1);
            continue;
        }
        encode_ordinary(text.substr(segment, pos - segment), ids);
        ids.push_back(match->id);
        segment = pos + match->content.size();
        pos     = text.find('<', segment);
    }
    encode_ordinary(text.substr(segment), ids);
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<TokenId>& ids) const {
    if (text.empty()) { return; }
    std::vector<Codepoint> codepoints;
    decode_utf8(text, "Tokenizer::encode input", codepoints);
    const Splitter splitter(codepoints, text.size());
    for (std::size_t index = 0; index < codepoints.size();) {
        const std::size_t end   = splitter.match(index);
        const std::size_t begin = splitter.byte_offset(index);
        encode_word(text.substr(begin, splitter.byte_offset(end) - begin), ids);
        index = end;
    }
}

void Tokenizer::encode_word(std::string_view word, std::vector<TokenId>& ids) const {
    // ignore_merges: a word that is itself a vocabulary entry is that token.
    if (const auto whole = bytes_to_id_.find(std::string(word)); whole != bytes_to_id_.end()) {
        ids.push_back(whole->second);
        return;
    }
    // Byte-level BPE: repeatedly merge the lowest-ranked adjacent pair, leftmost first. The
    // heap holds candidate merges; one whose left symbol or partner changed is stale.
    const std::size_t count = word.size();
    std::vector<TokenId> symbol(count);
    std::vector<std::size_t> next(count);
    std::vector<std::size_t> prev(count);
    std::vector<bool> alive(count, true);
    for (std::size_t i = 0; i < count; ++i) {
        symbol[i] = byte_ids_[static_cast<unsigned char>(word[i])];
        next[i]   = i + 1;
        prev[i]   = i == 0 ? std::numeric_limits<std::size_t>::max() : i - 1;
    }
    using Candidate = std::tuple<std::int32_t, std::size_t, TokenId>; // rank, position, merged
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
    const auto offer = [&](std::size_t left) {
        if (left >= count || next[left] >= count) { return; }
        const auto found = merges_.find(pair_key(symbol[left], symbol[next[left]]));
        if (found != merges_.end()) {
            heap.emplace(found->second.rank, left, found->second.merged);
        }
    };
    for (std::size_t i = 0; i + 1 < count; ++i) { offer(i); }
    while (!heap.empty()) {
        const auto [rank, left, merged] = heap.top();
        heap.pop();
        if (!alive[left] || next[left] >= count) { continue; }
        const auto current = merges_.find(pair_key(symbol[left], symbol[next[left]]));
        if (current == merges_.end() || current->second.merged != merged) { continue; }
        const std::size_t right = next[left];
        symbol[left]            = merged;
        alive[right]            = false;
        next[left]              = next[right];
        if (next[right] < count) { prev[next[right]] = left; }
        if (prev[left] < count) { offer(prev[left]); }
        offer(left);
    }
    for (std::size_t i = 0; i < count; i = next[i]) { ids.push_back(symbol[i]); }
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special_tokens) const {
    std::string bytes;
    for (const TokenId id : ids) {
        if (skip_special_tokens && is_special(id)) { continue; }
        bytes.append(token_bytes(id));
    }
    std::string text;
    text.reserve(bytes.size());
    (void)runtime::generation::append_lossy_utf8(bytes, true, text);
    return text;
}

std::string_view Tokenizer::token_bytes(TokenId id) const {
    if (!is_valid(id)) {
        throw std::out_of_range("token id " + std::to_string(id) +
                                " is outside the Inkling vocabulary");
    }
    return token_bytes_[static_cast<std::size_t>(id)];
}

TokenId Tokenizer::token_id(std::string_view content) const {
    if (const auto added = added_by_content_.find(std::string(content));
        added != added_by_content_.end()) {
        return added->second;
    }
    throw std::out_of_range("Inkling tokenizer has no added token '" + std::string(content) + "'");
}

bool Tokenizer::is_added(TokenId id) const noexcept { return id >= first_added_ && is_valid(id); }

bool Tokenizer::is_special(TokenId id) const noexcept {
    return is_added(id) && added_[static_cast<std::size_t>(id - first_added_)].special;
}

bool Tokenizer::is_valid(TokenId id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < token_bytes_.size();
}

} // namespace ninfer::targets::inkling2::frontend_internal
