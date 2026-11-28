#include "runtime/decision/decision.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::runtime::decision {
namespace {

constexpr std::string_view kBrokenBar = "\xC2\xA6";

bool is_word_byte(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

// Appends the escape of `text` to `escaped` and, when `matches` is given, the [begin, end) byte
// range in `text` of every rewritten `<|name|>`.
void escape_into(std::string_view text, std::string& escaped,
                 std::vector<std::pair<std::size_t, std::size_t>>* matches) {
    escaped.reserve(escaped.size() + text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        // Python re.sub(r"<\|([A-Za-z0-9_]+)\|>") scans left to right for non-overlapping matches;
        // the name class excludes '|', so a failed candidate never hides a later match.
        if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
            std::size_t end = pos + 2;
            while (end < text.size() && is_word_byte(text[end])) { ++end; }
            if (end > pos + 2 && end + 1 < text.size() && text[end] == '|' &&
                text[end + 1] == '>') {
                escaped.push_back('<');
                escaped.append(kBrokenBar);
                escaped.append(text.substr(pos + 2, end - pos - 2));
                escaped.append(kBrokenBar);
                escaped.push_back('>');
                if (matches != nullptr) { matches->emplace_back(pos, end + 2); }
                pos = end + 2;
                continue;
            }
        }
        escaped.push_back(text[pos]);
        ++pos;
    }
}

void append_text(std::vector<TokenId>& tokens, const TextEncoder& encode, std::string_view text) {
    const std::vector<TokenId> ids = encode(escape_decision_text(text));
    tokens.insert(tokens.end(), ids.begin(), ids.end());
}

std::uint32_t checked_u32(std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw DecisionInputError("decision exceeds 4294967295 tokens");
    }
    return static_cast<std::uint32_t>(value);
}

} // namespace

std::size_t admit_state(std::vector<TokenId>& tokens, DecisionStateOverflow overflow,
                        bool has_images) {
    if (tokens.size() <= kMaxStateTokens) { return 0; }
    if (has_images || overflow == DecisionStateOverflow::Reject) {
        throw DecisionStateTooLong(tokens.size(), kMaxStateTokens);
    }
    const auto discarded = tokens.size() - kMaxStateTokens;
    tokens.resize(kMaxStateTokens);
    return discarded;
}

std::uint64_t decision_context_tokens(const DecisionLayout& layout) noexcept {
    std::uint32_t longest = 0;
    for (const DecisionBranch& branch : layout.branches) {
        longest = std::max(longest, branch.length);
    }
    return static_cast<std::uint64_t>(layout.state_tokens()) + longest;
}

std::string escape_decision_text(std::string_view text) {
    std::string escaped;
    escape_into(text, escaped, nullptr);
    return escaped;
}

EscapedTexts escape_decision_texts(std::span<const std::string_view> texts) {
    std::string joined;
    for (const std::string_view text : texts) { joined += text; }
    std::vector<std::pair<std::size_t, std::size_t>> matches;
    EscapedTexts result;
    escape_into(joined, result.text, &matches);
    // Each rewrite lengthens the text by two bytes (two '|' become U+00A6).
    constexpr std::size_t kGrowth = 2 * kBrokenBar.size() - 2;
    result.ends.reserve(texts.size());
    std::size_t end   = 0;
    std::size_t match = 0;
    for (const std::string_view text : texts) {
        end += text.size();
        while (match < matches.size() && matches[match].second <= end) { ++match; }
        const bool inside = match < matches.size() && matches[match].first < end;
        result.ends.push_back((inside ? matches[match].first : end) + kGrowth * match);
    }
    return result;
}

Delimiters resolve_delimiters(const DelimiterNames& names, const TokenLookup& token_id) {
    return Delimiters{.state        = token_id(names[0]),
                      .question     = token_id(names[1]),
                      .option_open  = token_id(names[2]),
                      .option_close = token_id(names[3]),
                      .decide       = token_id(names[4])};
}

std::optional<std::vector<const DecisionPart*>>
user_state_parts(std::span<const DecisionItem> state) {
    static const DecisionPart separator{.kind = DecisionPartKind::Text, .text = "\n\n"};
    std::vector<const DecisionPart*> parts;
    for (std::size_t i = 0; i < state.size(); ++i) {
        if (state[i].kind != DecisionItemKind::User) { return std::nullopt; }
        if (i != 0) { parts.push_back(&separator); }
        for (const DecisionPart& part : state[i].parts) { parts.push_back(&part); }
    }
    return parts;
}

void layout_decision_branches(const TextEncoder& encode, const Delimiters& delimiters,
                              const DecisionInput& input, std::size_t state_tokens,
                              DecisionLayout& layout) {
    if (input.questions.empty()) {
        throw std::invalid_argument("a decision needs at least one question");
    }
    std::vector<TokenId>& tokens = layout.branch_tokens;
    const auto state             = checked_u32(state_tokens);

    DecisionSummary& summary = layout.summary;
    summary.state_tokens     = state;
    summary.questions        = checked_u32(input.questions.size());
    layout.branches.reserve(input.questions.size());

    const std::uint32_t row_budget = kMaxRowTokens - state;
    for (const DecisionQuestion& question : input.questions) {
        if (question.options.empty() || question.options.size() > kMaximumDecisionOptions) {
            throw std::invalid_argument("a decision question needs 1 to 255 options");
        }
        DecisionBranch branch;
        const std::size_t begin = tokens.size();
        branch.begin            = checked_u32(begin);
        tokens.push_back(delimiters.question);
        std::string instructions;
        for (const DecisionPart& part : question.instructions) {
            if (part.kind != DecisionPartKind::Text) {
                throw DecisionInputError("question images are not supported yet");
            }
            instructions += part.text;
        }
        append_text(tokens, encode, instructions);
        branch.option_readouts.reserve(question.options.size());
        for (const std::string& option : question.options) {
            tokens.push_back(delimiters.option_open);
            append_text(tokens, encode, option);
            tokens.push_back(delimiters.option_close);
            branch.option_readouts.push_back(checked_u32(tokens.size() - 1 - begin));
        }
        tokens.push_back(delimiters.decide);
        const std::size_t length = tokens.size() - begin;
        if (length > row_budget) {
            throw DecisionInputError("branch too long: " + std::to_string(length) +
                                     " tokens with a " + std::to_string(state) +
                                     "-token state (row limit " + std::to_string(kMaxRowTokens) +
                                     ")");
        }
        branch.length = static_cast<std::uint32_t>(length);
        summary.options += static_cast<std::uint32_t>(question.options.size());
        summary.longest_branch = std::max(summary.longest_branch, branch.length);
        layout.branches.push_back(std::move(branch));
    }
    summary.branch_tokens = checked_u32(tokens.size());
}

} // namespace ninfer::runtime::decision
