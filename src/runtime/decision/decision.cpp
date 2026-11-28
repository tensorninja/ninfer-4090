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

std::optional<std::vector<const ContentPart*>>
user_state_parts(std::span<const DecisionItem> state) {
    static const ContentPart separator{.kind = ContentPartKind::Text, .text = "\n\n"};
    std::vector<const ContentPart*> parts;
    for (std::size_t i = 0; i < state.size(); ++i) {
        if (state[i].kind != DecisionItemKind::User) { return std::nullopt; }
        if (i != 0) { parts.push_back(&separator); }
        for (const ContentPart& part : state[i].parts) { parts.push_back(&part); }
    }
    return parts;
}

std::size_t count_images(const DecisionInput& input) noexcept {
    const auto images = [](const std::vector<ContentPart>& parts) {
        return static_cast<std::size_t>(std::ranges::count_if(
            parts, [](const ContentPart& part) { return part.kind == ContentPartKind::Image; }));
    };
    std::size_t count = 0;
    for (const DecisionItem& item : input.state) { count += images(item.parts); }
    for (const DecisionQuestion& question : input.questions) {
        count += images(question.instructions);
    }
    return count;
}

bool has_branch_images(const DecisionLayout& layout) noexcept {
    return std::ranges::any_of(layout.branches,
                               [](const DecisionBranch& branch) { return !branch.images.empty(); });
}

std::uint32_t append_branches(DecisionLayout& into, const DecisionLayout& from) {
    if (has_branch_images(into) || has_branch_images(from) ||
        into.summary.state_tokens != from.summary.state_tokens) {
        throw std::logic_error("only text branches after the same state can be appended");
    }
    const auto first  = static_cast<std::uint32_t>(into.branches.size());
    const auto offset = static_cast<std::uint32_t>(into.branch_tokens.size());
    into.branch_tokens.insert(into.branch_tokens.end(), from.branch_tokens.begin(),
                              from.branch_tokens.end());
    into.branches.reserve(into.branches.size() + from.branches.size());
    for (const DecisionBranch& branch : from.branches) {
        into.branches.push_back(branch);
        into.branches.back().begin += offset;
    }
    DecisionSummary& summary = into.summary;
    summary.branch_tokens += from.summary.branch_tokens;
    summary.longest_branch = std::max(summary.longest_branch, from.summary.longest_branch);
    summary.questions += from.summary.questions;
    summary.options += from.summary.options;
    return first;
}

void layout_decision_branches(const TextEncoder& encode, const ImageEncoder& image,
                              const Delimiters& delimiters, const DecisionInput& input,
                              std::size_t state_tokens, std::size_t state_images,
                              DecisionLayout& layout) {
    if (input.questions.empty()) {
        throw std::invalid_argument("a decision needs at least one question");
    }
    std::vector<TokenId>& tokens = layout.branch_tokens;
    const auto state             = checked_u32(state_tokens);

    DecisionSummary& summary      = layout.summary;
    summary.state_tokens          = state;
    summary.questions             = checked_u32(input.questions.size());
    summary.encoded_images        = summary.images;
    summary.encoded_vision_tokens = summary.vision_tokens;
    layout.branches.reserve(input.questions.size());

    const std::uint32_t row_budget = kMaxRowTokens - state;
    std::size_t image_index        = state_images;
    std::vector<bool> encoded;
    for (const DecisionQuestion& question : input.questions) {
        if (question.options.empty() || question.options.size() > kMaximumDecisionOptions) {
            throw std::invalid_argument("a decision question needs 1 to 255 options");
        }
        DecisionBranch branch;
        const std::size_t begin = tokens.size();
        branch.begin            = checked_u32(begin);
        tokens.push_back(delimiters.question);
        std::string instructions;
        for (const ContentPart& part : question.instructions) {
            if (part.kind == ContentPartKind::Text) {
                instructions += part.text;
                continue;
            }
            append_text(tokens, encode, instructions);
            instructions.clear();
            BranchImage rendered = image(part, image_index++);
            if (rendered.count == 0 || rendered.first > rendered.tokens.size() ||
                rendered.count > rendered.tokens.size() - rendered.first) {
                throw std::logic_error("question image rows lie outside its tokens");
            }
            branch.images.push_back(
                DecisionBranchImage{.offset = checked_u32(tokens.size() + rendered.first - begin),
                                    .count  = rendered.count,
                                    .item   = rendered.item});
            tokens.insert(tokens.end(), rendered.tokens.begin(), rendered.tokens.end());
            summary.images += 1;
            summary.vision_tokens += rendered.count;
            if (rendered.item >= encoded.size()) { encoded.resize(rendered.item + 1, false); }
            if (!encoded[rendered.item]) {
                encoded[rendered.item] = true;
                summary.encoded_images += 1;
                summary.encoded_vision_tokens += rendered.count;
            }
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
