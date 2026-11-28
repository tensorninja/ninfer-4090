#include "runtime/embedding/embedding.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::runtime::embedding {
namespace {

void append_text(std::vector<TokenId>& tokens, const decision::TextEncoder& encode,
                 std::string_view text) {
    if (text.empty()) { return; }
    const std::vector<TokenId> ids = encode(decision::escape_decision_text(text));
    tokens.insert(tokens.end(), ids.begin(), ids.end());
}

void append_ids(std::vector<TokenId>& tokens, const std::vector<TokenId>& ids) {
    tokens.insert(tokens.end(), ids.begin(), ids.end());
}

std::size_t image_parts(const std::vector<ContentPart>& parts) noexcept {
    return static_cast<std::size_t>(std::ranges::count_if(
        parts, [](const ContentPart& part) { return part.kind == ContentPartKind::Image; }));
}

} // namespace

std::size_t count_images(const EmbeddingInput& input) noexcept {
    std::size_t count = 0;
    for (const EmbeddingItem& item : input.items) { count += image_parts(item.parts); }
    return count;
}

std::vector<TokenId> layout_state(const decision::TextEncoder& encode, const Framing& framing,
                                  std::string_view instruction) {
    std::vector<TokenId> tokens;
    if (!instruction.empty()) {
        append_ids(tokens, framing.system_open);
        append_text(tokens, encode, instruction);
        append_ids(tokens, framing.system_close);
    }
    append_ids(tokens, framing.user_open);
    if (tokens.size() > kMaxStateTokens) {
        throw DecisionInputError("instruction too long: " + std::to_string(tokens.size()) +
                                 " state tokens (limit " + std::to_string(kMaxStateTokens) + ")");
    }
    return tokens;
}

void layout_items(const decision::TextEncoder& encode, const decision::ImageEncoder& image,
                  const Framing& framing, const EmbeddingInput& input, std::size_t state_tokens,
                  decision::DecisionLayout& layout) {
    if (input.items.empty() || input.items.size() > kMaximumEmbeddingItems) {
        throw std::invalid_argument("an embedding request needs 1 to " +
                                    std::to_string(kMaximumEmbeddingItems) + " items");
    }
    std::vector<TokenId>& tokens = layout.branch_tokens;
    DecisionSummary& summary     = layout.summary;
    summary                      = {};
    summary.state_tokens         = static_cast<std::uint32_t>(state_tokens);
    summary.questions            = static_cast<std::uint32_t>(input.items.size());
    layout.branches.reserve(input.items.size());

    std::size_t image_index = 0;
    std::vector<bool> encoded;
    for (std::size_t index = 0; index < input.items.size(); ++index) {
        const EmbeddingItem& item = input.items[index];
        if (item.parts.empty()) {
            throw std::invalid_argument("embedding item " + std::to_string(index) +
                                        " has no content");
        }
        DecisionBranch branch;
        const std::size_t begin = tokens.size();
        branch.begin            = static_cast<std::uint32_t>(begin);
        std::string text;
        for (const ContentPart& part : item.parts) {
            if (part.kind == ContentPartKind::Text) {
                text += part.text;
                continue;
            }
            append_text(tokens, encode, text);
            text.clear();
            decision::BranchImage rendered = image(part, image_index++);
            if (rendered.count == 0 || rendered.first > rendered.tokens.size() ||
                rendered.count > rendered.tokens.size() - rendered.first) {
                throw std::logic_error("item image rows lie outside its tokens");
            }
            branch.images.push_back(DecisionBranchImage{
                .offset = static_cast<std::uint32_t>(tokens.size() + rendered.first - begin),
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
        append_text(tokens, encode, text);
        append_ids(tokens, framing.item_close);
        tokens.push_back(framing.pooling);
        const std::size_t length = tokens.size() - begin;
        if (length > kMaxItemTokens) {
            throw DecisionInputError("item " + std::to_string(index) +
                                     " too long: " + std::to_string(length) +
                                     " tokens (item limit " + std::to_string(kMaxItemTokens) + ")");
        }
        if (state_tokens + tokens.size() > kMaxInputTokens) {
            throw DecisionInputError("embedding request too long: more than " +
                                     std::to_string(kMaxInputTokens) + " input tokens");
        }
        branch.length          = static_cast<std::uint32_t>(length);
        summary.longest_branch = std::max(summary.longest_branch, branch.length);
        layout.branches.push_back(std::move(branch));
    }
    summary.branch_tokens = static_cast<std::uint32_t>(tokens.size());
}

EmbeddingSummary summarize(const decision::DecisionLayout& layout) noexcept {
    const DecisionSummary& summary = layout.summary;
    return EmbeddingSummary{.state_tokens          = summary.state_tokens,
                            .item_tokens           = summary.branch_tokens,
                            .longest_item          = summary.longest_branch,
                            .items                 = summary.questions,
                            .images                = summary.images,
                            .vision_tokens         = summary.vision_tokens,
                            .encoded_images        = summary.encoded_images,
                            .encoded_vision_tokens = summary.encoded_vision_tokens};
}

std::uint32_t resolve_dimensions(const LoraAdapterInfo& adapter, std::uint32_t requested) {
    if (adapter.kind != LoraAdapterKind::Embedding || adapter.matryoshka_dims.empty()) {
        throw std::logic_error("adapter '" + adapter.name + "' is not an embedding adapter");
    }
    if (requested == 0) { return adapter.embedding_dim; }
    const std::uint32_t smallest = adapter.matryoshka_dims.front();
    if (requested < smallest || requested > adapter.embedding_dim) {
        throw std::invalid_argument("dimensions must lie in [" + std::to_string(smallest) + ", " +
                                    std::to_string(adapter.embedding_dim) + "] for adapter '" +
                                    adapter.name + "'");
    }
    return requested;
}

std::vector<float> normalize(std::span<const float> head_output, std::uint32_t dimensions) {
    if (dimensions == 0 || dimensions > head_output.size()) {
        throw std::logic_error("embedding width exceeds the head output");
    }
    const std::span<const float> kept = head_output.first(dimensions);
    double squares                    = 0.0;
    for (const float value : kept) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("embedding head output is not finite");
        }
        const double wide = value;
        squares += wide * wide;
    }
    std::vector<float> out(dimensions, 0.0F);
    if (squares == 0.0) { return out; }
    const double norm = std::sqrt(squares);
    for (std::size_t index = 0; index < kept.size(); ++index) {
        out[index] = static_cast<float>(static_cast<double>(kept[index]) / norm);
    }
    return out;
}

} // namespace ninfer::runtime::embedding
