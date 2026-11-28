#pragma once

#include "runtime/decision/decision.h"
#include "targets/qwen3_8/impl/frontend/chat_template.h"
#include "targets/qwen3_8/impl/frontend/tokenizer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8::frontend_internal {

enum class ProcessorErrorKind {
    BudgetExceeded,
};

class ProcessorError final : public std::runtime_error {
public:
    ProcessorError(ProcessorErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] ProcessorErrorKind kind() const noexcept { return kind_; }

private:
    ProcessorErrorKind kind_;
};

enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct VisionGrid {
    int t = 0;
    int h = 0;
    int w = 0;
};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct VisionItem {
    Modality modality = Modality::Image;
    VisionGrid grid;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    std::array<std::uint8_t, 32> content_digest{};
    std::array<std::uint8_t, 32> preprocessing_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

struct PreprocessStats {
    std::size_t media_items       = 0;
    std::uint64_t raw_patches     = 0;
    std::uint64_t vision_tokens   = 0;
    std::uint64_t attention_pairs = 0;
    std::size_t prompt_tokens     = 0;
    std::size_t patch_bytes       = 0;

    [[nodiscard]] std::string summary() const;
};

struct ProcessorOptions {
    std::uint64_t image_min_pixels         = 32ULL * 32ULL;
    std::uint64_t image_max_pixels         = 1024ULL * 1024ULL;
    std::uint64_t video_min_pixels         = 128ULL * 32ULL * 32ULL;
    std::uint64_t video_max_pixels         = 4ULL * 1024ULL * 1024ULL;
    std::size_t max_media_bytes            = 256ULL << 20;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL;
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    std::size_t max_media_items            = 16;
    std::uint64_t max_raw_patches          = 131'072;
    std::uint64_t max_vision_tokens        = 32'768;
    std::uint64_t max_attention_pairs      = 128ULL * 1024ULL * 1024ULL;
    std::size_t max_prompt_tokens          = 32'768;
    double video_fps                       = 2.0;
    int video_min_frames                   = 4;
    int video_max_frames                   = 768;
};

struct ProcessedInput {
    std::vector<int> input_ids;
    std::vector<std::uint8_t> token_types;
    // Axis-major [3, input_ids.size()] in temporal, height, width order.
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // Row-major [sum(raw_patches), 1536], in the exact merger-friendly order.
    std::vector<float> patches;
    std::vector<VisionItem> vision_items;
    std::optional<std::uint32_t> turn_rewrite_boundary;
    std::optional<std::uint32_t> user_turn_boundary;
    std::vector<PromptBoundary> boundaries;
    PreprocessStats stats;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;
};

struct EncodedChat {
    std::vector<int> input_ids;
    std::optional<std::uint32_t> turn_rewrite_boundary;
    std::optional<std::uint32_t> user_turn_boundary;
    // Strictly ascending token depths. Template-derived boundaries must be exact token prefixes;
    // an explicit one snaps back to the longest exact token prefix of its byte cut, and one that
    // collapses onto an earlier boundary is dropped.
    std::vector<PromptBoundary> boundaries;
};

void adjust_rendered_boundaries_for_replacement(RenderedChat& rendered, std::size_t position,
                                                std::size_t needle_size,
                                                std::size_t replacement_size);

EncodedChat encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered);

struct ProcessedDecisionState {
    ProcessedInput input;
    std::size_t discarded_state_tokens = 0;
    // See runtime::decision::DecisionPrompt::cache_breakpoints.
    std::vector<std::uint32_t> cache_breakpoints;
};

// The state row [state_token, state...]. A state of only user items is their escaped text and
// images; any other item renders the whole state as the chat template's decision transcript.
ProcessedDecisionState process_decision_state(const Tokenizer& tokenizer,
                                              const CompiledChatTemplate& chat_template,
                                              TokenId state_token, const DecisionInput& input,
                                              const ProcessorOptions& options);

// The question images of one decision, prepared like state images into one store of distinct
// images. An image that repeats an earlier question image (content digest and preprocessing
// profile) reuses its item. The Vision budgets continue from the state's charges and charge
// each distinct image once, a question image equal to a state image included.
class DecisionBranchImages {
public:
    DecisionBranchImages(const Tokenizer& tokenizer, const ProcessorOptions& options,
                         const ProcessedInput& state);

    // Renders [<|vision_start|>, <|image_pad|> x rows, <|vision_end|>]; media failures are
    // DecisionMediaError at `image_index`.
    [[nodiscard]] runtime::decision::BranchImage add(const DecisionPart& part,
                                                     std::size_t image_index);

    // The store prompt: the placeholder rows of every distinct image in item order, with their
    // patches, spans and budget statistics.
    [[nodiscard]] ProcessedInput finish() &&;

private:
    struct Source {
        std::array<std::uint8_t, 32> bytes_digest{};
        ImageDetail detail = ImageDetail::Auto;
        std::uint32_t item = 0;
    };

    const Tokenizer& tokenizer_;
    const ProcessorOptions& options_;
    std::vector<std::pair<std::array<std::uint8_t, 32>, std::array<std::uint8_t, 32>>> state_;
    PreprocessStats charged_;
    ProcessedInput store_;
    std::vector<Source> sources_;
};

// The axis-major [3, branch tokens] MRoPE positions of a decision's branch tape whose state
// ends at text position `origin` (state tokens plus the state's rope delta); `store` supplies
// each image's grid. Empty when no branch shows an image.
[[nodiscard]] std::vector<std::int32_t>
decision_branch_positions(const runtime::decision::DecisionLayout& layout,
                          const ProcessedInput& store, std::int32_t origin);

class Processor {
public:
    Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
              ProcessorOptions options = {});

    ProcessedInput process(const std::vector<ChatMessage>& messages,
                           ChatRenderOptions render_options = {}) const;

private:
    const Tokenizer& tokenizer_;
    const CompiledChatTemplate& chat_template_;
    ProcessorOptions options_;
};

} // namespace ninfer::targets::qwen3_8::frontend_internal
