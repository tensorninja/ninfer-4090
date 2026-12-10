#pragma once

// Decision images of every Qwen-VL family (runtime/decision/decision.h): a state image prepared
// with its request-wide index for DecisionMediaError, the distinct question images of one
// decision in one placeholder store, and the MRoPE positions of a branch tape that shows them.
// Families render their states and delimiters; this owns only the Qwen-VL image mechanics.

#include "media/decode/decode.h"
#include "media/qwen_vl/preprocess.h"
#include "runtime/decision/decision.h"
#include "targets/qwen_vl/prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen_vl {

// One state image part at request-wide image index `image_index`, decoded and resized for its
// detail profile. Video and unsupported details are DecisionMediaError, as are decode and budget
// failures.
[[nodiscard]] media::qwen_vl::PreparedMedia
prepare_decision_image(const ContentPart& part, std::size_t image_index,
                       const media::qwen_vl::PreprocessOptions& options,
                       const media::decode::Policy& policy, media::qwen_vl::PreprocessStats& stats);

// The question images of one decision, prepared like state images into one store of distinct
// images. An image that repeats an earlier question image (content digest and preprocessing
// profile) reuses its item. The Vision budgets continue from the state's charges and charge
// each distinct image once, a question image equal to a state image included.
class DecisionBranchImages {
public:
    DecisionBranchImages(const media::qwen_vl::PreprocessOptions& options, const PromptData& state);

    // Renders [<|vision_start|>, <|image_pad|> x rows, <|vision_end|>]; media failures are
    // DecisionMediaError at `image_index`.
    [[nodiscard]] runtime::decision::BranchImage add(const ContentPart& part,
                                                     std::size_t image_index);

    // The store prompt: the placeholder rows of every distinct image in item order, with their
    // patches, spans and budget statistics.
    [[nodiscard]] PromptData finish() &&;

private:
    struct Source {
        std::array<std::uint8_t, 32> bytes_digest{};
        ImageDetail detail = ImageDetail::Auto;
        std::uint32_t item = 0;
    };

    const media::qwen_vl::PreprocessOptions& options_;
    std::vector<std::pair<std::array<std::uint8_t, 32>, std::array<std::uint8_t, 32>>> state_;
    media::qwen_vl::PreprocessStats charged_;
    PromptData store_;
    std::vector<Source> sources_;
};

// The axis-major [3, branch tokens] MRoPE positions of a decision's branch tape whose state
// ends at text position `origin` (state tokens plus the state's rope delta); `store` supplies
// each image's grid. Empty when no branch shows an image.
[[nodiscard]] std::vector<std::int32_t>
decision_branch_positions(const runtime::decision::DecisionLayout& layout, const PromptData& store,
                          std::int32_t origin);

} // namespace ninfer::targets::qwen_vl
