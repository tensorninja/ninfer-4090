#include "targets/qwen_vl/prompt.h"

#include "artifact/sha256.h"
#include "text/byte_level_bpe.h"

#include <algorithm>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ninfer::targets::qwen_vl {
namespace {

namespace mq = media::qwen_vl;

constexpr int kMerge                    = mq::kMergeSize;
constexpr std::string_view kImagePad    = "<|image_pad|>";
constexpr std::string_view kVideoPad    = "<|video_pad|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";

std::string repeat(std::string_view value, std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / value.size()) {
        throw std::invalid_argument("vision placeholder expansion is too large");
    }
    std::string out;
    out.reserve(static_cast<std::size_t>(count) * value.size());
    for (std::uint64_t i = 0; i < count; ++i) { out += value; }
    return out;
}

std::string timestamp_text(double timestamp) {
    std::ostringstream time;
    time << '<' << std::fixed << std::setprecision(1) << timestamp << " seconds>";
    return time.str();
}

void check_video_timestamps(const VisionItem& item) {
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.temporal)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
}

} // namespace

std::span<const std::int32_t> PromptData::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
        throw std::out_of_range("invalid prepared-prompt position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
}

std::string placeholder_text(const VisionItem& item) {
    const std::uint64_t frame_tokens = mq::merged_frame_tokens(item.grid);
    if (item.modality == PromptModality::Image) { return repeat(kImagePad, frame_tokens); }
    check_video_timestamps(item);
    std::string out;
    for (double timestamp : item.timestamps) {
        out += timestamp_text(timestamp);
        out += kVisionStart;
        out += repeat(kVideoPad, frame_tokens);
        out += kVisionEnd;
    }
    return out;
}

std::vector<TokenId> placeholder_ids(const VisionItem& item,
                                     const text::BytePairTokenizer& tokenizer) {
    const std::uint64_t frame_tokens = mq::merged_frame_tokens(item.grid);
    std::vector<TokenId> out;
    if (item.modality == PromptModality::Image) {
        out.assign(static_cast<std::size_t>(frame_tokens), kVisionTokenIds.image_pad);
        return out;
    }
    check_video_timestamps(item);
    for (double timestamp : item.timestamps) {
        const std::vector<int> time =
            tokenizer.encode(timestamp_text(timestamp), {.parse_added_tokens = false});
        out.insert(out.end(), time.begin(), time.end());
        out.push_back(kVisionTokenIds.vision_start);
        out.insert(out.end(), static_cast<std::size_t>(frame_tokens), kVisionTokenIds.video_pad);
        out.push_back(kVisionTokenIds.vision_end);
    }
    return out;
}

void append_media(PromptData& prompt, mq::PreparedMedia media,
                  std::span<const std::uint8_t> bytes) {
    if (media.patches.size() % mq::kPatchFeatures != 0) {
        throw std::logic_error("preprocessed patch buffer is not row aligned");
    }
    VisionItem item;
    item.modality             = media.modality;
    item.grid                 = media.grid;
    item.patch_begin          = prompt.patches.size() / mq::kPatchFeatures;
    item.patch_count          = media.patches.size() / mq::kPatchFeatures;
    item.content_digest       = artifact::sha256(bytes);
    item.preprocessing_digest = media.preprocessing_digest;
    item.timestamps           = std::move(media.timestamps);
    prompt.patches.insert(prompt.patches.end(), std::make_move_iterator(media.patches.begin()),
                          std::make_move_iterator(media.patches.end()));
    prompt.vision_items.push_back(std::move(item));
}

void assign_mrope(PromptData& output) {
    const std::size_t length = output.token_ids.size();
    output.positions.assign(length * 3, 0);
    auto set = [&](int axis, std::size_t index, std::int32_t value) {
        output.positions[static_cast<std::size_t>(axis) * length + index] = value;
    };
    std::size_t image_index = 0;
    std::size_t video_index = 0;
    int video_t             = 0;
    std::int32_t current    = 0;
    std::int32_t maximum    = 0;
    std::size_t begin       = 0;
    while (begin < length) {
        const std::uint8_t modality = output.token_types[begin];
        std::size_t end             = begin + 1;
        while (end < length && output.token_types[end] == modality) { ++end; }
        if (modality == 0) {
            for (std::size_t i = begin; i < end; ++i) {
                const std::int32_t position = current + static_cast<std::int32_t>(i - begin);
                for (int axis = 0; axis < 3; ++axis) { set(axis, i, position); }
                maximum = std::max(maximum, position);
            }
            current += static_cast<std::int32_t>(end - begin);
        } else {
            VisionItem* item = nullptr;
            int grid_t       = 1;
            if (modality == static_cast<std::uint8_t>(PromptModality::Image)) {
                while (image_index < output.vision_items.size() &&
                       output.vision_items[image_index].modality != PromptModality::Image) {
                    ++image_index;
                }
                if (image_index == output.vision_items.size()) {
                    throw std::invalid_argument("more image token runs than image inputs");
                }
                item = &output.vision_items[image_index++];
            } else if (modality == static_cast<std::uint8_t>(PromptModality::Video)) {
                while (video_index < output.vision_items.size() &&
                       output.vision_items[video_index].modality != PromptModality::Video) {
                    ++video_index;
                }
                if (video_index == output.vision_items.size()) {
                    throw std::invalid_argument("more video token runs than video temporal grids");
                }
                item = &output.vision_items[video_index];
                if (++video_t == item->grid.temporal) {
                    ++video_index;
                    video_t = 0;
                }
            } else {
                throw std::invalid_argument("invalid multimodal token type");
            }
            const int gh               = item->grid.height / kMerge;
            const int gw               = item->grid.width / kMerge;
            const std::size_t expected = static_cast<std::size_t>(grid_t) * gh * gw;
            if (end - begin != expected) {
                throw std::invalid_argument("vision placeholder run does not match media grid");
            }
            item->token_spans.push_back(TokenSpan{begin, end - begin});
            std::size_t index = begin;
            for (int t = 0; t < grid_t; ++t) {
                for (int y = 0; y < gh; ++y) {
                    for (int x = 0; x < gw; ++x, ++index) {
                        set(0, index, current + t);
                        set(1, index, current + y);
                        set(2, index, current + x);
                        maximum = std::max({maximum, current + t, current + y, current + x});
                    }
                }
            }
            current += std::max(gh, gw);
        }
        begin = end;
    }
    for (const VisionItem& item : output.vision_items) {
        const std::size_t expected =
            item.modality == PromptModality::Image ? 1 : item.grid.temporal;
        if (item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
}

void finish_prompt(PromptData& output, mq::PreprocessStats stats,
                   const mq::PreprocessOptions& options) {
    if (output.patches.size() / mq::kPatchFeatures != stats.raw_patches) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }
    output.token_types.resize(output.token_ids.size(), 0);
    for (std::size_t i = 0; i < output.token_ids.size(); ++i) {
        if (output.token_ids[i] == kVisionTokenIds.image_pad) {
            output.token_types[i] = static_cast<std::uint8_t>(PromptModality::Image);
        } else if (output.token_ids[i] == kVisionTokenIds.video_pad) {
            output.token_types[i] = static_cast<std::uint8_t>(PromptModality::Video);
        }
    }
    stats.prompt_tokens = output.token_ids.size();
    mq::enforce_budget(stats, options);
    stats.patch_bytes                                 = output.patches.size() * sizeof(float);
    static_cast<mq::PreprocessStats&>(output.prepare) = stats;
    assign_mrope(output);
}

void assign_text_positions(PromptData& prompt) {
    const std::size_t count = prompt.token_ids.size();
    prompt.token_types.assign(count, 0);
    prompt.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < count; ++index) {
            if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("prepared prompt position exceeds int32 range");
            }
            prompt.positions[axis * count + index] = static_cast<std::int32_t>(index);
        }
    }
    prompt.rope_delta = 0;
}

} // namespace ninfer::targets::qwen_vl
