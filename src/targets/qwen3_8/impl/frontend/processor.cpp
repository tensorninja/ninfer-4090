#include "targets/qwen3_8/impl/frontend/processor.h"

#include "media/decode/decode.h"
#include "runtime/decision/decision.h"
#include "targets/qwen3_8/impl/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8::frontend_internal {

void adjust_rendered_boundaries_for_replacement(RenderedChat& rendered, std::size_t position,
                                                std::size_t needle_size,
                                                std::size_t replacement_size) {
    const auto adjust = [=](std::size_t& boundary) {
        const std::size_t end = position + needle_size;
        // A semantic frontier may surround a media item, but it cannot describe partial media.
        if (position < boundary && boundary < end) {
            throw std::logic_error("prompt boundary intersects a media placeholder");
        }
        if (end <= boundary) { boundary = boundary - needle_size + replacement_size; }
    };
    if (rendered.turn_rewrite_byte_offset) { adjust(*rendered.turn_rewrite_byte_offset); }
    if (rendered.user_turn_byte_offset) { adjust(*rendered.user_turn_byte_offset); }
    for (PromptBoundaryByteHint& hint : rendered.boundaries) { adjust(hint.byte_offset); }
}

namespace {

constexpr int kPatch                    = 16;
constexpr int kTemporal                 = 2;
constexpr int kMerge                    = 2;
constexpr int kFactor                   = kPatch * kMerge;
constexpr int kPatchFeatures            = 3 * kTemporal * kPatch * kPatch;
constexpr int kImageToken               = 248056;
constexpr int kVideoToken               = 248057;
constexpr std::string_view kImagePad    = "<|image_pad|>";
constexpr std::string_view kVideoPad    = "<|video_pad|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";

struct Size {
    int h = 0;
    int w = 0;
};

struct Prepared {
    VisionItem item;
    std::vector<float> patches;
};

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

Size smart_resize_image(int height, int width, std::uint64_t min_pixels, std::uint64_t max_pixels) {
    if (height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("invalid image resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio must be at most 200");
    }
    int h                    = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                    = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const std::uint64_t area = checked_mul(std::max(h, 0), std::max(w, 0), "image area");
    if (area > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

Size smart_resize_video(int frames, int height, int width, std::uint64_t min_pixels,
                        std::uint64_t max_pixels) {
    if (frames <= 0 || height < kFactor || width < kFactor || min_pixels == 0 ||
        max_pixels < min_pixels) {
        throw std::invalid_argument("invalid video resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio must be at most 200");
    }
    int h                      = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                      = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const int padded_frames    = ((frames + kTemporal - 1) / kTemporal) * kTemporal;
    const std::uint64_t volume = checked_mul(
        static_cast<std::uint64_t>(padded_frames),
        checked_mul(static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(w), "video area"),
        "video pixels");
    if (volume > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(frames) * height * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (volume < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w                 = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

media::decode::Image resize_bicubic(const media::decode::Image& input, Size size) {
    if (input.width == size.w && input.height == size.h) { return input; }
    const Coefficients horizontal = coefficients(input.width, size.w);
    const Coefficients vertical   = coefficients(input.height, size.h);
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(input.height) * size.w * 3);
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < size.w; ++x) {
            const int first = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last  = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                for (int i = first; i < last; ++i) {
                    const int source =
                        std::clamp(horizontal.starts[static_cast<std::size_t>(x)] + (i - first), 0,
                                   input.width - 1);
                    value +=
                        horizontal.weights[static_cast<std::size_t>(i)] *
                        input.rgb[(static_cast<std::size_t>(y) * input.width + source) * 3 + c];
                }
                temp[(static_cast<std::size_t>(y) * size.w + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value), 0, 255));
            }
        }
    }

    media::decode::Image out;
    out.width  = size.w;
    out.height = size.h;
    out.rgb.resize(static_cast<std::size_t>(size.h) * size.w * 3);
    for (int y = 0; y < size.h; ++y) {
        const int first = vertical.offsets[static_cast<std::size_t>(y)];
        const int last  = vertical.offsets[static_cast<std::size_t>(y + 1)];
        for (int x = 0; x < size.w; ++x) {
            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                for (int i = first; i < last; ++i) {
                    const int source =
                        std::clamp(vertical.starts[static_cast<std::size_t>(y)] + (i - first), 0,
                                   input.height - 1);
                    value += vertical.weights[static_cast<std::size_t>(i)] *
                             temp[(static_cast<std::size_t>(source) * size.w + x) * 3 + c];
                }
                out.rgb[(static_cast<std::size_t>(y) * size.w + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value), 0, 255));
            }
        }
    }
    return out;
}

float normalized(const media::decode::Image& image, int y, int x, int channel) {
    return static_cast<float>(
               image.rgb[(static_cast<std::size_t>(y) * image.width + x) * 3 + channel]) /
               127.5f -
           1.0f;
}

void append_patch(const std::vector<const media::decode::Image*>& frames, int grid_y, int grid_x,
                  std::vector<float>& out) {
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < kTemporal; ++temporal) {
            const media::decode::Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < kPatch; ++y) {
                for (int x = 0; x < kPatch; ++x) {
                    out.push_back(
                        normalized(frame, grid_y * kPatch + y, grid_x * kPatch + x, channel));
                }
            }
        }
    }
}

void add_budget(PreprocessStats& stats, const VisionItem& item);
void enforce_budget(const PreprocessStats& stats, const ProcessorOptions& options);

Sha256Digest preprocessing_digest(std::string_view transform,
                                  std::initializer_list<std::uint64_t> parameters) {
    std::string identity = "qwen3_8.rgb8.patch16.temporal2.merge2.normalize127_5.v1:";
    identity += transform;
    for (const std::uint64_t value : parameters) {
        identity.push_back(':');
        identity += std::to_string(value);
    }
    return sha256(identity);
}

media::decode::Image pad_image(const media::decode::Image& input, Size size) {
    media::decode::Image out;
    out.width  = size.w;
    out.height = size.h;
    out.rgb.resize(static_cast<std::size_t>(size.h) * size.w * 3);
    for (int y = 0; y < size.h; ++y) {
        for (int x = 0; x < size.w; ++x) {
            const std::size_t source =
                (static_cast<std::size_t>(std::min(y, input.height - 1)) * input.width +
                 std::min(x, input.width - 1)) *
                3;
            const std::size_t target = (static_cast<std::size_t>(y) * size.w + x) * 3;
            std::copy_n(input.rgb.begin() + source, 3, out.rgb.begin() + target);
        }
    }
    return out;
}

// The grid and preprocessing identity an image takes under `detail`, before any pixel work.
struct ImageProfile {
    Size size;
    bool original = false;
    VisionItem item;
};

ImageProfile image_profile(const media::decode::Image& image, ImageDetail detail,
                           const ProcessorOptions& options) {
    const bool original            = detail == ImageDetail::Original;
    const std::uint64_t min_pixels = original ? 0 : options.image_min_pixels;
    const std::uint64_t max_pixels =
        original ? 0
        : detail == ImageDetail::Low
            ? std::min<std::uint64_t>(options.image_max_pixels, 512ULL * 512ULL)
            : options.image_max_pixels;
    ImageProfile out;
    out.original      = original;
    out.size          = original ? Size{((image.height + kFactor - 1) / kFactor) * kFactor,
                               ((image.width + kFactor - 1) / kFactor) * kFactor}
                                 : smart_resize_image(image.height, image.width, min_pixels, max_pixels);
    out.item.modality = Modality::Image;
    out.item.grid     = {1, out.size.h / kPatch, out.size.w / kPatch};
    out.item.preprocessing_digest = preprocessing_digest(
        original ? "replicate_right_bottom" : "smartresize_bicubic_antialias",
        {min_pixels, max_pixels, static_cast<std::uint64_t>(image.height),
         static_cast<std::uint64_t>(image.width), static_cast<std::uint64_t>(out.size.h),
         static_cast<std::uint64_t>(out.size.w)});
    return out;
}

Prepared render_image(media::decode::Image image, const ImageProfile& profile) {
    const Size size = profile.size;
    const int gh    = size.h / kPatch;
    const int gw    = size.w / kPatch;
    Prepared out;
    out.item = profile.item;
    image    = profile.original ? pad_image(image, size) : resize_bicubic(image, size);
    out.patches.reserve(static_cast<std::size_t>(gh) * gw * kPatchFeatures);
    const std::vector<const media::decode::Image*> frames{&image, &image};
    for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
        for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
            for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                    append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                 out.patches);
                }
            }
        }
    }
    return out;
}

Prepared prepare_image(media::decode::Image image, ImageDetail detail,
                       const ProcessorOptions& options, PreprocessStats& stats) {
    const ImageProfile profile = image_profile(image, detail, options);
    add_budget(stats, profile.item);
    enforce_budget(stats, options);
    return render_image(std::move(image), profile);
}

Prepared prepare_video(const ChatPart& part, const ProcessorOptions& options,
                       const media::decode::Policy& policy, PreprocessStats& stats) {
    media::decode::Video video =
        media::decode::decode_video(part.media.bytes, policy, options.video_fps,
                                    options.video_min_frames, options.video_max_frames);
    const Size size =
        smart_resize_video(static_cast<int>(video.frames.size()), video.height, video.width,
                           options.video_min_pixels, options.video_max_pixels);
    const bool pad_temporal = video.frames.size() % kTemporal != 0;
    const int gt            = static_cast<int>((video.frames.size() + kTemporal - 1) / kTemporal);
    const int gh            = size.h / kPatch;
    const int gw            = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    out.item.preprocessing_digest = preprocessing_digest(
        "video_smartresize_bicubic_antialias_uniform",
        {options.video_min_pixels, options.video_max_pixels,
         std::bit_cast<std::uint64_t>(options.video_fps),
         static_cast<std::uint64_t>(options.video_min_frames),
         static_cast<std::uint64_t>(options.video_max_frames),
         static_cast<std::uint64_t>(video.height), static_cast<std::uint64_t>(video.width),
         static_cast<std::uint64_t>(size.h), static_cast<std::uint64_t>(size.w),
         static_cast<std::uint64_t>(video.frames.size())});
    add_budget(stats, out.item);
    enforce_budget(stats, options);
    for (media::decode::Image& frame : video.frames) { frame = resize_bicubic(frame, size); }
    if (pad_temporal) { video.frames.push_back(video.frames.back()); }
    out.item.timestamps.reserve(static_cast<std::size_t>(gt));
    std::vector<int> timestamp_indices = video.indices;
    if (timestamp_indices.size() % kTemporal != 0) {
        timestamp_indices.push_back(timestamp_indices.back());
    }
    for (int t = 0; t < gt; ++t) {
        out.item.timestamps.push_back(
            static_cast<double>(timestamp_indices[2 * t] + timestamp_indices[2 * t + 1]) /
            (2.0 * video.fps));
    }
    out.patches.reserve(static_cast<std::size_t>(gt) * gh * gw * kPatchFeatures);
    for (int t = 0; t < gt; ++t) {
        const std::vector<const media::decode::Image*> frames{
            &video.frames[static_cast<std::size_t>(2 * t)],
            &video.frames[static_cast<std::size_t>(2 * t + 1)]};
        for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
            for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
                for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                    for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                        append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                     out.patches);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<const ChatPart*> media_parts(const std::vector<ChatMessage>& messages) {
    std::vector<const ChatPart*> out;
    for (const ChatMessage& message : messages) {
        if (message.role == "system" || message.role == "developer") {
            if (message.has_media()) {
                throw std::invalid_argument("system message cannot contain images or videos");
            }
            continue;
        }
        if (message.role != "user" && message.role != "assistant" && message.role != "tool") {
            throw std::invalid_argument("unsupported chat role: " + message.role);
        }
        for (const ChatPart& part : message.parts) {
            if (part.kind != ChatPartKind::Text) { out.push_back(&part); }
        }
    }
    return out;
}

std::string repeat(std::string_view value, std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / value.size()) {
        throw std::invalid_argument("vision placeholder expansion is too large");
    }
    std::string out;
    out.reserve(static_cast<std::size_t>(count) * value.size());
    for (std::uint64_t i = 0; i < count; ++i) { out += value; }
    return out;
}

std::string placeholder(const VisionItem& item) {
    const std::uint64_t frame_tokens =
        static_cast<std::uint64_t>(item.grid.h / kMerge) * (item.grid.w / kMerge);
    if (item.modality == Modality::Image) { return repeat(kImagePad, frame_tokens); }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    std::string out;
    for (double timestamp : item.timestamps) {
        std::ostringstream time;
        time << '<' << std::fixed << std::setprecision(1) << timestamp << " seconds>";
        out += time.str();
        out += kVisionStart;
        out += repeat(kVideoPad, frame_tokens);
        out += kVisionEnd;
    }
    return out;
}

RenderedChat expand_placeholders(RenderedChat rendered, const std::vector<VisionItem>& items) {
    std::size_t search = 0;
    for (const VisionItem& item : items) {
        const std::string_view needle    = item.modality == Modality::Image ? kImagePad : kVideoPad;
        const std::size_t position       = rendered.text.find(needle, search);
        const std::string_view other     = item.modality == Modality::Image ? kVideoPad : kImagePad;
        const std::size_t other_position = rendered.text.find(other, search);
        if (position == std::string::npos ||
            (other_position != std::string::npos && other_position < position)) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        const std::string replacement = placeholder(item);
        adjust_rendered_boundaries_for_replacement(rendered, position, needle.size(),
                                                   replacement.size());
        rendered.text.replace(position, needle.size(), replacement);
        search = position + replacement.size();
    }
    if (rendered.text.find(kImagePad, search) != std::string::npos ||
        rendered.text.find(kVideoPad, search) != std::string::npos) {
        throw std::invalid_argument("rendered chat has unbound vision placeholders");
    }
    return rendered;
}

void add_budget(PreprocessStats& stats, const VisionItem& item) {
    const std::uint64_t spatial =
        checked_mul(static_cast<std::uint64_t>(item.grid.h), item.grid.w, "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(item.grid.t), spatial, "vision raw patches");
    stats.raw_patches += patches;
    stats.vision_tokens += patches / (kMerge * kMerge);
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(item.grid.t),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

void enforce_budget(const PreprocessStats& stats, const ProcessorOptions& options) {
    if (stats.media_items > options.max_media_items) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "media item count exceeds processor budget");
    }
    if (stats.raw_patches > options.max_raw_patches) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "vision raw patches exceed processor budget");
    }
    if (stats.vision_tokens > options.max_vision_tokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "vision tokens exceed processor budget");
    }
    if (stats.attention_pairs > options.max_attention_pairs) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "vision attention pairs exceed processor budget");
    }
    if (stats.prompt_tokens > options.max_prompt_tokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "prompt tokens exceed processor budget");
    }
}

void assign_positions(ProcessedInput& output) {
    const std::size_t length = output.input_ids.size();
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
            if (modality == static_cast<std::uint8_t>(Modality::Image)) {
                while (image_index < output.vision_items.size() &&
                       output.vision_items[image_index].modality != Modality::Image) {
                    ++image_index;
                }
                if (image_index == output.vision_items.size()) {
                    throw std::invalid_argument("more image token runs than image inputs");
                }
                item = &output.vision_items[image_index++];
            } else if (modality == static_cast<std::uint8_t>(Modality::Video)) {
                while (video_index < output.vision_items.size() &&
                       output.vision_items[video_index].modality != Modality::Video) {
                    ++video_index;
                }
                if (video_index == output.vision_items.size()) {
                    throw std::invalid_argument("more video token runs than video temporal grids");
                }
                item = &output.vision_items[video_index];
                if (++video_t == item->grid.t) {
                    ++video_index;
                    video_t = 0;
                }
            } else {
                throw std::invalid_argument("invalid multimodal token type");
            }
            const int gh               = item->grid.h / kMerge;
            const int gw               = item->grid.w / kMerge;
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
        const std::size_t expected = item.modality == Modality::Image ? 1 : item.grid.t;
        if (item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
}

void validate_special_token(const Tokenizer& tokenizer, std::string_view text, int expected) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1 || ids.front() != expected) {
        throw std::invalid_argument(
            "Qwen3.8 tokenizer vision token IDs do not match model contract");
    }
}

media::decode::Policy decode_policy(const ProcessorOptions& options) {
    return {.max_bytes                  = options.max_media_bytes,
            .max_decoded_pixels         = options.max_decoded_pixels,
            .max_decoded_video_pixels   = options.max_decoded_video_pixels,
            .max_video_source_frames    = options.max_video_source_frames,
            .max_video_duration_seconds = options.max_video_duration_seconds};
}

void append_media(ProcessedInput& output, Prepared media, std::span<const std::uint8_t> bytes) {
    media.item.content_digest = sha256(bytes);
    if (media.patches.size() % kPatchFeatures != 0) {
        throw std::logic_error("preprocessed patch buffer is not row aligned");
    }
    media.item.patch_begin = output.patches.size() / kPatchFeatures;
    media.item.patch_count = media.patches.size() / kPatchFeatures;
    output.patches.insert(output.patches.end(), std::make_move_iterator(media.patches.begin()),
                          std::make_move_iterator(media.patches.end()));
    output.vision_items.push_back(std::move(media.item));
}

void finish_processed(ProcessedInput& output, PreprocessStats stats,
                      const ProcessorOptions& options) {
    if (output.patches.size() / kPatchFeatures != stats.raw_patches) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }
    output.token_types.resize(output.input_ids.size(), 0);
    for (std::size_t i = 0; i < output.input_ids.size(); ++i) {
        if (output.input_ids[i] == kImageToken) {
            output.token_types[i] = static_cast<std::uint8_t>(Modality::Image);
        } else if (output.input_ids[i] == kVideoToken) {
            output.token_types[i] = static_cast<std::uint8_t>(Modality::Video);
        }
    }
    stats.prompt_tokens = output.input_ids.size();
    enforce_budget(stats, options);
    stats.patch_bytes = output.patches.size() * sizeof(float);
    output.stats      = stats;
    assign_positions(output);
}

} // namespace

std::string PreprocessStats::summary() const {
    std::ostringstream out;
    out << "media=" << media_items << " patches=" << raw_patches
        << " vision_tokens=" << vision_tokens << " attention_pairs=" << attention_pairs
        << " prompt_tokens=" << prompt_tokens << " patch_bytes=" << patch_bytes;
    return out.str();
}

std::span<const std::int32_t> ProcessedInput::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != input_ids.size() * 3) {
        throw std::out_of_range("invalid processed position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * input_ids.size(), input_ids.size());
}

EncodedChat encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered) {
    EncodedChat encoded;
    SegmentedEncoding encoding      = tokenizer.encode_segmented(rendered.text);
    const std::size_t prompt_tokens = encoding.ids().size();
    const auto encode_boundary = [&](std::size_t byte_offset, bool allow_full_prompt,
                                     std::string_view name) {
        if (byte_offset > rendered.text.size()) {
            throw std::logic_error(std::string(name) + " byte offset exceeds rendered chat");
        }
        // Tokenizers can merge across a byte cut. Relating the prefix's own encoding to the
        // complete encoding is what makes a byte frontier safe as model-state identity.
        SegmentedEncoding::PrefixRelation prefix;
        try {
            prefix = encoding.prefix(byte_offset);
        } catch (const std::invalid_argument&) {
            throw std::logic_error(std::string(name) + " cannot be tokenized independently");
        }
        if (!prefix.exact || prefix.common_tokens == 0 ||
            (!allow_full_prompt && prefix.common_tokens >= prompt_tokens)) {
            throw std::logic_error(std::string(name) + " is not an exact token prefix");
        }
        if (prefix.common_tokens > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error(std::string(name) + " token boundary exceeds uint32");
        }
        return static_cast<std::uint32_t>(prefix.common_tokens);
    };
    // A client byte cut has no token-alignment guarantee. The longest common prefix of its own
    // encoding with the complete encoding is the deepest exact token prefix at or before the
    // cut, which is what the boundary snaps back to.
    const auto snap_boundary = [&](std::size_t byte_offset) -> std::uint32_t {
        if (byte_offset > rendered.text.size()) {
            throw std::logic_error("explicit boundary byte offset exceeds rendered chat");
        }
        std::size_t common = 0;
        try {
            common = encoding.prefix(byte_offset).common_tokens;
        } catch (const std::invalid_argument&) { return 0; }
        if (common > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("explicit token boundary exceeds uint32");
        }
        return static_cast<std::uint32_t>(common);
    };
    if (rendered.turn_rewrite_byte_offset) {
        encoded.turn_rewrite_boundary =
            encode_boundary(*rendered.turn_rewrite_byte_offset, false, "turn rewrite prefix");
    }
    if (rendered.user_turn_byte_offset && *rendered.user_turn_byte_offset > 0) {
        encoded.user_turn_boundary =
            encode_boundary(*rendered.user_turn_byte_offset, false, "user turn prefix");
    }
    encoded.boundaries.reserve(rendered.boundaries.size());
    for (const PromptBoundaryByteHint& hint : rendered.boundaries) {
        // Do not derive one boundary from another: every template byte cut must independently
        // satisfy tokenizer prefix stability.
        const bool explicit_cut    = hint.kind == PromptBoundaryKind::Explicit;
        const std::uint32_t depth = explicit_cut
                                        ? snap_boundary(hint.byte_offset)
                                        : encode_boundary(hint.byte_offset, true, "prompt boundary");
        if (depth == 0) { continue; }
        if (!encoded.boundaries.empty()) {
            PromptBoundary& last = encoded.boundaries.back();
            if (depth < last.depth) {
                if (explicit_cut) { continue; }
                throw std::logic_error("prompt boundaries are not ordered");
            }
            if (depth == last.depth) {
                last.publish = last.publish || hint.publish;
                if (last.kind == PromptBoundaryKind::TurnOpener && explicit_cut) {
                    last.kind = PromptBoundaryKind::Explicit;
                }
                continue;
            }
        }
        encoded.boundaries.push_back({.depth = depth, .kind = hint.kind, .publish = hint.publish});
    }
    encoded.input_ids = encoding.release_ids();
    return encoded;
}

Processor::Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
                     ProcessorOptions options)
    : tokenizer_(tokenizer), chat_template_(chat_template), options_(std::move(options)) {
    if (options_.max_media_items == 0 || options_.max_prompt_tokens == 0 ||
        options_.max_media_bytes == 0 || options_.max_decoded_pixels == 0 ||
        options_.max_decoded_video_pixels == 0 || options_.image_min_pixels == 0 ||
        options_.image_max_pixels < options_.image_min_pixels || options_.video_min_pixels == 0 ||
        options_.video_max_pixels < options_.video_min_pixels || !(options_.video_fps > 0.0) ||
        options_.video_min_frames <= 0 || options_.video_max_frames < options_.video_min_frames ||
        options_.max_video_source_frames < options_.video_max_frames ||
        !(options_.max_video_duration_seconds > 0.0)) {
        throw std::invalid_argument("processor budgets must be positive");
    }
    validate_special_token(tokenizer_, kImagePad, kImageToken);
    validate_special_token(tokenizer_, kVideoPad, kVideoToken);
}

ProcessedInput Processor::process(const std::vector<ChatMessage>& messages,
                                  ChatRenderOptions render_options) const {
    const std::vector<const ChatPart*> parts = media_parts(messages);
    if (parts.size() > options_.max_media_items) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "media item count exceeds processor budget");
    }
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options));
    const media::decode::Policy policy = decode_policy(options_);
    ProcessedInput output;
    output.vision_items.reserve(parts.size());
    PreprocessStats stats;
    stats.media_items = parts.size();
    for (const ChatPart* part : parts) {
        Prepared media;
        try {
            media = part->kind == ChatPartKind::Image
                        ? prepare_image(media::decode::decode_image(part->media.bytes, policy),
                                        ImageDetail::High, options_, stats)
                        : prepare_video(*part, options_, policy, stats);
        } catch (const media::decode::Error& error) {
            if (error.kind() == media::decode::ErrorKind::BudgetExceeded) {
                throw ProcessorError(ProcessorErrorKind::BudgetExceeded, error.what());
            }
            throw;
        }
        append_media(output, std::move(media), part->media.bytes);
    }

    rendered                     = expand_placeholders(std::move(rendered), output.vision_items);
    EncodedChat encoded          = encode_rendered_chat(tokenizer_, rendered);
    output.input_ids             = std::move(encoded.input_ids);
    output.turn_rewrite_boundary = encoded.turn_rewrite_boundary;
    output.user_turn_boundary    = encoded.user_turn_boundary;
    output.boundaries            = std::move(encoded.boundaries);
    finish_processed(output, stats, options_);
    return output;
}

namespace {

// A state of only user items: each run of adjacent text escaped as one string, and each image as
// the chat template's single-pad placeholder, with an Explicit hint after every marked part.
RenderedChat render_user_state(std::span<const DecisionPart* const> parts) {
    RenderedChat rendered;
    std::vector<std::string_view> run;
    std::vector<bool> run_marks;
    const auto mark = [&](std::size_t byte_offset) {
        rendered.boundaries.push_back(
            {.kind = PromptBoundaryKind::Explicit, .byte_offset = byte_offset, .publish = true});
    };
    const auto flush_run = [&] {
        const runtime::decision::EscapedTexts escaped =
            runtime::decision::escape_decision_texts(run);
        for (std::size_t i = 0; i < run.size(); ++i) {
            if (run_marks[i]) { mark(rendered.text.size() + escaped.ends[i]); }
        }
        rendered.text += escaped.text;
        run.clear();
        run_marks.clear();
    };
    for (const DecisionPart* part : parts) {
        if (part->kind == DecisionPartKind::Text) {
            run.push_back(part->text);
            run_marks.push_back(part->cache_breakpoint);
            continue;
        }
        flush_run();
        rendered.text += kVisionStart;
        rendered.text += kImagePad;
        rendered.text += kVisionEnd;
        if (part->cache_breakpoint) { mark(rendered.text.size()); }
    }
    flush_run();
    return rendered;
}

// The template messages of a state holding a non-user item. Calls join the assistant turn they
// follow, or open one with no content; outputs are tool turns. A custom call's arguments are
// {"input": its input}.
std::vector<ChatMessage> transcript_messages(std::span<const DecisionItem> state) {
    std::vector<ChatMessage> messages;
    messages.reserve(state.size());
    bool calls_attach = false;
    for (const DecisionItem& item : state) {
        if (item.kind == DecisionItemKind::FunctionCall ||
            item.kind == DecisionItemKind::CustomToolCall) {
            if (!calls_attach) { messages.push_back({.role = "assistant"}); }
            calls_attach = true;
            std::string arguments =
                item.kind == DecisionItemKind::FunctionCall
                    ? item.arguments
                    : nlohmann::ordered_json::object({{"input", item.arguments}})
                          .dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
            messages.back().tool_calls.push_back(
                {.id = item.call_id, .name = item.name, .arguments_json = std::move(arguments)});
            continue;
        }
        ChatMessage& message = messages.emplace_back();
        switch (item.kind) {
        case DecisionItemKind::User:
            message.role = "user";
            break;
        case DecisionItemKind::Developer:
            message.role = "system";
            break;
        case DecisionItemKind::Assistant:
            message.role = "assistant";
            break;
        default:
            message.role         = "tool";
            message.tool_call_id = item.call_id;
            break;
        }
        message.parts.reserve(item.parts.size());
        for (const DecisionPart& part : item.parts) {
            ChatPart& target        = message.parts.emplace_back(part.kind == DecisionPartKind::Text
                                                                     ? ChatPart::text_part(part.text)
                                                                     : ChatPart::image({}));
            target.cache_breakpoint = part.cache_breakpoint;
        }
        calls_attach = item.kind == DecisionItemKind::Assistant;
    }
    return messages;
}

Prepared prepare_decision_image(const DecisionPart& part, std::size_t image_index,
                                const ProcessorOptions& options,
                                const media::decode::Policy& policy, PreprocessStats& stats) {
    if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia,
                                 "decision state supports images, not video");
    }
    switch (part.detail) {
    case ImageDetail::Auto:
    case ImageDetail::Low:
    case ImageDetail::High:
    case ImageDetail::Original:
        break;
    default:
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia,
                                 "unsupported decision image detail");
    }
    media::decode::Image decoded;
    try {
        decoded = media::decode::decode_image(part.image.bytes, policy);
    } catch (const media::decode::Error& error) {
        if (error.kind() == media::decode::ErrorKind::BudgetExceeded) {
            throw DecisionMediaError(image_index, DecisionMediaErrorKind::BudgetExceeded,
                                     error.what());
        }
        throw;
    } catch (const std::invalid_argument& error) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia, error.what());
    } catch (const std::runtime_error& error) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
    try {
        return prepare_image(std::move(decoded), part.detail, options, stats);
    } catch (const ProcessorError& error) {
        if (error.kind() == ProcessorErrorKind::BudgetExceeded) {
            throw DecisionMediaError(image_index, DecisionMediaErrorKind::BudgetExceeded,
                                     error.what());
        }
        throw;
    } catch (const std::invalid_argument& error) {
        throw DecisionMediaError(image_index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
}

} // namespace

ProcessedDecisionState process_decision_state(const Tokenizer& tokenizer,
                                              const CompiledChatTemplate& chat_template,
                                              TokenId state_token, const DecisionInput& input,
                                              const ProcessorOptions& options) {
    ProcessedDecisionState result;
    ProcessedInput& output = result.input;
    std::vector<const DecisionPart*> images;
    for (const DecisionItem& item : input.state) {
        for (const DecisionPart& part : item.parts) {
            if (part.kind == DecisionPartKind::Image) { images.push_back(&part); }
        }
    }
    PreprocessStats stats;
    stats.media_items = images.size();
    enforce_budget(stats, options);
    if (!images.empty()) { validate_special_token(tokenizer, kImagePad, kImageToken); }

    const std::optional<std::vector<const DecisionPart*>> user_parts =
        runtime::decision::user_state_parts(input.state);
    RenderedChat rendered =
        user_parts
            ? render_user_state(*user_parts)
            : chat_template.render(transcript_messages(input.state),
                                   {.add_generation_prompt = false, .decision_transcript = true});

    const media::decode::Policy policy = decode_policy(options);
    output.vision_items.reserve(images.size());
    for (std::size_t index = 0; index < images.size(); ++index) {
        const DecisionPart& part = *images[index];
        append_media(output, prepare_decision_image(part, index, options, policy, stats),
                     part.image.bytes);
    }
    rendered            = expand_placeholders(std::move(rendered), output.vision_items);
    EncodedChat encoded = encode_rendered_chat(tokenizer, rendered);
    output.input_ids.reserve(encoded.input_ids.size() + 1);
    output.input_ids.push_back(state_token);
    output.input_ids.insert(output.input_ids.end(), encoded.input_ids.begin(),
                            encoded.input_ids.end());
    // Only a user-only (TypeSafe) state may be truncated; a transcript keeps its framing whole.
    result.discarded_state_tokens = runtime::decision::admit_state(
        output.input_ids, user_parts ? input.overflow : DecisionStateOverflow::Reject,
        !images.empty());
    // Encoded boundaries are ascending and past the first token, so past the delimiter here.
    for (const PromptBoundary& boundary : encoded.boundaries) {
        const std::uint32_t depth = boundary.depth + 1;
        if (depth > output.input_ids.size()) { break; }
        result.cache_breakpoints.push_back(depth);
    }
    finish_processed(output, stats, options);
    return result;
}

DecisionBranchImages::DecisionBranchImages(const Tokenizer& tokenizer,
                                           const ProcessorOptions& options,
                                           const ProcessedInput& state)
    : tokenizer_(tokenizer), options_(options), charged_(state.stats) {
    // The request-wide image count is checked before any image is prepared, and question
    // images never count against the state's token limit.
    charged_.media_items   = 0;
    charged_.prompt_tokens = 0;
    state_.reserve(state.vision_items.size());
    for (const VisionItem& item : state.vision_items) {
        state_.emplace_back(item.content_digest, item.preprocessing_digest);
    }
}

runtime::decision::BranchImage DecisionBranchImages::add(const DecisionPart& part,
                                                         std::size_t image_index) {
    const auto media_error = [&](DecisionMediaErrorKind kind, const char* message) {
        return DecisionMediaError(image_index, kind, message);
    };
    if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
        throw media_error(DecisionMediaErrorKind::InvalidMedia,
                          "decision questions support images, not video");
    }
    if (sources_.empty()) { validate_special_token(tokenizer_, kImagePad, kImageToken); }
    // Auto and High resolve to one preprocessing profile.
    const ImageDetail detail = part.detail == ImageDetail::Auto ? ImageDetail::High : part.detail;
    const Sha256Digest bytes = sha256(part.image.bytes);
    const auto source        = std::ranges::find_if(sources_, [&](const Source& known) {
        return known.bytes_digest == bytes && known.detail == detail;
    });
    std::uint32_t item       = 0;
    if (source != sources_.end()) {
        item = source->item;
    } else {
        media::decode::Image decoded;
        ImageProfile profile;
        try {
            decoded = media::decode::decode_image(part.image.bytes, decode_policy(options_));
            profile = image_profile(decoded, detail, options_);
        } catch (const media::decode::Error& error) {
            throw media_error(error.kind() == media::decode::ErrorKind::BudgetExceeded
                                  ? DecisionMediaErrorKind::BudgetExceeded
                                  : DecisionMediaErrorKind::InvalidMedia,
                              error.what());
        } catch (const std::invalid_argument& error) {
            throw media_error(DecisionMediaErrorKind::InvalidMedia, error.what());
        } catch (const std::runtime_error& error) {
            throw media_error(DecisionMediaErrorKind::InvalidMedia, error.what());
        }
        const auto same = std::ranges::find_if(store_.vision_items, [&](const VisionItem& known) {
            return known.content_digest == bytes &&
                   known.preprocessing_digest == profile.item.preprocessing_digest;
        });
        if (same != store_.vision_items.end()) {
            item = static_cast<std::uint32_t>(same - store_.vision_items.begin());
        } else {
            const bool in_state =
                std::ranges::find(state_, std::pair{bytes, profile.item.preprocessing_digest}) !=
                state_.end();
            if (!in_state) {
                add_budget(charged_, profile.item);
                try {
                    enforce_budget(charged_, options_);
                } catch (const ProcessorError& error) {
                    throw media_error(DecisionMediaErrorKind::BudgetExceeded, error.what());
                }
            }
            Prepared media         = render_image(std::move(decoded), profile);
            const std::size_t rows = static_cast<std::size_t>(profile.item.grid.h / kMerge) *
                                     (profile.item.grid.w / kMerge);
            media.item.token_spans.push_back(TokenSpan{store_.input_ids.size(), rows});
            store_.input_ids.insert(store_.input_ids.end(), rows, kImageToken);
            add_budget(store_.stats, media.item);
            item = static_cast<std::uint32_t>(store_.vision_items.size());
            append_media(store_, std::move(media), part.image.bytes);
        }
        sources_.push_back(Source{.bytes_digest = bytes, .detail = detail, .item = item});
    }
    const VisionGrid grid = store_.vision_items[item].grid;
    const auto rows       = static_cast<std::uint32_t>((grid.h / kMerge) * (grid.w / kMerge));
    runtime::decision::BranchImage out;
    out.tokens.reserve(rows + 2);
    out.tokens.push_back(tokenizer_.token_id(kVisionStart));
    out.tokens.insert(out.tokens.end(), rows, kImageToken);
    out.tokens.push_back(tokenizer_.token_id(kVisionEnd));
    out.first = 1;
    out.count = rows;
    out.item  = item;
    return out;
}

ProcessedInput DecisionBranchImages::finish() && {
    store_.token_types.assign(store_.input_ids.size(), static_cast<std::uint8_t>(Modality::Image));
    store_.stats.media_items   = store_.vision_items.size();
    store_.stats.prompt_tokens = store_.input_ids.size();
    store_.stats.patch_bytes   = store_.patches.size() * sizeof(float);
    return std::move(store_);
}

std::vector<std::int32_t> decision_branch_positions(const runtime::decision::DecisionLayout& layout,
                                                    const ProcessedInput& store,
                                                    std::int32_t origin) {
    if (!runtime::decision::has_branch_images(layout)) { return {}; }
    const std::size_t length = layout.branch_tokens.size();
    std::vector<std::int32_t> out(3 * length);
    const auto set = [&](std::size_t index, std::int32_t t, std::int32_t h, std::int32_t w) {
        out[index]              = t;
        out[length + index]     = h;
        out[2 * length + index] = w;
    };
    for (const DecisionBranch& branch : layout.branches) {
        std::int32_t current  = origin;
        std::uint32_t column  = 0;
        const auto text_until = [&](std::uint32_t end) {
            for (; column < end; ++column, ++current) {
                set(branch.begin + column, current, current, current);
            }
        };
        for (const DecisionBranchImage& image : branch.images) {
            text_until(image.offset);
            const VisionGrid grid = store.vision_items.at(image.item).grid;
            const int gh          = grid.h / kMerge;
            const int gw          = grid.w / kMerge;
            if (static_cast<std::uint64_t>(gh) * gw != image.count) {
                throw std::logic_error("question image span does not match its grid");
            }
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x, ++column) {
                    set(branch.begin + column, current, current + y, current + x);
                }
            }
            current += std::max(gh, gw);
        }
        text_until(branch.length);
    }
    return out;
}

} // namespace ninfer::targets::qwen3_8::frontend_internal
