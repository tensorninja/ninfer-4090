#include "media/qwen_vl/preprocess.h"

#include "artifact/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <sstream>

namespace ninfer::media::qwen_vl {
namespace {

using Json = nlohmann::json;

constexpr int kPatch            = kPatchSize;
constexpr int kTemporal         = kTemporalPatch;
constexpr int kMerge            = kMergeSize;
constexpr int kFactor           = kPatch * kMerge;
constexpr double kRescaleFactor = 1.0 / 255.0;
constexpr double kVideoFps      = 2.0;
constexpr int kVideoMinFrames   = 4;
constexpr int kVideoMaxFrames   = 768;

struct Size {
    int h = 0;
    int w = 0;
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

// The identity keeps its original `qwen3_8.` name: Vision items, prefix aliases and cached images
// carry this digest, so renaming it would retire them all.
Digest preprocessing_digest(std::string_view transform,
                            std::initializer_list<std::uint64_t> parameters) {
    std::string identity = "qwen3_8.rgb8.patch16.temporal2.merge2.normalize127_5.v1:";
    identity += transform;
    for (const std::uint64_t value : parameters) {
        identity.push_back(':');
        identity += std::to_string(value);
    }
    return artifact::sha256(identity);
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

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::int64_t require_integer(const Json& object, std::string_view field,
                             std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an integer");
    }
    return object.at(key).get<std::int64_t>();
}

double require_number(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be a number");
    }
    return object.at(key).get<double>();
}

double number_or_default(const Json& object, std::string_view field, std::string_view resource,
                         double default_value) {
    const std::string key(field);
    return object.contains(key) ? require_number(object, field, resource) : default_value;
}

std::int64_t integer_or_default(const Json& object, std::string_view field,
                                std::string_view resource, std::int64_t default_value) {
    const std::string key(field);
    return object.contains(key) ? require_integer(object, field, resource) : default_value;
}

const Json& require_object(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_object()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an object");
    }
    return object.at(key);
}

std::uint64_t positive_u64(std::int64_t value, std::string_view field) {
    if (value <= 0) { throw std::invalid_argument(std::string(field) + " must be positive"); }
    return static_cast<std::uint64_t>(value);
}

void validate_pixel_pipeline(const Json& config, std::string_view resource) {
    if (require_integer(config, "patch_size", resource) != 16 ||
        require_integer(config, "temporal_patch_size", resource) != 2 ||
        require_integer(config, "merge_size", resource) != 2) {
        throw std::invalid_argument(std::string(resource) +
                                    " does not match the compiled Vision patch geometry");
    }
    const auto require_half_triplet = [&](std::string_view field) {
        const std::string key(field);
        if (!config.contains(key) || !config.at(key).is_array() || config.at(key).size() != 3) {
            throw std::invalid_argument(std::string(resource) + "." + key +
                                        " must contain three values");
        }
        for (const Json& value : config.at(key)) {
            if (!value.is_number() || value.get<double>() != 0.5) {
                throw std::invalid_argument(std::string(resource) + "." + key +
                                            " does not match the compiled normalization");
            }
        }
    };
    require_half_triplet("image_mean");
    require_half_triplet("image_std");
    if (number_or_default(config, "rescale_factor", resource, kRescaleFactor) != kRescaleFactor) {
        throw std::invalid_argument(std::string(resource) +
                                    ".rescale_factor does not match the compiled normalization");
    }
}

} // namespace

std::uint64_t merged_frame_tokens(const PatchGrid& grid) noexcept {
    return static_cast<std::uint64_t>(grid.height / kMerge) *
           static_cast<std::uint64_t>(grid.width / kMerge);
}

void validate_options(const PreprocessOptions& options) {
    if (options.max_media_items == 0 || options.max_prompt_tokens == 0 ||
        options.max_media_bytes == 0 || options.max_decoded_pixels == 0 ||
        options.max_decoded_video_pixels == 0 || options.image_min_pixels == 0 ||
        options.image_max_pixels < options.image_min_pixels || options.video_min_pixels == 0 ||
        options.video_max_pixels < options.video_min_pixels || !(options.video_fps > 0.0) ||
        options.video_min_frames <= 0 || options.video_max_frames < options.video_min_frames ||
        options.max_video_source_frames < options.video_max_frames ||
        !(options.max_video_duration_seconds > 0.0)) {
        throw std::invalid_argument("processor budgets must be positive");
    }
}

PreprocessOptions parse_preprocess_options(std::string_view image_config_json,
                                           std::string_view video_config_json) {
    const Json image = parse_resource_json(image_config_json, "preprocessor_config.json");
    const Json video = parse_resource_json(video_config_json, "video_preprocessor_config.json");
    validate_pixel_pipeline(image, "preprocessor_config.json");
    validate_pixel_pipeline(video, "video_preprocessor_config.json");

    const Json& image_size = require_object(image, "size", "preprocessor_config.json");
    const Json& video_size = require_object(video, "size", "video_preprocessor_config.json");

    PreprocessOptions options;
    options.image_min_pixels =
        positive_u64(require_integer(image_size, "shortest_edge", "preprocessor_config.json.size"),
                     "image shortest_edge");
    options.image_max_pixels =
        positive_u64(require_integer(image_size, "longest_edge", "preprocessor_config.json.size"),
                     "image longest_edge");
    options.video_min_pixels = positive_u64(
        require_integer(video_size, "shortest_edge", "video_preprocessor_config.json.size"),
        "video shortest_edge");
    options.video_max_pixels = positive_u64(
        require_integer(video_size, "longest_edge", "video_preprocessor_config.json.size"),
        "video longest_edge");
    options.video_fps =
        number_or_default(video, "fps", "video_preprocessor_config.json", kVideoFps);
    options.video_min_frames = static_cast<int>(
        integer_or_default(video, "min_frames", "video_preprocessor_config.json", kVideoMinFrames));
    options.video_max_frames = static_cast<int>(
        integer_or_default(video, "max_frames", "video_preprocessor_config.json", kVideoMaxFrames));
    if (options.video_fps != kVideoFps || options.video_min_frames != kVideoMinFrames ||
        options.video_max_frames != kVideoMaxFrames) {
        throw std::invalid_argument(
            "video_preprocessor_config.json does not match registered sampling defaults");
    }

    return options;
}

std::string PreprocessStats::summary() const {
    std::ostringstream out;
    out << "media=" << media_items << " patches=" << raw_patches
        << " vision_tokens=" << vision_tokens << " attention_pairs=" << attention_pairs
        << " prompt_tokens=" << prompt_tokens << " patch_bytes=" << patch_bytes;
    return out.str();
}

void add_budget(PreprocessStats& stats, const PatchGrid& grid) {
    const std::uint64_t spatial =
        checked_mul(static_cast<std::uint64_t>(grid.height), static_cast<std::uint64_t>(grid.width),
                    "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(grid.temporal), spatial, "vision raw patches");
    stats.raw_patches += patches;
    stats.vision_tokens += patches / (kMerge * kMerge);
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(grid.temporal),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

void enforce_budget(const PreprocessStats& stats, const PreprocessOptions& options) {
    if (stats.media_items > options.max_media_items) {
        throw PreprocessError(PreprocessErrorKind::BudgetExceeded,
                              "media item count exceeds processor budget");
    }
    if (stats.raw_patches > options.max_raw_patches) {
        throw PreprocessError(PreprocessErrorKind::BudgetExceeded,
                              "vision raw patches exceed processor budget");
    }
    if (stats.vision_tokens > options.max_vision_tokens) {
        throw PreprocessError(PreprocessErrorKind::BudgetExceeded,
                              "vision tokens exceed processor budget");
    }
    if (stats.attention_pairs > options.max_attention_pairs) {
        throw PreprocessError(PreprocessErrorKind::BudgetExceeded,
                              "vision attention pairs exceed processor budget");
    }
    if (stats.prompt_tokens > options.max_prompt_tokens) {
        throw PreprocessError(PreprocessErrorKind::BudgetExceeded,
                              "prompt tokens exceed processor budget");
    }
}

decode::Policy decode_policy(const PreprocessOptions& options) {
    return {.max_bytes                  = options.max_media_bytes,
            .max_decoded_pixels         = options.max_decoded_pixels,
            .max_decoded_video_pixels   = options.max_decoded_video_pixels,
            .max_video_source_frames    = options.max_video_source_frames,
            .max_video_duration_seconds = options.max_video_duration_seconds};
}

ImageProfile image_profile(const decode::Image& image, ImageDetail detail,
                           const PreprocessOptions& options) {
    const bool original            = detail == ImageDetail::Original;
    const std::uint64_t min_pixels = original ? 0 : options.image_min_pixels;
    const std::uint64_t max_pixels =
        original ? 0
        : detail == ImageDetail::Low
            ? std::min<std::uint64_t>(options.image_max_pixels, 512ULL * 512ULL)
            : options.image_max_pixels;
    const Size size = original
                          ? Size{((image.height + kFactor - 1) / kFactor) * kFactor,
                                 ((image.width + kFactor - 1) / kFactor) * kFactor}
                          : smart_resize_image(image.height, image.width, min_pixels, max_pixels);
    ImageProfile out;
    out.height               = size.h;
    out.width                = size.w;
    out.original             = original;
    out.grid                 = {1, size.h / kPatch, size.w / kPatch};
    out.preprocessing_digest = preprocessing_digest(
        original ? "replicate_right_bottom" : "smartresize_bicubic_antialias",
        {min_pixels, max_pixels, static_cast<std::uint64_t>(image.height),
         static_cast<std::uint64_t>(image.width), static_cast<std::uint64_t>(size.h),
         static_cast<std::uint64_t>(size.w)});
    return out;
}

PreparedMedia render_image(decode::Image image, const ImageProfile& profile) {
    const Size size{profile.height, profile.width};
    const int gh = size.h / kPatch;
    const int gw = size.w / kPatch;
    PreparedMedia out;
    out.modality             = Modality::Image;
    out.grid                 = profile.grid;
    out.preprocessing_digest = profile.preprocessing_digest;
    image = profile.original ? pad_image(image, size) : resize_bicubic(image, size);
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

PreparedMedia prepare_image(decode::Image image, ImageDetail detail,
                            const PreprocessOptions& options, PreprocessStats& stats) {
    const ImageProfile profile = image_profile(image, detail, options);
    add_budget(stats, profile.grid);
    enforce_budget(stats, options);
    return render_image(std::move(image), profile);
}

PreparedMedia prepare_video(std::span<const std::uint8_t> bytes, const PreprocessOptions& options,
                            const decode::Policy& policy, PreprocessStats& stats) {
    decode::Video video = decode::decode_video(bytes, policy, options.video_fps,
                                               options.video_min_frames, options.video_max_frames);
    const Size size =
        smart_resize_video(static_cast<int>(video.frames.size()), video.height, video.width,
                           options.video_min_pixels, options.video_max_pixels);
    const bool pad_temporal = video.frames.size() % kTemporal != 0;
    const int gt            = static_cast<int>((video.frames.size() + kTemporal - 1) / kTemporal);
    const int gh            = size.h / kPatch;
    const int gw            = size.w / kPatch;
    PreparedMedia out;
    out.modality             = Modality::Video;
    out.grid                 = {gt, gh, gw};
    out.preprocessing_digest = preprocessing_digest(
        "video_smartresize_bicubic_antialias_uniform",
        {options.video_min_pixels, options.video_max_pixels,
         std::bit_cast<std::uint64_t>(options.video_fps),
         static_cast<std::uint64_t>(options.video_min_frames),
         static_cast<std::uint64_t>(options.video_max_frames),
         static_cast<std::uint64_t>(video.height), static_cast<std::uint64_t>(video.width),
         static_cast<std::uint64_t>(size.h), static_cast<std::uint64_t>(size.w),
         static_cast<std::uint64_t>(video.frames.size())});
    add_budget(stats, out.grid);
    enforce_budget(stats, options);
    for (media::decode::Image& frame : video.frames) { frame = resize_bicubic(frame, size); }
    if (pad_temporal) { video.frames.push_back(video.frames.back()); }
    out.timestamps.reserve(static_cast<std::size_t>(gt));
    std::vector<int> timestamp_indices = video.indices;
    if (timestamp_indices.size() % kTemporal != 0) {
        timestamp_indices.push_back(timestamp_indices.back());
    }
    for (int t = 0; t < gt; ++t) {
        out.timestamps.push_back(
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

} // namespace ninfer::media::qwen_vl
