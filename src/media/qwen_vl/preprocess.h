#pragma once

// Host preprocessing of the Qwen-VL Vision tower's inputs: the processor configuration, image and
// video smart-resize and pixel rendering into merger-ordered 16x16x2 patches, the preprocessing
// identity of each item, and the request's Vision budgets. It consumes already-decoded or owned
// media bytes and knows nothing of prompts or tokens.

#include "media/decode/decode.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::media::qwen_vl {

inline constexpr int kPatchSize     = 16;
inline constexpr int kTemporalPatch = 2;
inline constexpr int kMergeSize     = 2;
inline constexpr int kPatchFeatures = 3 * kTemporalPatch * kPatchSize * kPatchSize;

enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

// The raw patch grid of one item: temporal patches, then patch rows and columns.
struct PatchGrid {
    std::int32_t temporal = 0;
    std::int32_t height   = 0;
    std::int32_t width    = 0;
};

// Merged Vision tokens per temporal patch.
[[nodiscard]] std::uint64_t merged_frame_tokens(const PatchGrid& grid) noexcept;

enum class PreprocessErrorKind {
    BudgetExceeded,
};

class PreprocessError final : public std::runtime_error {
public:
    PreprocessError(PreprocessErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] PreprocessErrorKind kind() const noexcept { return kind_; }

private:
    PreprocessErrorKind kind_;
};

struct PreprocessOptions {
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

// Throws std::invalid_argument unless every budget is positive and the ranges are ordered.
void validate_options(const PreprocessOptions& options);

// The pixel ranges and video sampling of preprocessor_config.json and
// video_preprocessor_config.json, which must describe the compiled patch geometry and
// normalization. The remaining budgets keep their defaults.
[[nodiscard]] PreprocessOptions parse_preprocess_options(std::string_view image_config_json,
                                                         std::string_view video_config_json);

// What a request's media charges against its budgets.
struct PreprocessStats {
    std::size_t media_items       = 0;
    std::uint64_t raw_patches     = 0;
    std::uint64_t vision_tokens   = 0;
    std::uint64_t attention_pairs = 0;
    std::size_t prompt_tokens     = 0;
    std::size_t patch_bytes       = 0;

    [[nodiscard]] std::string summary() const;
};

void add_budget(PreprocessStats& stats, const PatchGrid& grid);
// Throws PreprocessError(BudgetExceeded) on the first budget `stats` exceeds.
void enforce_budget(const PreprocessStats& stats, const PreprocessOptions& options);

[[nodiscard]] decode::Policy decode_policy(const PreprocessOptions& options);

using Digest = std::array<std::uint8_t, 32>;

// One preprocessed item: its grid, its preprocessing identity, video frame-pair timestamps, and
// row-major [patches, kPatchFeatures] in merger order.
struct PreparedMedia {
    Modality modality = Modality::Image;
    PatchGrid grid;
    Digest preprocessing_digest{};
    std::vector<double> timestamps;
    std::vector<float> patches;
};

// The resize target and identity an image takes under `detail`, before any pixel work. Low caps
// the area at 512x512, Original keeps the pixels and pads to the merge factor by replicating the
// right and bottom edges, Auto and High use the configured range.
struct ImageProfile {
    int height    = 0;
    int width     = 0;
    bool original = false;
    PatchGrid grid;
    Digest preprocessing_digest{};
};

[[nodiscard]] ImageProfile image_profile(const decode::Image& image, ImageDetail detail,
                                         const PreprocessOptions& options);
[[nodiscard]] PreparedMedia render_image(decode::Image image, const ImageProfile& profile);
// image_profile, the budget charge, then render_image.
[[nodiscard]] PreparedMedia prepare_image(decode::Image image, ImageDetail detail,
                                          const PreprocessOptions& options, PreprocessStats& stats);
[[nodiscard]] PreparedMedia prepare_video(std::span<const std::uint8_t> bytes,
                                          const PreprocessOptions& options,
                                          const decode::Policy& policy, PreprocessStats& stats);

} // namespace ninfer::media::qwen_vl
