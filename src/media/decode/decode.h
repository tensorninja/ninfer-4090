#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::media::decode {

enum class ErrorKind {
    BudgetExceeded,
};

class Error final : public std::runtime_error {
public:
    Error(ErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] ErrorKind kind() const noexcept { return kind_; }

private:
    ErrorKind kind_;
};

enum class AlphaBackground { Discard, White, Checkerboard8 };

struct Policy {
    std::size_t max_bytes                  = 256ULL << 20;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL;
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    AlphaBackground image_alpha            = AlphaBackground::Discard;
};

struct Image {
    int width  = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;
};

struct Video {
    int width        = 0;
    int height       = 0;
    int total_frames = 0;
    double fps       = 0.0;
    double duration  = 0.0;
    std::vector<int> indices;
    std::vector<Image> frames;
};

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy);
// Select strictly increasing indices after probing the stream, then consume RGB frames
// one at a time. A missing selected frame is an error, not a shorter sample.
using FrameSelector = std::function<std::vector<int>(int total, double fps)>;
using FrameConsumer = std::function<void(int index, Image frame)>;
void decode_selected(std::span<const std::uint8_t> bytes, const Policy& policy,
                     const FrameSelector& select, const FrameConsumer& consume);
Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames);

} // namespace ninfer::media::decode
