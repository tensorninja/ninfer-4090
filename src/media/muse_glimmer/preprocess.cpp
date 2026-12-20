#include "media/muse_glimmer/preprocess.h"

#include "media/decode/decode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ninfer::media::muse_glimmer {
namespace {
using Grid = std::pair<int, int>;

// The pinned processor forms a Python set of the four candidates before min().
// Equal aspect errors matter (e.g. any square between two sizes). Reproduce
// CPython's 64-bit tuple hash and eight-slot set order for positive dimensions.
std::uint64_t grid_hash(int h, int w) {
    constexpr std::uint64_t prime = 2870177450012600261ULL;
    auto hash                     = prime;
    for (int d : {h, w}) {
        hash += static_cast<std::uint64_t>(d) * 14029467366897019727ULL;
        hash = std::rotl(hash, 31) * 11400714785074694791ULL;
    }
    return hash + (2 ^ (prime ^ 3527539ULL));
}

Grid smart_resize(int h, int w, int cap) {
    double a = h / 28., b = w / 28.;
    const double ratio = b / a;
    if (a * b > cap) {
        a = std::sqrt(cap / ratio);
        b = a * ratio;
    }
    std::array<Grid, 8> slots;
    slots.fill({-1, -1});
    for (int y : {int(a), int(std::ceil(a))}) {
        for (int x : {int(b), int(std::ceil(b))}) {
            auto hash = grid_hash(y, x);
            auto i    = hash & 7;
            while (slots[i].first != -1 && slots[i] != Grid{y, x}) {
                hash >>= 5;
                i = (5 * i + 1 + hash) & 7;
            }
            slots[i] = {y, x};
        }
    }
    Grid best{std::max(1, int(std::nearbyint(a))), std::max(1, int(std::nearbyint(b)))};
    double error = std::numeric_limits<double>::infinity();
    for (auto [y, x] : slots) {
        if (x <= 0 || y <= 0 || x * y > cap) { continue; }
        const double e = std::abs(double(y) / x - double(h) / w);
        if (e < error) {
            error = e;
            best  = {y, x};
        }
    }
    if (best.first * best.second > cap) {
        throw std::invalid_argument("media aspect ratio exceeds the patch budget");
    }
    return {2 * best.first, 2 * best.second};
}

// Pillow RGB Lanczos-3, antialias on reduction. Each separable pass rounds
// and saturates to bytes, with signed coefficients in Q22.
struct Tap {
    int start;
    std::vector<int> weights;
};

std::vector<Tap> lanczos(int src, int dst) {
    const double scale = double(src) / dst, filter = std::max(1., scale);
    const auto sinc = [](double x) {
        x *= std::numbers::pi;
        return x == 0 ? 1. : std::sin(x) / x;
    };
    std::vector<Tap> taps(dst);
    std::vector<double> weights;
    for (int i = 0; i < dst; ++i) {
        auto& tap           = taps[i];
        const double center = (i + .5) * scale;
        tap.start           = std::max(0, int(center - 3 * filter + .5));
        const int end       = std::min(src, int(center + 3 * filter + .5));
        double sum          = 0;
        weights.clear();
        for (int j = tap.start; j < end; ++j) {
            const double x = (j - center + .5) * (1. / filter);
            const double v = x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0;
            weights.push_back(v);
            sum += v;
        }
        for (double v : weights) { tap.weights.push_back(int(std::round(v / sum * (1 << 22)))); }
    }
    return taps;
}

std::vector<std::uint8_t> resize(decode::Image image, int h, int w) {
    auto apply = [](const std::uint8_t* src, int stride, const Tap& tap) {
        int sum = 1 << 21;
        for (int weight : tap.weights) {
            sum += *src * weight;
            src += stride;
        }
        return std::uint8_t(std::clamp(sum >> 22, 0, 255));
    };
    if (image.width != w) {
        const auto taps = lanczos(image.width, w);
        std::vector<std::uint8_t> dst(3ULL * w * image.height);
        for (int y = 0; y < image.height; ++y) {
            for (int x = 0; x < w; ++x) {
                const auto* src = image.rgb.data() + 3 * (y * image.width + taps[x].start);
                for (int c = 0; c < 3; ++c) {
                    dst[3 * (y * w + x) + c] = apply(src + c, 3, taps[x]);
                }
            }
        }
        image.rgb = std::move(dst);
    }
    if (image.height == h) { return std::move(image.rgb); }
    const auto taps = lanczos(image.height, h);
    std::vector<std::uint8_t> dst(3ULL * w * h);
    for (int y = 0; y < h; ++y) {
        const auto* src = image.rgb.data() + 3 * w * taps[y].start;
        for (int i = 0; i < 3 * w; ++i) { dst[3 * y * w + i] = apply(src + i, 3 * w, taps[y]); }
    }
    return dst;
}

void pack(const std::vector<std::uint8_t>& rgb, Item& out, int frame) {
    const int width = out.width * 14;
    auto* dst =
        out.patches.data() + (frame / 2) * out.height * out.width * 1176 + (frame % 2) * 588;
    for (int y = 0; y < out.height * 14; ++y) {
        for (int x = 0; x < width; ++x) {
            auto* p = dst + (y / 14 * out.width + x / 14) * 1176 + (y % 14) * 14 + x % 14;
            for (int c = 0; c < 3; ++c) { p[c * 196] = rgb[3 * (y * width + x) + c]; }
        }
    }
}
} // namespace

void validate_processor(std::string_view config) {
    const auto json           = nlohmann::json::parse(config);
    const auto& image         = json.at("image_processor");
    const auto& video         = json.at("video_processor");
    const nlohmann::json half = {0.5, 0.5, 0.5};
    for (auto p : {&image, &video}) {
        if (p->at("patch_size") != 14 || p->at("merge_size") != 2 ||
            p->at("temporal_patch_size") != 2 || p->at("image_mean") != half ||
            p->at("image_std") != half || p->at("resample") != 1 ||
            p->at("rescale_factor") != 1. / 255 || p->at("do_convert_rgb") != true ||
            p->at("do_resize") != true || p->at("do_normalize") != true ||
            p->at("do_rescale") != true) {
            throw std::invalid_argument("incompatible Muse Glimmer pixel processor");
        }
    }
    if (json.at("processor_class") != "MuseGlimmerProcessor" ||
        image.at("max_image_tokens") != 4096 || video.at("max_video_frame_tokens") != 256 ||
        video.at("fps") != 2. || video.at("num_frames") != 600 ||
        video.at("do_sample_frames") != true || video.at("video_compression_ratio") != 4) {
        throw std::invalid_argument("incompatible Muse Glimmer media limits");
    }
}

std::vector<int> sample_indices(int total, double fps) {
    if (total <= 0 || !(fps > 0)) { throw std::invalid_argument("invalid source video metadata"); }
    const int wanted = std::min(total, int(std::min(600., total * 2. / fps)));
    const int count  = std::min(total, std::max(2, wanted / 2 * 2));
    std::vector<int> indices(count);
    if (count == 1) { return indices; }
    // torch.linspace CPU uses FP32 and evaluates the second half backwards.
    const float step = float(total - 1) / float(count - 1);
    for (int i = 0; i < count; ++i) {
        indices[i] =
            int(i < count / 2 ? step * i : std::fma(-step, float(count - i - 1), float(total - 1)));
    }
    return indices;
}

Item preprocess(std::span<const std::uint8_t> bytes, bool video, std::uint32_t remaining_tokens) {
    Item out;
    decode::Policy policy;
    int frame = 0, count = 1;
    double fps   = 1;
    auto consume = [&](int index, decode::Image image) {
        auto [h, w] = smart_resize(image.height, image.width, video ? 256 : 4096);
        if (!frame) {
            out.height        = h;
            out.width         = w;
            const auto groups = (count + 1) / 2;
            if (groups * out.rows() > static_cast<std::int64_t>(remaining_tokens)) {
                throw std::invalid_argument("media exceeds the remaining Vision token budget");
            }
            out.patches.resize(1176ULL * groups * h * w);
        } else if (out.height != h || out.width != w) {
            throw std::invalid_argument("video patch grid changed between frames");
        }
        const auto rgb = resize(std::move(image), h * 14, w * 14);
        pack(rgb, out, frame);
        if (frame % 2 == 0) {
            out.groups.push_back({index, index, index / fps, {}});
        } else {
            out.groups.back().last_frame = index;
        }
        if (count == 1) { pack(rgb, out, 1); }
        ++frame;
    };
    if (video) {
        decode::decode_selected(
            bytes, policy,
            [&](int total, double rate) {
                auto selected = sample_indices(total, rate);
                fps           = rate;
                count         = static_cast<int>(selected.size());
                return selected;
            },
            consume);
    } else {
        consume(0, decode::decode_image(bytes, policy));
    }
    const auto size = out.patches.size() / out.groups.size();
    for (std::size_t i = 0; i < out.groups.size(); ++i) {
        auto& group = out.groups[i];
        artifact::Sha256 hash;
        const std::string_view domain = "muse-glimmer-rgb-lanczos-v1";
        hash.update(std::as_bytes(std::span(domain)));
        const int geometry[] = {video, out.height, out.width, group.first_frame, group.last_frame};
        hash.update(std::as_bytes(std::span(geometry)));
        hash.update(std::as_bytes(std::span(&fps, 1)));
        hash.update(std::as_bytes(std::span(out.patches).subspan(i * size, size)));
        group.identity = hash.finish();
    }
    return out;
}
} // namespace ninfer::media::muse_glimmer
