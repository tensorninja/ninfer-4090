#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace block_oracle {
inline float from_bf(uint16_t u) { return std::bit_cast<float>(uint32_t(u) << 16); }

inline uint16_t bf(float v) {
    auto u = std::bit_cast<uint32_t>(v);
    return std::isnan(v) ? 0x7fc0 : (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

inline float fp8(int c) {
    int m = c & 127;
    return std::copysign(
        m == 127 ? NAN : std::ldexp(float((m % 8) + (m >= 8 ? 8 : 0)), std::max(1, m / 8) - 10),
        c & 128 ? -1.f : 1.f);
}

inline constexpr std::array<float, 8> fp4 = {0, .5, 1, 1.5, 2, 3, 4, 6};
inline const auto fp8vals                 = []() {
    std::array<float, 127> a{};
    for (int i = 0; i < 127; i++) a[i] = fp8(i);
    return a;
}();

inline int nearest(float v, const auto& levels) {
    float a = std::abs(v);
    auto hi = std::lower_bound(levels.begin(), levels.end(), a);
    if (hi == levels.end()) return levels.size() - 1;
    if (hi == levels.begin()) return 0;
    int i     = hi - levels.begin();
    float mid = (*hi + hi[-1]) * .5f;
    return a < mid ? i - 1 : a > mid ? i : i - (i % 2);
}

struct Row {
    std::vector<uint8_t> codes, scales;
    float amax;
};

inline float pair_sum(const float* a, int n) {
    return n == 1 ? a[0] : pair_sum(a, n / 2) + pair_sum(a + n / 2, n / 2);
}

inline Row quant(const std::vector<float>& x, bool nv) {
    int k = x.size(), g = nv ? 16 : 32;
    Row row{std::vector<uint8_t>(nv ? k / 2 : k), std::vector<uint8_t>(k / g), 0};
    for (float v : x) {
        if (nv && !std::isfinite(v)) {
            row.amax = std::bit_cast<float>(0x7fc00000u);
            return row;
        }
        row.amax = std::fmax(row.amax, std::abs(v));
    }
    for (int base = 0; base < k; base += g) {
        float m = NAN;
        for (int j = 0; j < g; j++) m = std::fmax(m, std::abs(x[base + j]));
        if (!nv) {
            float raw            = m * (1.f / 448);
            int e                = std::isnan(raw)   ? 255
                                   : std::isinf(raw) ? 254
                                   : raw <= 0x1p-127f
                                       ? 0
                                       : std::min(254, int(std::ceil(std::log2(double(raw)))) + 127);
            row.scales[base / g] = e;
            float inv            = e == 255 ? 0 : std::ldexp(1.f, 127 - e);
            for (int j = 0; j < 32; j++) {
                float y = x[base + j] * inv;
                row.codes[base + j] =
                    std::isnan(y) ? 127 : nearest(y, fp8vals) + (std::signbit(y) ? 128 : 0);
            }
            continue;
        }
        float enc = std::min(FLT_MAX, 1536.f / row.amax), dec = 1.f / enc,
              outer = row.amax * (1.f / 1536);
        float best  = 0;
        for (int div : {6, 4}) {
            int sc  = nearest(m * (enc * (1.f / div)), fp8vals);
            float s = fp8(sc), inv = std::min(FLT_MAX, 1.f / (s * dec));
            float err[16];
            uint8_t code[16];
            for (int j = 0; j < 16; j++) {
                float v = x[base + j];
                float y = v * inv;
                int c   = nearest(y, fp4);
                code[j] = c + (std::signbit(y) ? 8 : 0);
                err[j]  = std::abs((std::copysign(fp4[c], y) * s) * outer - v);
            }
            float cost = pair_sum(err, 16);
            if (div == 6 || cost < best) {
                best                 = cost;
                row.scales[base / g] = sc;
                for (int j = 0; j < 16; j += 2)
                    row.codes[(base + j) / 2] = code[j] | (code[j + 1] << 4);
            }
        }
    }
    return row;
}

inline double value(const Row& row, int j, bool nv) {
    if (nv) {
        auto c = (row.codes[j / 2] >> (4 * (j % 2))) & 15;
        return (c & 8 ? -1 : 1) * double(fp4[c & 7]) * fp8(row.scales[j / 16]) * row.amax / 1536.;
    }
    return std::ldexp(double(fp8(row.codes[j])), int(row.scales[j / 32]) - 127);
}
} // namespace block_oracle
