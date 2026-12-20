#pragma once

// Shared host fixture of the head-128 attention tests: deterministic BF16 inputs, the exact
// host fq4g32 codec (registered formula of gqa_attention.h), and a multi-row paged D128 cache
// populated through A2 with its exact expected bytes.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::test::d128 {

constexpr std::int32_t kD       = 128;
constexpr std::int32_t kQH      = 32;
constexpr std::int32_t kKVH     = 2;
constexpr std::int32_t kGroup   = kQH / kKVH;
constexpr std::int32_t kPage    = kPagedKVPageSize;
constexpr std::int32_t kWindow  = ops::kCausalSwaWindow;
constexpr float kScale          = 0.08838834764831845f; // 1/sqrt(128)
constexpr std::uint16_t kCanary = 0x7fc1u;

// Criteria against the FP64 oracle. BF16-cache rows use BF16 P and FP32 accumulation in P.V;
// fq4g32 rows use FP16 K/V/P tiles and accumulate each 64-key P.V tile in FP16 before adding it
// to the FP32 accumulator. Both are dominated by the BF16 output rounding (measured relL2 at
// most 1.81e-3 over this suite).
constexpr ReductionCriterion kBf16Criterion{2.3e-3, 1.0e-3, 3.0e-3};
constexpr ReductionCriterion kFq4Criterion{2.3e-3, 1.0e-3, 3.0e-3};

enum class Codec { Bf16, Fq4 };
enum class Mapping { Identity, Offset, Fragmented };

inline const char* codec_name(Codec codec) { return codec == Codec::Bf16 ? "bf16" : "fq4g32"; }

inline const char* mapping_name(Mapping mapping) {
    switch (mapping) {
    case Mapping::Identity:
        return "identity";
    case Mapping::Offset:
        return "offset";
    case Mapping::Fragmented:
        return "fragmented";
    }
    return "?";
}

inline void parallel_for(std::size_t count, const std::function<void(std::size_t)>& body) {
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < threads; ++t) {
        workers.emplace_back([&] {
            for (std::size_t i = next++; i < count; i = next++) { body(i); }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
}

// Deterministic BF16 values uniform in [-amplitude, amplitude].
struct Random {
    std::uint64_t state;

    explicit Random(std::uint64_t seed) : state(seed * 0x9e3779b97f4a7c15ULL + 1) {}

    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    float uniform(float amplitude) {
        const double u = static_cast<double>(next() >> 11) * 0x1p-53;
        return static_cast<float>((2.0 * u - 1.0) * amplitude);
    }

    int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
};

inline void fill_bf16(std::vector<std::uint16_t>& out, std::uint64_t seed, float amplitude) {
    Random random(seed);
    for (std::uint16_t& value : out) { value = f32_to_bf16(random.uniform(amplitude)); }
}

inline float bf16(std::uint16_t bits) { return bf16_to_f32(bits); }

// ---------------------------------------------------------------------------------------------
// Exact FP16 helpers and the host fq4g32 encoder (registered formula of gqa_attention.h).

inline std::uint16_t f32_to_f16_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp  = (bits >> 23) & 0xffu;
    std::uint32_t mantissa   = bits & 0x007fffffu;
    if (exp == 0xffu) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00u : 0x7e00u));
    }
    const int half_exp = static_cast<int>(exp) - 127 + 15;
    if (half_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    if (half_exp <= 0) {
        if (half_exp < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x00800000u;
        const int shift             = 14 - half_exp;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t halfway = 1u << (shift - 1);
        const std::uint32_t tail    = mantissa & ((1u << shift) - 1u);
        if (tail > halfway || (tail == halfway && (half_mantissa & 1u) != 0u)) { ++half_mantissa; }
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }
    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t tail    = mantissa & 0x1fffu;
    std::uint32_t rounded_exp   = static_cast<std::uint32_t>(half_exp);
    if (tail > 0x1000u || (tail == 0x1000u && (half_mantissa & 1u) != 0u)) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            ++rounded_exp;
            if (rounded_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
        }
    }
    return static_cast<std::uint16_t>(sign | (rounded_exp << 10) | half_mantissa);
}

inline float f16_bits_to_f32(std::uint16_t bits) {
    const bool negative = (bits & 0x8000u) != 0;
    const int exp       = (bits >> 10) & 0x1f;
    const int mantissa  = bits & 0x03ff;
    float magnitude     = 0.0f;
    if (exp == 0) {
        magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exp == 31) {
        magnitude = mantissa == 0 ? std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::quiet_NaN();
    } else {
        magnitude = std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f, exp - 15);
    }
    return negative ? -magnitude : magnitude;
}

constexpr int kFq4RecordBytes = kD / 2; // codes of one (position, head) record
constexpr int kFq4MetaHalves  = 2 * kD / 32;

// Encodes one 128-element BF16 record. codes: 64 bytes, meta: 8 FP16 bit patterns.
inline void fq4_encode(const std::uint16_t* source, std::uint8_t* codes, std::uint16_t* meta) {
    std::memset(codes, 0, kFq4RecordBytes);
    for (int group = 0; group < kD / 32; ++group) {
        float high = -std::numeric_limits<float>::infinity();
        float low  = std::numeric_limits<float>::infinity();
        for (int i = 0; i < 32; ++i) {
            const float x = bf16(source[group * 32 + i]);
            high          = std::max(high, x);
            low           = std::min(low, x);
        }
        const float difference          = high - low;
        const float span                = difference > 0.0f ? difference : std::fabs(high);
        const float raw_scale           = std::max(span / 15.0f, 0x1p-24f);
        const std::uint16_t scale_bits  = f32_to_f16_bits(raw_scale);
        const float scale               = f16_bits_to_f32(scale_bits);
        const std::uint16_t offset_bits = f32_to_f16_bits(low / scale);
        const float offset              = f16_bits_to_f32(offset_bits);
        for (int i = 0; i < 32; ++i) {
            const float x     = bf16(source[group * 32 + i]);
            const float q     = std::nearbyint(x / scale - offset); // FE_TONEAREST: ties to even
            const auto code   = static_cast<std::uint8_t>(std::clamp(q, 0.0f, 15.0f));
            const int element = group * 32 + i;
            codes[element / 2] |= static_cast<std::uint8_t>(code << (4 * (element & 1)));
        }
        meta[2 * group]     = scale_bits;
        meta[2 * group + 1] = offset_bits;
    }
}

inline void fq4_decode(const std::uint8_t* codes, const std::uint16_t* meta, float* out) {
    for (int d = 0; d < kD; ++d) {
        const int group     = d / 32;
        const float scale   = f16_bits_to_f32(meta[2 * group]);
        const float offset  = f16_bits_to_f32(meta[2 * group + 1]);
        const unsigned code = (codes[d / 2] >> (4 * (d & 1))) & 15u;
        out[d]              = (static_cast<float>(code) + offset) * scale;
    }
}

// ---------------------------------------------------------------------------------------------
// Paged D128 cache with several block-table rows.

struct CacheBytes {
    std::vector<std::uint8_t> k, v, k_meta, v_meta;
};

class PagedCache {
public:
    PagedCache(Codec codec, std::int32_t rows, std::int32_t logical_pages, Mapping mapping,
               std::uint32_t seed)
        : codec_(codec), rows_(rows), logical_pages_(logical_pages),
          physical_pages_(physical_count(rows * logical_pages, mapping)),
          k_(plane_bytes(row_bytes())), v_(plane_bytes(row_bytes())),
          k_meta_(codec == Codec::Fq4 ? plane_bytes(kFq4MetaHalves * 2) : 1),
          v_meta_(codec == Codec::Fq4 ? plane_bytes(kFq4MetaHalves * 2) : 1),
          tables_(static_cast<std::size_t>(rows) * logical_pages * sizeof(std::int32_t)) {
        const std::int32_t used = rows * logical_pages;
        tables_host_.resize(static_cast<std::size_t>(used));
        std::vector<std::int32_t> pages(static_cast<std::size_t>(physical_pages_));
        std::iota(pages.begin(), pages.end(), 0);
        if (mapping == Mapping::Fragmented) {
            std::mt19937 generator(seed);
            std::shuffle(pages.begin(), pages.end(), generator);
        }
        const std::int32_t offset = mapping == Mapping::Offset ? 3 : 0;
        for (std::int32_t i = 0; i < used; ++i) {
            tables_host_[static_cast<std::size_t>(i)] = pages[static_cast<std::size_t>(i + offset)];
        }
        tables_.copy_from_host(tables_host_.data(), tables_host_.size() * sizeof(std::int32_t));
        k_.fill(0xff);
        v_.fill(0xff);
        k_meta_.fill(0xff);
        v_meta_.fill(0xff);
    }

    [[nodiscard]] Codec codec() const { return codec_; }

    [[nodiscard]] std::int32_t row_bytes() const {
        return codec_ == Codec::Fq4 ? kFq4RecordBytes : kD * 2;
    }

    [[nodiscard]] std::int64_t record(std::int32_t row, std::int32_t position,
                                      std::int32_t head) const {
        const std::int32_t page =
            tables_host_[static_cast<std::size_t>(row) * logical_pages_ + position / kPage];
        return (static_cast<std::int64_t>(page) * kKVH + head) * kPage + position % kPage;
    }

    PagedKVBatchLayerView batch_view() {
        PagedKVBatchLayerView view;
        bind(view);
        view.block_tables = Tensor(tables_.data(), DType::I32, {logical_pages_, rows_});
        return view;
    }

    PagedKVLayerView row_view(std::int32_t row) {
        PagedKVLayerView view;
        bind(view);
        view.block_table = Tensor(static_cast<std::int32_t*>(tables_.data()) +
                                      static_cast<std::ptrdiff_t>(row) * logical_pages_,
                                  DType::I32, {logical_pages_});
        return view;
    }

    [[nodiscard]] CacheBytes snapshot() const {
        CacheBytes bytes;
        const auto copy = [](const GuardedDeviceBuffer& buffer, std::vector<std::uint8_t>& out) {
            out.resize(buffer.bytes());
            buffer.copy_to_host(out.data(), out.size());
        };
        copy(k_, bytes.k);
        copy(v_, bytes.v);
        if (codec_ == Codec::Fq4) {
            copy(k_meta_, bytes.k_meta);
            copy(v_meta_, bytes.v_meta);
        }
        return bytes;
    }

    // Writes the exact expected record bytes of BF16 source rows into a snapshot copy.
    void encode_into(CacheBytes& bytes, std::int32_t row, std::int32_t position, std::int32_t head,
                     const std::uint16_t* k_source, const std::uint16_t* v_source) const {
        const std::int64_t r = record(row, position, head);
        if (codec_ == Codec::Bf16) {
            std::memcpy(bytes.k.data() + r * row_bytes(), k_source, kD * 2);
            std::memcpy(bytes.v.data() + r * row_bytes(), v_source, kD * 2);
            return;
        }
        std::uint16_t meta[kFq4MetaHalves];
        fq4_encode(k_source, bytes.k.data() + r * kFq4RecordBytes, meta);
        std::memcpy(bytes.k_meta.data() + r * sizeof(meta), meta, sizeof(meta));
        fq4_encode(v_source, bytes.v.data() + r * kFq4RecordBytes, meta);
        std::memcpy(bytes.v_meta.data() + r * sizeof(meta), meta, sizeof(meta));
    }

    // Logical FP32 value of one record.
    void logical(const CacheBytes& bytes, bool key, std::int32_t row, std::int32_t position,
                 std::int32_t head, float* out) const {
        const std::int64_t r                   = record(row, position, head);
        const std::vector<std::uint8_t>& plane = key ? bytes.k : bytes.v;
        if (codec_ == Codec::Bf16) {
            std::uint16_t bits[kD];
            std::memcpy(bits, plane.data() + r * row_bytes(), sizeof(bits));
            for (int d = 0; d < kD; ++d) { out[d] = bf16(bits[d]); }
            return;
        }
        std::uint16_t meta[kFq4MetaHalves];
        std::memcpy(meta, (key ? bytes.k_meta : bytes.v_meta).data() + r * sizeof(meta),
                    sizeof(meta));
        fq4_decode(plane.data() + r * kFq4RecordBytes, meta, out);
    }

    int verify_guards(const std::string& label) const {
        int failures = k_.verify_guards(label + " k");
        failures += v_.verify_guards(label + " v");
        failures += k_meta_.verify_guards(label + " k meta");
        failures += v_meta_.verify_guards(label + " v meta");
        failures += tables_.verify_guards(label + " tables");
        return failures;
    }

private:
    static std::int32_t physical_count(std::int32_t used, Mapping mapping) {
        return used + (mapping == Mapping::Identity ? 0 : mapping == Mapping::Offset ? 3 : 7);
    }

    [[nodiscard]] std::size_t plane_bytes(std::int32_t record_bytes) const {
        return static_cast<std::size_t>(record_bytes) * kPage * kKVH *
               static_cast<std::size_t>(physical_pages_);
    }

    template <class View>
    void bind(View& view) {
        const bool fq4            = codec_ == Codec::Fq4;
        const DType codes         = fq4 ? DType::U8 : DType::BF16;
        const std::int32_t extent = fq4 ? kD / 2 : kD;
        view.k_pages = Tensor(k_.data(), codes, {extent, kPage, kKVH, physical_pages_});
        view.v_pages = Tensor(v_.data(), codes, {extent, kPage, kKVH, physical_pages_});
        if (fq4) {
            view.k_scale_pages =
                Tensor(k_meta_.data(), DType::FP16, {kFq4MetaHalves, kPage, kKVH, physical_pages_});
            view.v_scale_pages =
                Tensor(v_meta_.data(), DType::FP16, {kFq4MetaHalves, kPage, kKVH, physical_pages_});
            view.quant_group = 32;
        }
        view.head_dim      = kD;
        view.num_kv_heads  = kKVH;
        view.dtype         = fq4 ? DType::I8 : DType::BF16;
        view.fractional_q4 = fq4;
    }

    Codec codec_;
    std::int32_t rows_;
    std::int32_t logical_pages_;
    std::int32_t physical_pages_;
    std::vector<std::int32_t> tables_host_;
    GuardedDeviceBuffer k_, v_, k_meta_, v_meta_, tables_;
};

inline int verify_bytes(const std::string& label, const CacheBytes& got,
                        const CacheBytes& expected) {
    int failures = verify_exact((label + " k codes").c_str(), got.k, expected.k);
    failures += verify_exact((label + " v codes").c_str(), got.v, expected.v);
    failures += verify_exact((label + " k meta").c_str(), got.k_meta, expected.k_meta);
    failures += verify_exact((label + " v meta").c_str(), got.v_meta, expected.v_meta);
    return failures;
}

// A2 of `count` tokens at positions [first, first + count) of one table row.
inline void append_a2(PagedCache& cache, std::int32_t row, const std::uint16_t* k,
                      const std::uint16_t* v, std::int32_t first, std::int32_t count) {
    std::vector<std::int32_t> positions(static_cast<std::size_t>(count));
    std::iota(positions.begin(), positions.end(), first);
    const std::size_t elements = static_cast<std::size_t>(kD) * kKVH * count;
    const DeviceBuffer dk      = to_device(std::vector<std::uint16_t>(k, k + elements));
    const DeviceBuffer dv      = to_device(std::vector<std::uint16_t>(v, v + elements));
    const DeviceBuffer dp      = to_device(positions);
    ops::gqa_kv_append(Tensor(dk.p, DType::BF16, {kD, kKVH, count}),
                       Tensor(dv.p, DType::BF16, {kD, kKVH, count}),
                       Tensor(dp.p, DType::I32, {count}), cache.row_view(row), nullptr);
    cuda_synchronize();
}

// Fills history [0, length) of one row through A2 in chunks and records the exact encoding.
inline void populate(PagedCache& cache, CacheBytes& expected, std::int32_t row, std::int32_t length,
                     std::uint64_t seed, float v_amplitude) {
    constexpr std::int32_t kChunk = 65536;
    std::vector<std::uint16_t> k, v;
    for (std::int32_t first = 0; first < length; first += kChunk) {
        const std::int32_t count   = std::min(kChunk, length - first);
        const std::size_t elements = static_cast<std::size_t>(kD) * kKVH * count;
        k.resize(elements);
        v.resize(elements);
        fill_bf16(k, seed * 1000003ULL + static_cast<std::uint64_t>(first), 1.7f);
        fill_bf16(v, seed * 1000033ULL + static_cast<std::uint64_t>(first), v_amplitude);
        append_a2(cache, row, k.data(), v.data(), first, count);
        for (std::int32_t t = 0; t < count; ++t) {
            for (std::int32_t head = 0; head < kKVH; ++head) {
                const std::size_t offset = (static_cast<std::size_t>(t) * kKVH + head) * kD;
                cache.encode_into(expected, row, first + t, head, &k[offset], &v[offset]);
            }
        }
    }
}

// Selected query columns: all for narrow calls, otherwise boundary columns and a stride.
inline std::vector<std::int32_t> selected_columns(std::int32_t valid) {
    std::vector<std::int32_t> columns;
    if (valid <= 96) {
        for (std::int32_t c = 0; c < valid; ++c) { columns.push_back(c); }
        return columns;
    }
    const std::int32_t stride = std::max(7, valid / 160);
    for (std::int32_t c = 0; c < valid; ++c) {
        if (c < 3 || c >= valid - 9 || c % stride == 0 || (c % 64) == 63 || (c % 64) == 0) {
            columns.push_back(c);
        }
    }
    return columns;
}

} // namespace ninfer::test::d128
