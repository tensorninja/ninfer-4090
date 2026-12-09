// sparse_gqa_attention public-contract correctness: an independent FP64 oracle over the
// explicitly gathered visible positions of the logical (decoded) cache, for every KV codec, the
// decode, verify and prefill-chunk forms, the fused append, selection edge cases, and CUDA Graph
// replay with new device values.

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/sparse_gqa_attention.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHeadDim     = 256;
constexpr std::int32_t kQHeads      = 16;
constexpr std::int32_t kKVHeads     = 2;
constexpr std::int32_t kGroupHeads  = 8;
constexpr std::int32_t kQuantGroup  = 64;
constexpr std::int32_t kQuantGroups = kHeadDim / kQuantGroup;
constexpr std::int32_t kPage        = kPagedKVPageSize;
constexpr std::int32_t kMaxGroups   = ops::kSparseGqaMaximumGroups;
constexpr std::int32_t kPoisonPages = 2;
constexpr float kScale              = 0.0625f;
constexpr std::uint16_t kCanary     = 0x7fc1u;
constexpr std::uint16_t kNaNBits    = 0x7fc0u;

// The two registered compute profiles. BF16 caches multiply BF16 operands; quantized caches
// multiply the decoded K/V and q (rotated with the cache) as FP16 operands. Both accumulate in
// FP32 and round once to BF16 after gating. The gated outputs of these inputs reach a few units,
// where the final BF16 rounding alone moves a value by up to 2^-8 of its binade, so the gross
// bound is that half-ulp plus the compute error, relative to the largest reference value.
constexpr ReductionCriterion kSparseBf16Criterion{
    /*relative_l2*/ 2.8e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 4.5e-3,
};
constexpr ReductionCriterion kSparseQuantizedCriterion{
    /*relative_l2*/ 3.15e-3,
    /*gross_absolute*/ 1.1e-3,
    /*gross_relative_to_max_reference*/ 4.5e-3,
};

struct Codec {
    const char* name;
    DType dtype;
    bool packed_k;
    bool packed_v;
    bool rotated;
    bool e8_root;

    [[nodiscard]] bool quantized() const { return dtype == DType::I8; }
    [[nodiscard]] std::int32_t k_row_bytes() const {
        if (!quantized()) return kHeadDim * 2;
        return e8_root ? kHeadDim / 4 : (packed_k ? kHeadDim / 2 : kHeadDim);
    }
    [[nodiscard]] std::int32_t v_row_bytes() const {
        if (!quantized()) return kHeadDim * 2;
        return packed_v ? kHeadDim / 2 : kHeadDim;
    }
    [[nodiscard]] const ReductionCriterion& criterion() const {
        return quantized() ? kSparseQuantizedCriterion : kSparseBf16Criterion;
    }
};

constexpr Codec kBf16{"bf16", DType::BF16, false, false, false, false};
constexpr Codec kInt8{"int8-g64", DType::I8, false, false, false, false};
constexpr Codec kRk8v4{"rk8v4", DType::I8, false, true, true, false};
constexpr Codec kRk4v4{"rk4v4", DType::I8, true, true, true, false};
constexpr Codec kRk2v4E8{"rk2v4-e8", DType::I8, false, true, true, true};
constexpr Codec kCodecs[] = {kBf16, kInt8, kRk8v4, kRk4v4, kRk2v4E8};

// ---------------------------------------------------------------------------------------------
// Deterministic inputs.

struct Rng {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::int32_t range(std::int32_t lo, std::int32_t hi) { // [lo, hi)
        return lo + static_cast<std::int32_t>(next() % static_cast<std::uint64_t>(hi - lo));
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
    }
};

float f16_bits_to_f32(std::uint16_t bits) {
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

// A positive normal FP16 scale near `value` (truncated mantissa; any FP16 value is a valid scale).
std::uint16_t f16_scale_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xff) - 127 + 15;
    return static_cast<std::uint16_t>((exp << 10) | ((bits >> 13) & 0x3ff));
}

std::int32_t round_even_to_i32(float value) {
    const float lower_f  = std::floor(value);
    const float fraction = value - lower_f;
    const auto lower     = static_cast<std::int32_t>(lower_f);
    if (fraction < 0.5f) return lower;
    if (fraction > 0.5f) return lower + 1;
    return (lower & 1) == 0 ? lower : lower + 1;
}

// E8 root codec value of one (root, radius/axis) pair, as specified in test_gqa_attention.cpp.
constexpr float kE8RadiusScale[16] = {0.0000f, 0.0992f, 0.1250f, 0.1575f, 0.1984f, 0.2500f,
                                      0.3150f, 0.3969f, 0.5000f, 0.6300f, 0.7937f, 1.0000f,
                                      1.2599f, 1.5874f, 2.0000f, 2.5198f};

void decode_e8_root(std::uint8_t root, std::uint8_t radius_axis, float* out) {
    const std::int32_t radius = radius_axis >> 4;
    std::int32_t vector[8]    = {};
    if (root < 112) {
        const std::int32_t pair = root / 4;
        std::int32_t index      = 0;
        for (std::int32_t first = 0; first < 8; ++first) {
            for (std::int32_t second = first + 1; second < 8; ++second, ++index) {
                if (index != pair) continue;
                vector[first]  = (root & 2) != 0 ? 4 : -4;
                vector[second] = (root & 1) != 0 ? 4 : -4;
            }
        }
    } else if (root < 240) {
        const std::int32_t signs = root - 112;
        std::int32_t negatives   = 0;
        for (std::int32_t d = 0; d < 7; ++d) {
            const bool positive = ((signs >> d) & 1) != 0;
            vector[d]           = positive ? 2 : -2;
            negatives += positive ? 0 : 1;
        }
        vector[7] = negatives % 2 == 0 ? 2 : -2;
    }
    const std::int32_t axis = radius_axis & 15;
    vector[axis / 2] += (axis & 1) != 0 ? -1 : 1;
    for (std::int32_t d = 0; d < 8; ++d) {
        out[d] = radius == 0 ? 0.0f
                             : static_cast<float>(round_even_to_i32(
                                   static_cast<float>(vector[d]) * kE8RadiusScale[radius]));
    }
}

// Exact natural-order Sylvester-Hadamard transform of each 64-element group scaled by 1/8.
void hadamard64_groups(double* values) {
    for (std::int32_t group = 0; group < kQuantGroups; ++group) {
        double* x = values + group * kQuantGroup;
        for (std::int32_t half = 1; half < kQuantGroup; half <<= 1) {
            for (std::int32_t base = 0; base < kQuantGroup; base += 2 * half) {
                for (std::int32_t i = base; i < base + half; ++i) {
                    const double a = x[i];
                    const double b = x[i + half];
                    x[i]           = a + b;
                    x[i + half]    = a - b;
                }
            }
        }
        for (std::int32_t i = 0; i < kQuantGroup; ++i) { x[i] *= 0.125; }
    }
}

// Logical value of one stored cache row: BF16 values, or each decoded code times its FP16 group
// scale (a packed nibble c is the midrise level 2c + 1), rotated back for a rotated codec.
void decode_row(const Codec& codec, bool key, const std::uint8_t* row, const std::uint8_t* scale_row,
                float* out) {
    if (!codec.quantized()) {
        for (std::int32_t d = 0; d < kHeadDim; ++d) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, row + 2 * d, sizeof(bits));
            out[d] = bf16_to_f32(bits);
        }
        return;
    }
    float scales[kQuantGroups];
    for (std::int32_t group = 0; group < kQuantGroups; ++group) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, scale_row + 2 * group, sizeof(bits));
        scales[group] = f16_bits_to_f32(bits);
    }
    double stored[kHeadDim];
    if (key && codec.e8_root) {
        for (std::int32_t block = 0; block < kHeadDim / 8; ++block) {
            float decoded[8];
            decode_e8_root(row[2 * block], row[2 * block + 1], decoded);
            for (std::int32_t i = 0; i < 8; ++i) {
                stored[8 * block + i] = static_cast<double>(decoded[i]) * scales[block / 8];
            }
        }
    } else if (key ? codec.packed_k : codec.packed_v) {
        for (std::int32_t d = 0; d < kHeadDim; ++d) {
            const std::int32_t nibble = (row[d / 2] >> (4 * (d % 2))) & 15;
            const std::int32_t code   = nibble >= 8 ? nibble - 16 : nibble;
            stored[d] = static_cast<double>(2 * code + 1) * scales[d / kQuantGroup];
        }
    } else {
        for (std::int32_t d = 0; d < kHeadDim; ++d) {
            stored[d] = static_cast<double>(static_cast<std::int8_t>(row[d])) * scales[d / kQuantGroup];
        }
    }
    if (codec.rotated) { hadamard64_groups(stored); }
    for (std::int32_t d = 0; d < kHeadDim; ++d) { out[d] = static_cast<float>(stored[d]); }
}

template <typename Body>
void parallel_for(std::size_t count, Body&& body) {
    const std::size_t workers =
        std::min<std::size_t>(std::max(1U, std::thread::hardware_concurrency()), std::max<std::size_t>(count, 1));
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (std::size_t w = 0; w < workers; ++w) {
        threads.emplace_back([&, w] {
            for (std::size_t i = w; i < count; i += workers) { body(i); }
        });
    }
    for (std::thread& thread : threads) { thread.join(); }
}

// ---------------------------------------------------------------------------------------------
// One paged layer: `data_pages` physical pages of random codes followed by kPoisonPages pages of
// all-ones bytes (NaN as BF16 values and as FP16 scales), with a [logical_pages, rows] block
// table. Every logical page a case must not read maps to a poison page.

class Pool {
public:
    Pool(const Codec& codec, std::int32_t data_pages, std::int32_t logical_pages, std::int32_t rows,
         std::uint64_t seed)
        : codec_(codec), data_pages_(data_pages), physical_pages_(data_pages + kPoisonPages),
          logical_pages_(logical_pages), rows_(rows),
          k_(plane_bytes(codec.k_row_bytes())), v_(plane_bytes(codec.v_row_bytes())),
          ks_(codec.quantized() ? plane_bytes(2 * kQuantGroups) : 0),
          vs_(codec.quantized() ? plane_bytes(2 * kQuantGroups) : 0),
          tables_(static_cast<std::size_t>(logical_pages) * rows, data_pages),
          dk_(k_.size()), dv_(v_.size()), dks_(std::max<std::size_t>(ks_.size(), 16)),
          dvs_(std::max<std::size_t>(vs_.size(), 16)), dt_(tables_.size() * sizeof(std::int32_t)) {
        randomize(seed);
        upload();
    }

    [[nodiscard]] std::int32_t data_pages() const { return data_pages_; }
    [[nodiscard]] std::int32_t logical_pages() const { return logical_pages_; }
    [[nodiscard]] std::int32_t rows() const { return rows_; }

    // Row r maps its first extents[r] logical pages to a random permutation of the data pages
    // (shared across rows) and every other logical page to a poison page.
    void map_rows(const std::vector<std::int32_t>& extents, std::uint64_t seed) {
        Rng rng{seed};
        std::vector<std::int32_t> perm(static_cast<std::size_t>(data_pages_));
        for (std::int32_t r = 0; r < rows_; ++r) {
            std::iota(perm.begin(), perm.end(), 0);
            for (std::int32_t i = data_pages_ - 1; i > 0; --i) {
                std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>(rng.range(0, i + 1))]);
            }
            for (std::int32_t l = 0; l < logical_pages_; ++l) {
                const bool mapped = l < extents[static_cast<std::size_t>(r)] && l < data_pages_;
                table(r, l)       = mapped ? perm[static_cast<std::size_t>(l)] : data_pages_ + (l & 1);
            }
        }
        upload_tables();
    }

    std::int32_t& table(std::int32_t row, std::int32_t logical) {
        return tables_[static_cast<std::size_t>(logical + logical_pages_ * row)];
    }

    void upload_tables() { dt_.copy_from_host(tables_.data(), tables_.size() * sizeof(std::int32_t)); }

    [[nodiscard]] PagedKVBatchLayerView view() {
        PagedKVBatchLayerView view;
        bind(view);
        view.block_tables = Tensor(dt_.p, DType::I32, {logical_pages_, rows_});
        return view;
    }

    [[nodiscard]] PagedKVLayerView row_view(std::int32_t row) {
        PagedKVLayerView view;
        bind(view);
        view.block_table = Tensor(static_cast<std::int32_t*>(dt_.p) + static_cast<std::ptrdiff_t>(logical_pages_) * row,
                                  DType::I32, {logical_pages_});
        return view;
    }

    // Copies the device planes back and re-derives the logical values of every data page.
    void download() {
        k_ = from_device<std::uint8_t>(dk_, k_.size());
        v_ = from_device<std::uint8_t>(dv_, v_.size());
        if (codec_.quantized()) {
            ks_ = from_device<std::uint8_t>(dks_, ks_.size());
            vs_ = from_device<std::uint8_t>(dvs_, vs_.size());
        }
        decode_logical();
    }

    [[nodiscard]] int compare_planes(const std::string& label, const Pool& other) const {
        int failures = verify_exact((label + " cache-k").c_str(), k_, other.k_);
        failures += verify_exact((label + " cache-v").c_str(), v_, other.v_);
        failures += verify_exact((label + " cache-k-scale").c_str(), ks_, other.ks_);
        failures += verify_exact((label + " cache-v-scale").c_str(), vs_, other.vs_);
        return failures;
    }

    // Logical K or V row of (table row, position, KV head). The oracle never reads a poison page.
    [[nodiscard]] const float* logical(bool key, std::int32_t row, std::int32_t position,
                                       std::int32_t kvh) const {
        const std::int32_t page =
            tables_[static_cast<std::size_t>(position / kPage + logical_pages_ * row)];
        if (page >= data_pages_) { throw std::logic_error("oracle reads an unmapped position"); }
        const std::size_t index =
            (static_cast<std::size_t>(page * kKVHeads + kvh) * kPage + static_cast<std::size_t>(position % kPage)) *
            kHeadDim;
        return (key ? lk_ : lv_).data() + index;
    }

private:
    [[nodiscard]] std::size_t plane_bytes(std::int32_t row_bytes) const {
        return static_cast<std::size_t>(row_bytes) * kPage * kKVHeads * static_cast<std::size_t>(physical_pages_);
    }

    [[nodiscard]] std::size_t row_offset(std::int32_t row_bytes, std::int32_t page, std::int32_t kvh,
                                         std::int32_t offset) const {
        return static_cast<std::size_t>(row_bytes) *
               (static_cast<std::size_t>(offset) + kPage * (static_cast<std::size_t>(kvh) + kKVHeads * static_cast<std::size_t>(page)));
    }

    // Data pages hold random rows whose logical values have a standard deviation near 2 (K) and
    // 1 (V); poison pages hold all-ones bytes.
    void randomize(std::uint64_t seed) {
        const std::size_t data_rows = static_cast<std::size_t>(data_pages_) * kKVHeads * kPage;
        const std::int32_t kb = codec_.k_row_bytes(), vb = codec_.v_row_bytes();
        std::fill(k_.begin() + static_cast<std::ptrdiff_t>(data_rows * kb), k_.end(), 0xff);
        std::fill(v_.begin() + static_cast<std::ptrdiff_t>(data_rows * vb), v_.end(), 0xff);
        if (codec_.quantized()) {
            std::fill(ks_.begin() + static_cast<std::ptrdiff_t>(data_rows * 8), ks_.end(), 0xff);
            std::fill(vs_.begin() + static_cast<std::ptrdiff_t>(data_rows * 8), vs_.end(), 0xff);
        }
        const float k_scale = codec_.e8_root ? 0.8f : (codec_.packed_k ? 0.22f : 0.0275f);
        const float v_scale = codec_.packed_v ? 0.11f : 0.0137f;
        parallel_for(data_rows, [&](std::size_t row) {
            Rng rng{seed * 0x100000001b3ULL + row};
            std::uint8_t* k = k_.data() + row * static_cast<std::size_t>(kb);
            std::uint8_t* v = v_.data() + row * static_cast<std::size_t>(vb);
            if (!codec_.quantized()) {
                for (std::int32_t d = 0; d < kHeadDim; ++d) {
                    const std::uint16_t kbits = f32_to_bf16(rng.uniform(-3.5f, 3.5f));
                    const std::uint16_t vbits = f32_to_bf16(rng.uniform(-1.75f, 1.75f));
                    std::memcpy(k + 2 * d, &kbits, 2);
                    std::memcpy(v + 2 * d, &vbits, 2);
                }
                return;
            }
            for (std::int32_t i = 0; i < kb; ++i) {
                k[i] = codec_.e8_root && i % 2 == 0 ? static_cast<std::uint8_t>(rng.range(0, 240))
                       : !codec_.packed_k && !codec_.e8_root
                           ? static_cast<std::uint8_t>(static_cast<std::int8_t>(rng.range(-127, 128)))
                           : static_cast<std::uint8_t>(rng.range(0, 256));
            }
            for (std::int32_t i = 0; i < vb; ++i) {
                v[i] = codec_.packed_v ? static_cast<std::uint8_t>(rng.range(0, 256))
                                       : static_cast<std::uint8_t>(static_cast<std::int8_t>(rng.range(-127, 128)));
            }
            for (std::int32_t g = 0; g < kQuantGroups; ++g) {
                const std::uint16_t ksb = f16_scale_bits(k_scale * rng.uniform(0.7f, 1.3f));
                const std::uint16_t vsb = f16_scale_bits(v_scale * rng.uniform(0.7f, 1.3f));
                std::memcpy(ks_.data() + row * 8 + 2 * g, &ksb, 2);
                std::memcpy(vs_.data() + row * 8 + 2 * g, &vsb, 2);
            }
        });
        decode_logical();
    }

    void decode_logical() {
        const std::size_t data_rows = static_cast<std::size_t>(data_pages_) * kKVHeads * kPage;
        lk_.resize(data_rows * kHeadDim);
        lv_.resize(data_rows * kHeadDim);
        parallel_for(data_rows, [&](std::size_t row) {
            // Plane row index (offset + 64 * (kvh + 2 * page)) equals the logical-table index.
            const std::uint8_t* ks = codec_.quantized() ? ks_.data() + row * 8 : nullptr;
            const std::uint8_t* vs = codec_.quantized() ? vs_.data() + row * 8 : nullptr;
            decode_row(codec_, true, k_.data() + row * static_cast<std::size_t>(codec_.k_row_bytes()), ks,
                       lk_.data() + row * kHeadDim);
            decode_row(codec_, false, v_.data() + row * static_cast<std::size_t>(codec_.v_row_bytes()), vs,
                       lv_.data() + row * kHeadDim);
        });
    }

    void upload() {
        dk_.copy_from_host(k_.data(), k_.size());
        dv_.copy_from_host(v_.data(), v_.size());
        if (codec_.quantized()) {
            dks_.copy_from_host(ks_.data(), ks_.size());
            dvs_.copy_from_host(vs_.data(), vs_.size());
        }
        upload_tables();
    }

    template <typename View>
    void bind(View& view) {
        const DType k_dtype = !codec_.quantized()                   ? DType::BF16
                              : (codec_.packed_k || codec_.e8_root) ? DType::U8
                                                                     : DType::I8;
        const DType v_dtype = !codec_.quantized() ? DType::BF16 : (codec_.packed_v ? DType::U8 : DType::I8);
        const std::int32_t k_elements = codec_.quantized() ? codec_.k_row_bytes() : kHeadDim;
        const std::int32_t v_elements = codec_.quantized() ? codec_.v_row_bytes() : kHeadDim;
        view.k_pages = Tensor(dk_.p, k_dtype, {k_elements, kPage, kKVHeads, physical_pages_});
        view.v_pages = Tensor(dv_.p, v_dtype, {v_elements, kPage, kKVHeads, physical_pages_});
        if (codec_.quantized()) {
            view.k_scale_pages = Tensor(dks_.p, DType::FP16, {kQuantGroups, kPage, kKVHeads, physical_pages_});
            view.v_scale_pages = Tensor(dvs_.p, DType::FP16, {kQuantGroups, kPage, kKVHeads, physical_pages_});
            view.quant_group   = kQuantGroup;
        }
        view.head_dim     = kHeadDim;
        view.num_kv_heads = kKVHeads;
        view.dtype        = codec_.dtype;
        view.packed_v     = codec_.packed_v;
        view.rotate_k     = codec_.rotated;
        view.rotate_v     = codec_.rotated;
        view.packed_k     = codec_.packed_k;
        view.e8_root      = codec_.e8_root;
    }

    Codec codec_;
    std::int32_t data_pages_;
    std::int32_t physical_pages_;
    std::int32_t logical_pages_;
    std::int32_t rows_;
    std::vector<std::uint8_t> k_, v_, ks_, vs_;
    std::vector<std::int32_t> tables_;
    std::vector<float> lk_, lv_;
    DeviceBuffer dk_, dv_, dks_, dvs_, dt_;
};

// ---------------------------------------------------------------------------------------------
// One call's host inputs.

struct Batch {
    std::int32_t T = 1;
    std::int32_t B = 1;
    bool masked    = false;
    std::vector<std::int32_t> positions, valid, rows, ids, counts;
    std::vector<std::uint16_t> q, gate;

    [[nodiscard]] std::int32_t limit(std::int32_t b) const {
        if (!masked) return T;
        const std::int32_t n = valid[static_cast<std::size_t>(b)];
        return n < T ? std::max(n, 0) : T;
    }
    [[nodiscard]] std::size_t column(std::int32_t t, std::int32_t b) const {
        return static_cast<std::size_t>(t + T * b);
    }
};

// Sorted distinct groups in [0, C): all of them when C <= n, else n groups drawn mostly from the
// lane's hot set so neighbouring queries overlap as real selections do.
std::vector<std::int32_t> pick_groups(Rng& rng, std::int32_t C, std::int32_t n,
                                      const std::vector<std::int32_t>& hot) {
    std::vector<std::int32_t> groups;
    if (n >= C) {
        groups.resize(static_cast<std::size_t>(C));
        std::iota(groups.begin(), groups.end(), 0);
        return groups;
    }
    for (const std::int32_t h : hot) {
        if (h < C && rng.range(0, 4) != 0) groups.push_back(h);
    }
    while (true) {
        std::sort(groups.begin(), groups.end());
        groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
        if (static_cast<std::int32_t>(groups.size()) >= n) break;
        const std::int32_t missing = n - static_cast<std::int32_t>(groups.size()) + 8;
        for (std::int32_t i = 0; i < missing; ++i) groups.push_back(rng.range(0, C));
    }
    for (std::size_t i = groups.size() - 1; i > 0; --i) {
        std::swap(groups[i], groups[static_cast<std::size_t>(rng.range(0, static_cast<std::int32_t>(i) + 1))]);
    }
    groups.resize(static_cast<std::size_t>(n));
    std::sort(groups.begin(), groups.end());
    return groups;
}

// Selection modes. Every mode keeps entries [0, count) non-decreasing; entries beyond count are
// valid-looking garbage the Op must not read.
enum Mode : std::int32_t {
    Full,             // min(512, C) distinct groups
    LeadingPadding,   // -1 entries before the groups
    Duplicates,       // adjacent repeated groups
    FutureGroups,     // groups >= C, including the tail group C itself
    Short,            // fewer than 512 entries
    Empty,            // count 0: the tail alone (J empty when p + 1 is a multiple of four)
    NegativeCount,    // count < 0, read as 0
    OversizedCount,   // count > 512, read as 512
    kModes
};

void make_selection(Rng& rng, std::int32_t p, Mode mode, const std::vector<std::int32_t>& hot,
                    std::int32_t* ids, std::int32_t& count) {
    const std::int32_t C = (p + 1) / 4;
    for (std::int32_t i = 0; i < kMaxGroups; ++i) { ids[i] = C > 0 ? rng.range(0, C) : 0; }
    const std::vector<std::int32_t> picked = pick_groups(rng, C, std::min(kMaxGroups, C), hot);
    std::vector<std::int32_t> list;
    switch (mode) {
    case LeadingPadding:
        list = {-1, -1, -1};
        list.insert(list.end(), picked.begin(), picked.end());
        break;
    case Duplicates:
        for (std::size_t i = 0; i < picked.size(); ++i) {
            list.push_back(picked[i]);
            if (i % 5 == 0) list.push_back(picked[i]);
            if (i % 11 == 0) list.push_back(picked[i]);
        }
        break;
    case FutureGroups:
        list.assign(picked.begin(), picked.begin() + std::min<std::ptrdiff_t>(picked.size(), 500));
        for (const std::int32_t g : {C, C, C + 1, C + 9, C + 100000}) list.push_back(g);
        break;
    case Short:
        list.assign(picked.begin(), picked.begin() + std::min<std::ptrdiff_t>(picked.size(), 37));
        break;
    case Empty:
    case NegativeCount: break;
    default: list = picked; break;
    }
    if (list.size() > static_cast<std::size_t>(kMaxGroups)) list.resize(kMaxGroups);
    std::copy(list.begin(), list.end(), ids);
    count = static_cast<std::int32_t>(list.size());
    if (mode == NegativeCount) count = -5;
    if (mode == OversizedCount && count == kMaxGroups) count = 1000;
}

// Columns of lane b sit at consecutive positions ending at last[b] (for the final column).
// Invalid columns hold poison: NaN q/gate, an out-of-range position and garbage selections.
Batch make_batch(std::int32_t T, std::int32_t B, const std::vector<std::int32_t>& last,
                 const std::vector<std::int32_t>& valid, const std::vector<std::int32_t>& rows,
                 bool edges, std::uint64_t seed) {
    Batch batch;
    batch.T      = T;
    batch.B      = B;
    batch.masked = !valid.empty();
    batch.valid  = valid;
    batch.rows   = rows;
    const std::size_t columns = static_cast<std::size_t>(T) * B;
    batch.positions.assign(columns, 1 << 30);
    batch.counts.assign(columns, 777);
    batch.ids.assign(columns * kMaxGroups, 12345);
    batch.q.assign(columns * kQHeads * kHeadDim, kNaNBits);
    batch.gate.assign(columns * kQHeads * kHeadDim, kNaNBits);
    for (std::int32_t b = 0; b < B; ++b) {
        Rng lane{seed * 7919 + static_cast<std::uint64_t>(b)};
        const std::int32_t max_groups = (last[static_cast<std::size_t>(b)] + 1) / 4;
        std::vector<std::int32_t> hot(1024);
        for (std::int32_t& h : hot) h = max_groups > 0 ? lane.range(0, max_groups) : 0;
        const std::int32_t n = batch.limit(b);
        std::vector<std::size_t> live;
        for (std::int32_t t = 0; t < n; ++t) live.push_back(batch.column(t, b));
        parallel_for(live.size(), [&](std::size_t i) {
            const std::size_t col = live[i];
            const auto t          = static_cast<std::int32_t>(col) - T * b;
            Rng rng{seed * 0x9e3779b1ULL + col * 131 + 17};
            const std::int32_t p = last[static_cast<std::size_t>(b)] - (T - 1) + t;
            batch.positions[col] = p;
            const Mode mode = edges ? static_cast<Mode>(rng.range(0, kModes)) : Full;
            make_selection(rng, p, mode, hot, batch.ids.data() + col * kMaxGroups, batch.counts[col]);
            for (std::int32_t e = 0; e < kQHeads * kHeadDim; ++e) {
                batch.q[col * kQHeads * kHeadDim + e]    = f32_to_bf16(rng.uniform(-1.75f, 1.75f));
                batch.gate[col * kQHeads * kHeadDim + e] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
            }
        });
    }
    return batch;
}

// The visible set J of one valid column, straight from the contract: selected groups are a set
// (negative, incomplete or future entries contribute nothing), plus the tail positions <= p.
std::vector<std::int32_t> visible_positions(const Batch& batch, std::size_t col) {
    const std::int32_t p = batch.positions[col];
    const std::int32_t C = (p + 1) / 4;
    const std::int32_t n = std::clamp(batch.counts[col], 0, kMaxGroups);
    std::vector<std::int32_t> groups;
    for (std::int32_t i = 0; i < n; ++i) {
        const std::int32_t g = batch.ids[col * kMaxGroups + static_cast<std::size_t>(i)];
        if (g >= 0 && g < C) groups.push_back(g);
    }
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
    std::vector<std::int32_t> positions;
    for (const std::int32_t g : groups) {
        for (std::int32_t c = 0; c < 4; ++c) positions.push_back(4 * g + c);
    }
    for (std::int32_t c = 0; c < 3 && 4 * C + c <= p; ++c) positions.push_back(4 * C + c);
    return positions;
}

// FP64 attention of one column over J, gated: out[d + 256 * h].
struct LocalKV {
    const std::vector<float>& k;
    const std::vector<float>& v;
    int prefix, first;
};

void oracle_column(const Pool& pool, const Batch& batch, std::size_t col, std::int32_t row,
                   const std::vector<std::int32_t>& J, double* out,
                   const LocalKV* local = nullptr) {
    std::vector<const float*> keys(J.size()), values(J.size());
    std::vector<double> weights(J.size());
    double q[kHeadDim];
    double acc[kHeadDim];
    for (std::int32_t kvh = 0; kvh < kKVHeads; ++kvh) {
        for (std::size_t j = 0; j < J.size(); ++j) {
            if (local && J[j] >= local->prefix) {
                auto offset = ((local->first + J[j] - local->prefix) * kKVHeads + kvh) * kHeadDim;
                keys[j]     = local->k.data() + offset;
                values[j]   = local->v.data() + offset;
                continue;
            }
            keys[j]   = pool.logical(true, row, J[j], kvh);
            values[j] = pool.logical(false, row, J[j], kvh);
        }
        for (std::int32_t local = 0; local < kGroupHeads; ++local) {
            const std::int32_t h    = kvh * kGroupHeads + local;
            const std::size_t base = (col * kQHeads + static_cast<std::size_t>(h)) * kHeadDim;
            for (std::int32_t d = 0; d < kHeadDim; ++d) q[d] = bf16_to_f32(batch.q[base + d]);
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < J.size(); ++j) {
                double dot = 0.0;
                for (std::int32_t d = 0; d < kHeadDim; ++d) dot += q[d] * keys[j][d];
                weights[j] = dot * static_cast<double>(kScale);
                maximum    = std::max(maximum, weights[j]);
            }
            double sum = 0.0;
            for (double& w : weights) {
                w = std::exp(w - maximum);
                sum += w;
            }
            std::fill(acc, acc + kHeadDim, 0.0);
            for (std::size_t j = 0; j < J.size(); ++j) {
                for (std::int32_t d = 0; d < kHeadDim; ++d) acc[d] += weights[j] * values[j][d];
            }
            for (std::int32_t d = 0; d < kHeadDim; ++d) {
                const double g = bf16_to_f32(batch.gate[base + d]);
                out[h * kHeadDim + d] = acc[d] / sum / (1.0 + std::exp(-g));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Device inputs of one Batch shape.

struct DeviceBatch {
    std::int32_t T, B;
    DeviceBuffer q, gate, positions, valid, rows, ids, counts, workspace_buffer;
    GuardedDeviceBuffer out;
    WorkspaceArena workspace;

    explicit DeviceBatch(const Batch& batch)
        : T(batch.T), B(batch.B), q(batch.q.size() * 2), gate(batch.gate.size() * 2),
          positions(batch.positions.size() * 4), valid(static_cast<std::size_t>(batch.B) * 4),
          rows(static_cast<std::size_t>(batch.B) * 4), ids(batch.ids.size() * 4),
          counts(batch.counts.size() * 4),
          workspace_buffer(std::max<std::size_t>(
              ops::sparse_gqa_attention_workspace_capacity_bytes(batch.B, batch.T, batch.T), 256)),
          out(batch.q.size() * 2),
          workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes}) {
        upload(batch);
    }

    void upload(const Batch& batch) {
        q.copy_from_host(batch.q.data(), batch.q.size() * 2);
        gate.copy_from_host(batch.gate.data(), batch.gate.size() * 2);
        positions.copy_from_host(batch.positions.data(), batch.positions.size() * 4);
        if (batch.masked) valid.copy_from_host(batch.valid.data(), batch.valid.size() * 4);
        rows.copy_from_host(batch.rows.data(), batch.rows.size() * 4);
        ids.copy_from_host(batch.ids.data(), batch.ids.size() * 4);
        counts.copy_from_host(batch.counts.data(), batch.counts.size() * 4);
        const std::vector<std::uint16_t> canary(batch.q.size(), kCanary);
        out.copy_from_host(canary.data(), canary.size() * 2);
        // Pageable copies may still be in flight on the legacy stream, which a non-blocking
        // stream does not order against.
        cuda_synchronize();
    }

    void call(const Batch& batch, Pool& pool, const Tensor& k, const Tensor& v, cudaStream_t stream,
              float scale = kScale) {
        const Tensor tq(q.p, DType::BF16, {kHeadDim, kQHeads, T, B});
        const Tensor tg(gate.p, DType::BF16, {kHeadDim, kQHeads, T, B});
        Tensor tout(out.data(), DType::BF16, {kHeadDim, kQHeads, T, B});
        ops::sparse_gqa_attention(tq, tg, k, v, Tensor(positions.p, DType::I32, {T, B}),
                                  batch.masked ? Tensor(valid.p, DType::I32, {B}) : Tensor{},
                                  Tensor(rows.p, DType::I32, {B}),
                                  Tensor(ids.p, DType::I32, {kMaxGroups, T, B}),
                                  Tensor(counts.p, DType::I32, {T, B}), scale, pool.view(), workspace,
                                  tout, stream);
    }
};

// Sampled valid columns against the oracle (all columns when T*B is small), exact +0 for empty J
// and invalid columns, and no unwritten output anywhere.
int check_output(const std::string& label, const Codec& codec, const Pool& pool, const Batch& batch,
                 DeviceBatch& device) {
    const std::size_t column_elements = static_cast<std::size_t>(kQHeads) * kHeadDim;
    std::vector<std::uint16_t> got(batch.q.size());
    device.out.copy_to_host(got.data(), got.size() * 2);
    int failures = device.out.verify_guards(label + " output");

    std::size_t canaries = 0, nonzero_invalid = 0, nonzero_empty = 0;
    std::vector<std::size_t> sampled;
    Rng rng{0x5eedULL + static_cast<std::uint64_t>(batch.T) * 31 + static_cast<std::uint64_t>(batch.B)};
    for (std::int32_t b = 0; b < batch.B; ++b) {
        const std::int32_t n = batch.limit(b);
        for (std::int32_t t = 0; t < batch.T; ++t) {
            const std::size_t col = batch.column(t, b);
            const std::uint16_t* o = got.data() + col * column_elements;
            canaries += static_cast<std::size_t>(std::count(o, o + column_elements, kCanary));
            if (t >= n) {
                nonzero_invalid += static_cast<std::size_t>(
                    std::count_if(o, o + column_elements, [](std::uint16_t x) { return x != 0; }));
                continue;
            }
            const bool take = batch.T <= 64 || t < 8 || t >= n - 8 || rng.range(0, batch.T) < 32;
            if (take) sampled.push_back(col);
        }
    }
    std::vector<std::vector<std::int32_t>> visible(sampled.size());
    std::vector<double> reference(sampled.size() * column_elements, 0.0);
    parallel_for(sampled.size(), [&](std::size_t i) {
        const std::size_t col = sampled[i];
        const std::int32_t b  = static_cast<std::int32_t>(col) / batch.T;
        visible[i]            = visible_positions(batch, col);
        if (!visible[i].empty()) {
            oracle_column(pool, batch, col, batch.rows[static_cast<std::size_t>(b)], visible[i],
                          reference.data() + i * column_elements);
        }
    });
    std::vector<double> actual;
    std::vector<double> expected;
    actual.reserve(reference.size());
    expected.reserve(reference.size());
    std::size_t empty_columns = 0;
    for (std::size_t i = 0; i < sampled.size(); ++i) {
        const std::uint16_t* o = got.data() + sampled[i] * column_elements;
        if (visible[i].empty()) {
            ++empty_columns;
            nonzero_empty += static_cast<std::size_t>(
                std::count_if(o, o + column_elements, [](std::uint16_t x) { return x != 0; }));
            continue;
        }
        for (std::size_t e = 0; e < column_elements; ++e) {
            actual.push_back(bf16_to_f32(o[e]));
            expected.push_back(reference[i * column_elements + e]);
        }
    }
    if (canaries != 0) {
        std::cerr << label << ": " << canaries << " output values were not written\n";
        ++failures;
    }
    if (nonzero_invalid != 0) {
        std::cerr << label << ": invalid columns are not exact +0 (" << nonzero_invalid << ")\n";
        ++failures;
    }
    if (nonzero_empty != 0) {
        std::cerr << label << ": empty-J columns are not exact +0 (" << nonzero_empty << ")\n";
        ++failures;
    }
    if (!actual.empty()) {
        failures += verify_reduction(label + " (" + std::to_string(sampled.size() - empty_columns) +
                                         " columns)",
                                     actual, expected, codec.criterion());
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------
// Cases.

// 4096 runs one span from position 0 across the 2048-token dense limit.
constexpr std::int32_t kContexts[] = {100, 2048, 2051, 4096, 9000, 70000};
constexpr std::int32_t kWidths[]   = {1, 4, 257, 4096};
constexpr std::int32_t kMaxContext = 70000;
constexpr std::int32_t kRows       = 10; // row 0 is a decoy; lanes use rows 1..8 out of order

// Every codec x context x lanes {1, 8} x width {1, 4, 257, 4096} with width <= context. Lane b's
// final column sits at context - 1 - 3b so lanes cover every p mod 4; the masked form is used
// for widths 4 and 257 with short and empty rows.
int run_attention_matrix() {
    int failures = 0;
    const std::int32_t data_pages    = (kMaxContext + kPage - 1) / kPage;
    const std::int32_t logical_pages = data_pages + 1;
    for (const Codec& codec : kCodecs) {
        Pool pool(codec, data_pages, logical_pages, kRows, 0xc0dec + static_cast<std::uint64_t>(codec.dtype) +
                                                              (codec.packed_k ? 7 : 0) + (codec.e8_root ? 13 : 0) +
                                                              (codec.rotated ? 29 : 0));
        for (const std::int32_t context : kContexts) {
            for (const std::int32_t B : {1, 8}) {
                std::vector<std::int32_t> last(static_cast<std::size_t>(B)), rows(static_cast<std::size_t>(B));
                std::vector<std::int32_t> extents(kRows, 0);
                for (std::int32_t b = 0; b < B; ++b) {
                    last[static_cast<std::size_t>(b)] = context - 1 - 3 * b;
                    rows[static_cast<std::size_t>(b)] = kRows - 1 - b;
                    extents[static_cast<std::size_t>(kRows - 1 - b)] = (context - 3 * b + kPage - 1) / kPage;
                }
                pool.map_rows(extents, static_cast<std::uint64_t>(context) * 3 + static_cast<std::uint64_t>(B));
                for (const std::int32_t T : kWidths) {
                    if (T > context - 3 * (B - 1)) continue;
                    std::vector<std::int32_t> valid;
                    if (T == 4 || T == 257) {
                        for (std::int32_t b = 0; b < B; ++b) {
                            const std::int32_t pick[] = {T, T - 1, T + 5, 1, 0, T / 2, T, T - 3};
                            valid.push_back(B == 1 ? T - 1 : pick[b % 8]);
                        }
                    }
                    const Batch batch = make_batch(T, B, last, valid, rows, /*edges*/ true,
                                                   static_cast<std::uint64_t>(context) * 101 + T * 7 + B);
                    DeviceBatch device(batch);
                    device.call(batch, pool, Tensor{}, Tensor{}, nullptr);
                    cuda_synchronize();
                    const std::string label = std::string("sparse_gqa ") + codec.name + " ctx=" +
                                              std::to_string(context) + " B=" + std::to_string(B) +
                                              " T=" + std::to_string(T) + (batch.masked ? " masked" : "");
                    failures += check_output(label, codec, pool, batch, device);
                }
            }
        }
    }
    return failures;
}

// The fused append writes exactly what gqa_kv_append writes for every valid column and nothing
// else, and the attention sees the appended rows.
int run_append_cases() {
    int failures = 0;
    constexpr std::int32_t kLanePages = 4;
    constexpr std::int32_t B          = 3;
    for (const Codec& codec : kCodecs) {
        for (const std::int32_t T : {1, 4}) {
            const std::uint64_t seed = 0xa99e + static_cast<std::uint64_t>(T);
            Pool fused(codec, B * kLanePages, kLanePages + 1, B + 1, seed);
            Pool split(codec, B * kLanePages, kLanePages + 1, B + 1, seed);
            for (Pool* pool : {&fused, &split}) {
                // Row 0 is all poison; row r owns data pages [(r - 1) * 4, r * 4) in reverse order.
                for (std::int32_t r = 0; r <= B; ++r) {
                    for (std::int32_t l = 0; l <= kLanePages; ++l) {
                        pool->table(r, l) = r == 0 || l == kLanePages
                                                ? B * kLanePages + (l & 1)
                                                : (r - 1) * kLanePages + (kLanePages - 1 - l);
                    }
                }
                pool->upload_tables();
            }
            const std::vector<std::int32_t> last  = T == 1 ? std::vector<std::int32_t>{200, 3, 77}
                                                           : std::vector<std::int32_t>{132, 65, 255};
            const std::vector<std::int32_t> valid = T == 1 ? std::vector<std::int32_t>{}
                                                           : std::vector<std::int32_t>{4, 2, 0};
            const std::vector<std::int32_t> rows{2, 3, 1};
            Batch batch = make_batch(T, B, last, valid, rows, true, seed);
            // A masked lane's valid columns end before `last`; re-derive J only from positions.
            DeviceBatch device(batch);

            const std::size_t kv_elements = static_cast<std::size_t>(kHeadDim) * kKVHeads * T * B;
            std::vector<std::uint16_t> k(kv_elements), v(kv_elements);
            Rng rng{seed + 1};
            for (std::size_t i = 0; i < kv_elements; ++i) {
                k[i] = f32_to_bf16(rng.uniform(-3.5f, 3.5f));
                v[i] = f32_to_bf16(rng.uniform(-1.75f, 1.75f));
            }
            // One zero group exercises a zero scale.
            for (std::int32_t d = 0; d < kQuantGroup; ++d) k[static_cast<std::size_t>(d)] = 0;
            const DeviceBuffer dk = to_device(k);
            const DeviceBuffer dv = to_device(v);
            device.call(batch, fused, Tensor(dk.p, DType::BF16, {kHeadDim, kKVHeads, T, B}),
                        Tensor(dv.p, DType::BF16, {kHeadDim, kKVHeads, T, B}), nullptr);
            for (std::int32_t b = 0; b < B; ++b) {
                const std::int32_t n = batch.limit(b);
                if (n == 0) continue;
                const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(kHeadDim) * kKVHeads * T * b;
                ops::gqa_kv_append(
                    Tensor(static_cast<std::uint16_t*>(dk.p) + offset, DType::BF16, {kHeadDim, kKVHeads, n}),
                    Tensor(static_cast<std::uint16_t*>(dv.p) + offset, DType::BF16, {kHeadDim, kKVHeads, n}),
                    Tensor(static_cast<std::int32_t*>(device.positions.p) + T * b, DType::I32, {n}),
                    split.row_view(rows[static_cast<std::size_t>(b)]), nullptr);
            }
            cuda_synchronize();
            fused.download();
            split.download();
            const std::string label = std::string("sparse_gqa append ") + codec.name + " T=" + std::to_string(T);
            failures += fused.compare_planes(label, split);
            failures += check_output(label, codec, fused, batch, device);
        }
    }
    return failures;
}

// One instantiated graph replays with new positions, selections, valid counts and table rows.
int run_graph_cases() {
    int failures = 0;
    constexpr std::int32_t context    = 9000;
    const std::int32_t data_pages     = (context + kPage - 1) / kPage;
    for (const Codec* codec : {&kBf16, &kRk4v4, &kRk2v4E8}) {
        Pool pool(*codec, data_pages, data_pages + 1, kRows, 0x9a9f);
        std::vector<std::int32_t> extents(kRows, data_pages);
        extents[0] = 0;
        pool.map_rows(extents, 0x7ab1e);
        for (const std::int32_t T : {1, 4, 257}) {
            constexpr std::int32_t B = 8;
            std::vector<std::int32_t> last_a, last_b, rows_a, rows_b, valid_a, valid_b;
            for (std::int32_t b = 0; b < B; ++b) {
                last_a.push_back(context - 1 - 5 * b);
                last_b.push_back(T + 300 + 977 * b);
                rows_a.push_back(1 + b);
                rows_b.push_back(kRows - 1 - b);
                valid_a.push_back(T);
                valid_b.push_back((b * 3) % (T + 1));
            }
            const bool masked = T > 1;
            const Batch first  = make_batch(T, B, last_a, masked ? valid_a : std::vector<std::int32_t>{},
                                            rows_a, true, 0x6a + T);
            const Batch second = make_batch(T, B, last_b, masked ? valid_b : std::vector<std::int32_t>{},
                                            rows_b, true, 0x6b + T);
            DeviceBatch device(first);
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
            cudaGraph_t graph     = nullptr;
            cudaGraphExec_t exec  = nullptr;
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
            device.call(first, pool, Tensor{}, Tensor{}, stream);
            cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
            cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            const std::string label = std::string("sparse_gqa graph ") + codec->name + " T=" + std::to_string(T);
            for (const Batch* batch : {&first, &second}) {
                device.upload(*batch);
                cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
                cuda_synchronize(stream);
                failures += check_output(label + (batch == &first ? " capture values" : " replay values"),
                                         *codec, pool, *batch, device);
            }
            cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
            cuda_check(cudaGraphDestroy(graph), "destroy graph");
            cuda_check(cudaStreamDestroy(stream), "destroy stream");
        }
    }
    return failures;
}

int branch_cases() {
    using enum DType;
    const std::vector<int> seg{0, 3, 3, 11, 14, 1, 15, 8};
    constexpr int N = 23;
    auto sg         = to_device(seg);
    int fail        = 0;
    for (auto& codec : kCodecs)
        for (int prefix : {0, 63, 2049}) {
            const int pages = (prefix + 11 + 63) / 64;
            Pool pool(codec, pages, pages, 2, 41), preserved(codec, pages, pages, 2, 41);
            for (auto* p : {&pool, &preserved}) p->map_rows({0, pages}, 11);
            Batch b = make_batch(N, 1, {N - 1}, {}, {1}, false, 11);
            Rng rng{34};
            std::vector<float> k(N * 512), v(N * 512);
            for (auto* vec : {&k, &v})
                for (auto& x : *vec) x = bf16_to_f32(f32_to_bf16(rng.uniform(-1, 1)));
            auto kd = to_device_bf16(k), vd = to_device_bf16(v);
            for (int s = 0; s < 4; ++s)
                for (int j = 0; j < seg[2 * s + 1]; ++j) {
                    int t = seg[2 * s] + j, p = b.positions[t] = prefix + j;
                    // Make the last selected group straddle the state boundary; duplicates,
                    // masked/future groups, empty softmax and all three remainders also occur.
                    if (j % 4 == 1)
                        make_selection(rng, p, Duplicates, {}, &b.ids[t * 512], b.counts[t]);
                    else {
                        int n = 0;
                        for (int g = std::max(0, (p + 1) / 4 - 512); g < (p + 1) / 4; ++g)
                            b.ids[512 * t + n++] = g;
                        b.counts[t] = j == 7 ? 0 : n;
                    }
                }
            DeviceBatch d(b);
            DeviceBuffer result(N * 4096 * 2);
            WorkspaceArena ws(std::max<size_t>(
                256,
                ops::sparse_gqa_attention_segmented_workspace_capacity_bytes(codec.dtype, N, N)));
            auto branch = [&](int f, int n, const Tensor& pairs, void* outptr) {
                Tensor out(outptr, BF16, {256, 16, n});
                ops::sparse_gqa_attention_segmented(
                    {(uint16_t*)d.q.p + f * 4096, BF16, {256, 16, n}},
                    {(uint16_t*)d.gate.p + f * 4096, BF16, {256, 16, n}},
                    {(uint16_t*)kd.p + f * 512, BF16, {256, 2, n}},
                    {(uint16_t*)vd.p + f * 512, BF16, {256, 2, n}}, pairs, {d.rows.p, I32, {1}},
                    prefix, {(int*)d.ids.p + f * 512, I32, {512, n}},
                    {(int*)d.counts.p + f, I32, {n}}, kScale, pool.view(), ws, out, nullptr);
            };
            branch(0, N, {sg.p, I32, {2, 4}}, result.p);
            auto got = from_device<uint16_t>(result, N * 4096);
            for (int s = 0; s < 4; ++s) {
                int f = seg[2 * s], l = seg[2 * s + 1];
                DeviceBuffer solo(l * 4096 * 2);
                auto one = to_device(std::vector<int>{0, l});
                branch(f, l, {one.p, I32, {2}}, solo.p);
                auto single = from_device<uint16_t>(solo, l * 4096);
                if (!std::equal(single.begin(), single.end(), got.begin() + 4096 * f)) ++fail;
                // On BF16 KV the ordinary append computes the same mathematical sequence.
                // On quantized KV it introduces a codec boundary absent from the branch.
                if (!codec.quantized()) {
                    Tensor o(solo.p, BF16, {256, 16, l});
                    WorkspaceArena ordinary_ws(std::max<size_t>(
                        256, ops::sparse_gqa_attention_workspace_capacity_bytes(1, l, l)));
                    ops::sparse_gqa_attention(
                        {(uint16_t*)d.q.p + f * 4096, BF16, {256, 16, l}},
                        {(uint16_t*)d.gate.p + f * 4096, BF16, {256, 16, l}},
                        {(uint16_t*)kd.p + f * 512, BF16, {256, 2, l}},
                        {(uint16_t*)vd.p + f * 512, BF16, {256, 2, l}},
                        {(int*)d.positions.p + f, I32, {l}}, {}, {d.rows.p, I32, {1}},
                        {(int*)d.ids.p + f * 512, I32, {512, l}}, {(int*)d.counts.p + f, I32, {l}},
                        kScale, preserved.view(), ordinary_ws, o, nullptr);
                }
                single = from_device<uint16_t>(solo, l * 4096);
                LocalKV local{k, v, prefix, f};
                std::vector<double> expected(l * 4096, 0), actual(l * 4096), ordinary(l * 4096);
                for (int j = 0; j < l; ++j) {
                    auto J = visible_positions(b, f + j);
                    if (!J.empty())
                        oracle_column(pool, b, f + j, 1, J, &expected[j * 4096], &local);
                    else if (std::any_of(got.begin() + (j + f) * 4096,
                                         got.begin() + (j + f + 1) * 4096,
                                         [](auto x) { return x != 0; }))
                        ++fail;
                }
                for (int j = 0; j < l * 4096; ++j) {
                    actual[j]   = bf16_to_f32(got[f * 4096 + j]);
                    ordinary[j] = bf16_to_f32(single[j]);
                }
                fail += verify_reduction(std::string("segmented ") + codec.name, actual, expected,
                                         codec.criterion());
                if (!codec.quantized())
                    fail +=
                        verify_reduction("ordinary branch", ordinary, expected, codec.criterion());
            }
            Pool initial(codec, pages, pages, 2, 41);
            pool.download();
            fail += pool.compare_planes("immutable shared state", initial);
        }
    return fail;
}

int run_validation_cases() {
    int failures = 0;
    Pool pool(kBf16, 2, 3, 2, 1);
    pool.map_rows({2, 2}, 2);
    const Batch batch = make_batch(1, 1, {100}, {}, {1}, false, 3);
    DeviceBatch device(batch);
    try {
        device.call(batch, pool, Tensor{}, Tensor{}, nullptr, 0.07f);
        std::cerr << "sparse_gqa validation: a scale other than 1/16 was accepted\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        (void)ops::sparse_gqa_attention_workspace_capacity_bytes(9, 1, 1);
        std::cerr << "sparse_gqa validation: B=9 workspace was accepted\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += branch_cases();
    if (argc == 2 && std::string(argv[1]) == "--segmented") return failures ? 1 : 0;
    failures += run_validation_cases();
    failures += run_append_cases();
    failures += run_graph_cases();
    failures += run_attention_matrix();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " sparse_gqa_attention public-contract correctness\n";
    return failures == 0 ? 0 : 1;
}
