// Segmented head-128 attention for decision branch passes: gqa_attention_segmented over a paged
// BF16 or fq4g32 state and causal_swa_segmented over a cyclic ring, at Muse Glimmer shapes
// (32 query / 2 KV heads of 128, window 2048). Each branch continues the state alone. The FP64
// oracles read the state's logical cache values and the branch keys through the cache codec (the
// encoding A2 would store), so a branch token is held to what an ordinary continuation prefill
// sees. A one-segment call equals the ordinary call (A1 / causal_swa) of the same width bit for
// bit; a packed segment equals its call alone to rounding, and both meet the oracle criterion.

#include "ops/d128_attention_fixture.h"

#include <cfenv>
#include <cstdio>
#include <iostream>
#include <span>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::d128;

namespace {

struct Segment {
    std::int32_t first;
    std::int32_t length;
};

std::vector<Segment> tile(const std::vector<std::int32_t>& lengths) {
    std::vector<Segment> segments;
    std::int32_t first = 0;
    for (std::int32_t length : lengths) {
        segments.push_back({first, length});
        first += length;
    }
    return segments;
}

std::int32_t columns_of(const std::vector<Segment>& segments) {
    return segments.back().first + segments.back().length;
}

std::vector<std::int32_t> table_of(const std::vector<Segment>& segments) {
    std::vector<std::int32_t> table;
    for (const Segment& s : segments) {
        table.push_back(s.first);
        table.push_back(s.length);
    }
    return table;
}

std::string layout_name(const std::vector<std::int32_t>& lengths) {
    std::int32_t columns = 0, longest = 0;
    for (std::int32_t length : lengths) {
        columns += length;
        longest = std::max(longest, length);
    }
    return "S=" + std::to_string(lengths.size()) + " N=" + std::to_string(columns) +
           " Tmax=" + std::to_string(longest);
}

// Checked columns: every column of short segments; the first, last and a stride of long ones.
std::vector<std::int32_t> checked_columns(const std::vector<Segment>& segments) {
    std::vector<std::int32_t> columns;
    for (const Segment& s : segments) {
        for (std::int32_t j : selected_columns(s.length)) {
            if (s.length <= 96 || j % 3 == 0 || j >= s.length - 2) {
                columns.push_back(s.first + j);
            }
        }
    }
    return columns;
}

struct Inputs {
    std::vector<std::uint16_t> q, k, v;
};

Inputs make_inputs(std::int32_t columns, std::uint32_t seed) {
    Inputs in;
    in.q.resize(static_cast<std::size_t>(kD) * kQH * columns);
    in.k.resize(static_cast<std::size_t>(kD) * kKVH * columns);
    in.v.resize(in.k.size());
    fill_bf16(in.q, seed * 5u + 1u, 6.7f);
    fill_bf16(in.k, seed * 5u + 2u, 1.7f);
    fill_bf16(in.v, seed * 5u + 3u, 1.0f);
    return in;
}

// One segment's inputs, cut from the packed call.
Inputs slice(const Inputs& in, const Segment& s) {
    const auto cut = [&](const std::vector<std::uint16_t>& x, std::int32_t heads) {
        const std::size_t row = static_cast<std::size_t>(kD) * heads;
        return std::vector<std::uint16_t>(
            x.begin() + static_cast<std::ptrdiff_t>(row * s.first),
            x.begin() + static_cast<std::ptrdiff_t>(row * (s.first + s.length)));
    };
    return {cut(in.q, kQH), cut(in.k, kKVH), cut(in.v, kKVH)};
}

std::span<const std::uint16_t> column_rows(const std::vector<std::uint16_t>& out,
                                           std::int32_t first, std::int32_t count) {
    const std::size_t row = static_cast<std::size_t>(kD) * kQH;
    return {out.data() + row * first, row * count};
}

// FP64 attention of the checked columns. key(s, x, head, is_key, dst) writes the FP32 logical
// value of position x of column `column`'s segment; visible(column) gives its key interval.
template <class Key, class Interval>
std::vector<double> oracle(const std::vector<std::uint16_t>& q,
                           const std::vector<std::int32_t>& columns, Key&& key,
                           Interval&& interval) {
    std::vector<double> out(columns.size() * kQH * kD);
    parallel_for(columns.size() * kKVH, [&](std::size_t task) {
        const std::int32_t column = columns[task / kKVH];
        const std::int32_t head   = static_cast<std::int32_t>(task % kKVH);
        const auto [lo, hi]       = interval(column);
        const std::size_t keys    = static_cast<std::size_t>(hi - lo + 1);
        std::vector<float> k_rows(keys * kD), v_rows(keys * kD);
        for (std::int32_t x = lo; x <= hi; ++x) {
            key(column, x, head, true, &k_rows[static_cast<std::size_t>(x - lo) * kD]);
            key(column, x, head, false, &v_rows[static_cast<std::size_t>(x - lo) * kD]);
        }
        std::vector<double> scores(keys);
        for (std::int32_t g = 0; g < kGroup; ++g) {
            const std::int32_t q_head = head * kGroup + g;
            double qd[kD];
            for (int d = 0; d < kD; ++d) {
                qd[d] = bf16(q[(static_cast<std::size_t>(column) * kQH + q_head) * kD + d]);
            }
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t x = 0; x < keys; ++x) {
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) { dot += qd[d] * k_rows[x * kD + d]; }
                scores[x] = dot * static_cast<double>(kScale);
                maximum   = std::max(maximum, scores[x]);
            }
            double sum = 0.0, acc[kD] = {};
            for (std::size_t x = 0; x < keys; ++x) {
                const double p = std::exp(scores[x] - maximum);
                sum += p;
                for (int d = 0; d < kD; ++d) { acc[d] += p * v_rows[x * kD + d]; }
            }
            const std::size_t index = task / kKVH;
            for (int d = 0; d < kD; ++d) { out[(index * kQH + q_head) * kD + d] = acc[d] / sum; }
        }
    });
    return out;
}

std::vector<double> gather(const std::vector<std::uint16_t>& out,
                           const std::vector<std::int32_t>& columns) {
    std::vector<double> got;
    got.reserve(columns.size() * kQH * kD);
    for (std::int32_t column : columns) {
        for (std::uint16_t bits : column_rows(out, column, 1)) { got.push_back(bf16(bits)); }
    }
    return got;
}

// Logical value of a BF16 branch record through the cache codec.
void branch_logical(Codec codec, const std::uint16_t* source, float* out) {
    if (codec == Codec::Bf16) {
        for (int d = 0; d < kD; ++d) { out[d] = bf16(source[d]); }
        return;
    }
    std::uint8_t codes[kFq4RecordBytes];
    std::uint16_t meta[kFq4MetaHalves];
    fq4_encode(source, codes, meta);
    fq4_decode(codes, meta, out);
}

struct Comparison {
    int segments = 0, identical = 0;
    double max_abs = 0.0;
};

void compare(Comparison& c, std::span<const std::uint16_t> packed,
             std::span<const std::uint16_t> alone) {
    ++c.segments;
    if (std::equal(packed.begin(), packed.end(), alone.begin())) { ++c.identical; }
    for (std::size_t i = 0; i < packed.size(); ++i) {
        c.max_abs = std::max(c.max_abs, std::fabs(static_cast<double>(bf16(packed[i])) -
                                                  static_cast<double>(bf16(alone[i]))));
    }
}

ReductionStats report(const std::string& label, const std::vector<double>& got,
                      const std::vector<double>& reference) {
    const ReductionStats stats = compute_reduction_stats(got.data(), reference.data(),
                                                         static_cast<std::int64_t>(got.size()));
    std::printf("  %s: relL2=%.3e max_abs=%.3e\n", label.c_str(), stats.relative_l2,
                stats.maximum_absolute_error);
    return stats;
}

// Segments compared alone: the first three, the longest and the last.
std::vector<std::size_t> alone_segments(const std::vector<Segment>& segments) {
    std::vector<std::size_t> picks;
    for (std::size_t s = 0; s < std::min<std::size_t>(3, segments.size()); ++s) {
        picks.push_back(s);
    }
    std::size_t longest = 0;
    for (std::size_t s = 1; s < segments.size(); ++s) {
        if (segments[s].length > segments[longest].length) { longest = s; }
    }
    picks.push_back(longest);
    picks.push_back(segments.size() - 1);
    std::sort(picks.begin(), picks.end());
    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
    return picks;
}

// ---------------------------------------------------------------------------------------------
// gqa_attention_segmented, head 128.

class PagedState {
public:
    PagedState(Codec codec, std::int32_t prefix, std::int32_t room, std::uint32_t seed)
        : codec_(codec), prefix_(prefix),
          cache_(codec, 2, (prefix + room + kPage - 1) / kPage + 1, Mapping::Fragmented, seed) {
        expected_ = cache_.snapshot();
        // Row 1 holds an unrelated history: the call must read row 0 only.
        populate(cache_, expected_, 1, std::min(prefix + room, 3000), seed + 7u, 1.0f);
        populate(cache_, expected_, 0, prefix, seed, 1.0f);
        state_ = cache_.snapshot();
        logical_k_.resize(static_cast<std::size_t>(prefix) * kKVH * kD);
        logical_v_.resize(logical_k_.size());
        parallel_for(static_cast<std::size_t>(prefix) * kKVH, [&](std::size_t i) {
            const auto x    = static_cast<std::int32_t>(i / kKVH);
            const auto head = static_cast<std::int32_t>(i % kKVH);
            cache_.logical(state_, true, 0, x, head, &logical_k_[i * kD]);
            cache_.logical(state_, false, 0, x, head, &logical_v_[i * kD]);
        });
    }

    [[nodiscard]] DType dtype() const { return codec_ == Codec::Fq4 ? DType::I8 : DType::BF16; }

    // One segmented call; returns out [128,32,N].
    std::vector<std::uint16_t> segmented(const Inputs& in, const std::vector<Segment>& segments,
                                         int& failures, const std::string& label) {
        const std::int32_t n = columns_of(segments);
        const std::size_t workspace_bytes =
            ops::gqa_attention_segmented_workspace_capacity_bytes(kQH, dtype(), n);
        DeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
        WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
        const DeviceBuffer dq = to_device(in.q), dk = to_device(in.k), dv = to_device(in.v);
        const DeviceBuffer dseg = to_device(table_of(segments));
        const DeviceBuffer drow = to_device(std::vector<std::int32_t>{0});
        GuardedDeviceBuffer dout(in.q.size() * 2);
        const std::vector<std::uint16_t> canary(in.q.size(), kCanary);
        dout.copy_from_host(canary.data(), canary.size() * 2);
        Tensor out(dout.data(), DType::BF16, {kD, kQH, n});
        ops::gqa_attention_segmented(
            Tensor(dq.p, DType::BF16, {kD, kQH, n}), Tensor(dk.p, DType::BF16, {kD, kKVH, n}),
            Tensor(dv.p, DType::BF16, {kD, kKVH, n}),
            Tensor(dseg.p, DType::I32, {2, static_cast<std::int32_t>(segments.size())}),
            Tensor(drow.p, DType::I32, {1}), prefix_, kScale, cache_.batch_view(), workspace, out,
            nullptr);
        cuda_synchronize();
        std::vector<std::uint16_t> result(in.q.size());
        dout.copy_to_host(result.data(), result.size() * 2);
        failures += dout.verify_guards(label + " out");
        return result;
    }

    // A1 over the state for one segment alone (writes [prefix, prefix + T) of row 0).
    std::vector<std::uint16_t> a1(const Inputs& in) {
        const auto width = static_cast<std::int32_t>(in.k.size() / (kD * kKVH));
        const ops::GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(prefix_ + width),
                                                 static_cast<std::uint32_t>(prefix_ + width)};
        const std::size_t workspace_bytes =
            ops::gqa_attention_workspace_capacity_bytes(kQH, dtype(), envelope, 1, width, width);
        DeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
        WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
        std::vector<std::int32_t> positions(static_cast<std::size_t>(width));
        std::iota(positions.begin(), positions.end(), prefix_);
        const DeviceBuffer dq = to_device(in.q), dk = to_device(in.k), dv = to_device(in.v);
        const DeviceBuffer dp   = to_device(positions);
        const DeviceBuffer drow = to_device(std::vector<std::int32_t>{0});
        DeviceBuffer dout(in.q.size() * 2);
        Tensor out(dout.p, DType::BF16, {kD, kQH, width, 1});
        ops::gqa_attention(Tensor(dq.p, DType::BF16, {kD, kQH, width, 1}),
                           Tensor(dk.p, DType::BF16, {kD, kKVH, width, 1}),
                           Tensor(dv.p, DType::BF16, {kD, kKVH, width, 1}),
                           Tensor(dp.p, DType::I32, {width, 1}), Tensor{},
                           Tensor(drow.p, DType::I32, {1}), kScale, cache_.batch_view(), envelope,
                           workspace, out, nullptr);
        cuda_synchronize();
        return from_device<std::uint16_t>(dout, in.q.size());
    }

    std::vector<double> reference(const Inputs& in, const std::vector<Segment>& segments,
                                  const std::vector<std::int32_t>& columns) const {
        const auto segment_of = [&](std::int32_t column) {
            std::size_t s = 0;
            while (s + 1 < segments.size() && segments[s + 1].first <= column) { ++s; }
            return segments[s];
        };
        return oracle(
            in.q, columns,
            [&](std::int32_t column, std::int32_t x, std::int32_t head, bool is_key, float* dst) {
                if (x < prefix_) {
                    const auto& plane = is_key ? logical_k_ : logical_v_;
                    std::copy_n(&plane[(static_cast<std::size_t>(x) * kKVH + head) * kD], kD, dst);
                    return;
                }
                const std::int32_t own = segment_of(column).first + (x - prefix_);
                const auto& source     = is_key ? in.k : in.v;
                branch_logical(codec_, &source[(static_cast<std::size_t>(own) * kKVH + head) * kD],
                               dst);
            },
            [&](std::int32_t column) {
                return std::pair<std::int32_t, std::int32_t>{0, prefix_ + column -
                                                                    segment_of(column).first};
            });
    }

    int verify_state(const std::string& label) {
        int failures = verify_bytes(label + " state unchanged", cache_.snapshot(), state_);
        return failures + cache_.verify_guards(label);
    }

private:
    Codec codec_;
    std::int32_t prefix_;
    PagedCache cache_;
    CacheBytes expected_, state_;
    std::vector<float> logical_k_, logical_v_;
};

int run_paged(Codec codec, std::int32_t prefix, const std::vector<std::int32_t>& lengths,
              std::uint32_t seed) {
    const std::vector<Segment> segments = tile(lengths);
    const std::int32_t n                = columns_of(segments);
    std::int32_t longest                = 0;
    for (std::int32_t length : lengths) { longest = std::max(longest, length); }
    const std::string label = std::string("gqa_attention_segmented d128 ") + codec_name(codec) +
                              " prefix=" + std::to_string(prefix) + " " + layout_name(lengths);
    if (insufficient_cuda_memory(static_cast<std::size_t>(prefix + longest + 2 * kPage) * 4 * 256 +
                                 (64u << 20))) {
        return 0;
    }
    PagedState state(codec, prefix, longest, seed);
    const Inputs in = make_inputs(n, seed + 100u);
    int failures    = 0;

    const std::vector<std::uint16_t> packed = state.segmented(in, segments, failures, label);
    failures += verify_exact((label + " repeat").c_str(),
                             state.segmented(in, segments, failures, label), packed);
    failures += state.verify_state(label);

    const std::vector<std::int32_t> columns = checked_columns(segments);
    const std::vector<double> reference     = state.reference(in, segments, columns);
    const ReductionCriterion criterion      = codec == Codec::Fq4 ? kFq4Criterion : kBf16Criterion;
    std::vector<double> got                 = gather(packed, columns);
    report("packed vs oracle", got, reference);
    failures += verify_reduction(label + " packed", got, reference, criterion);

    // Segments alone: S = 1 calls, against the same oracle and bit for bit against A1 of width T.
    Comparison comparison;
    std::vector<double> alone_got, alone_reference;
    int a1_differing = 0;
    std::vector<std::vector<std::uint16_t>> a1_outputs;
    for (std::size_t s : alone_segments(segments)) {
        const Segment segment = segments[s];
        const Inputs one      = slice(in, segment);
        const std::vector<std::uint16_t> alone =
            state.segmented(one, {{0, segment.length}}, failures, label + " alone");
        compare(comparison, column_rows(packed, segment.first, segment.length),
                column_rows(alone, 0, segment.length));
        for (std::size_t i = 0; i < columns.size(); ++i) {
            if (columns[i] < segment.first || columns[i] >= segment.first + segment.length) {
                continue;
            }
            for (std::uint16_t bits : column_rows(alone, columns[i] - segment.first, 1)) {
                alone_got.push_back(bf16(bits));
            }
            alone_reference.insert(alone_reference.end(),
                                   reference.begin() + static_cast<std::ptrdiff_t>(i * kQH * kD),
                                   reference.begin() +
                                       static_cast<std::ptrdiff_t>((i + 1) * kQH * kD));
        }
        // A1 writes the branch into the cache above the state; later calls read only the state.
        if (state.a1(one) != alone) { ++a1_differing; }
    }
    report("alone vs oracle", alone_got, alone_reference);
    failures += verify_reduction(label + " alone", alone_got, alone_reference, criterion);
    if (a1_differing != 0) {
        std::cerr << label << ": " << a1_differing << " one-segment call(s) differ from A1\n";
        failures += a1_differing;
    }
    std::printf("  packed vs alone: %d/%d segments bit-identical, max |diff|=%.3e\n",
                comparison.identical, comparison.segments, comparison.max_abs);
    std::printf("%s %s (alone == A1 bitwise on %d segments)\n", failures == 0 ? "PASS" : "FAIL",
                label.c_str(), comparison.segments);
    return failures;
}

// ---------------------------------------------------------------------------------------------
// causal_swa_segmented.

class RingState {
public:
    static constexpr std::int32_t kLanes = 2;
    static constexpr std::int32_t kLane  = 1; // lane 0 holds NaN poison

    RingState(std::int32_t prefix, std::uint32_t seed)
        : prefix_(prefix), history_k_(static_cast<std::size_t>(prefix) * kKVH * kD),
          history_v_(history_k_.size()), ring_k_(ring_bytes()), ring_v_(ring_bytes()) {
        fill_bf16(history_k_, seed * 3u + 1u, 1.7f);
        fill_bf16(history_v_, seed * 3u + 2u, 1.0f);
        std::vector<std::uint16_t> k(ring_bytes() / 2, 0xffffu), v(k.size(), 0xffffu);
        for (std::int32_t x = std::max(0, prefix - kWindow); x < prefix; ++x) {
            for (std::int32_t head = 0; head < kKVH; ++head) {
                const std::size_t slot =
                    ((static_cast<std::size_t>(kLane) * kKVH + head) * kWindow + x % kWindow) * kD;
                const std::size_t source = (static_cast<std::size_t>(x) * kKVH + head) * kD;
                std::copy_n(&history_k_[source], kD, &k[slot]);
                std::copy_n(&history_v_[source], kD, &v[slot]);
            }
        }
        ring_k_.copy_from_host(k.data(), ring_bytes());
        ring_v_.copy_from_host(v.data(), ring_bytes());
        initial_k_ = k;
        initial_v_ = v;
    }

    std::vector<std::uint16_t> segmented(const Inputs& in, const std::vector<Segment>& segments,
                                         int& failures, const std::string& label) {
        const std::int32_t n              = columns_of(segments);
        const std::size_t workspace_bytes = ops::causal_swa_segmented_workspace_capacity_bytes(n);
        DeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
        WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
        const DeviceBuffer dq = to_device(in.q), dk = to_device(in.k), dv = to_device(in.v);
        const DeviceBuffer dseg  = to_device(table_of(segments));
        const DeviceBuffer dlane = to_device(std::vector<std::int32_t>{kLane});
        GuardedDeviceBuffer dout(in.q.size() * 2);
        const std::vector<std::uint16_t> canary(in.q.size(), kCanary);
        dout.copy_from_host(canary.data(), canary.size() * 2);
        Tensor out(dout.data(), DType::BF16, {kD, kQH, n});
        ops::causal_swa_segmented(
            Tensor(dq.p, DType::BF16, {kD, kQH, n}), Tensor(dk.p, DType::BF16, {kD, kKVH, n}),
            Tensor(dv.p, DType::BF16, {kD, kKVH, n}),
            Tensor(dseg.p, DType::I32, {2, static_cast<std::int32_t>(segments.size())}),
            Tensor(dlane.p, DType::I32, {1}), prefix_, kScale, view(), workspace, out, nullptr);
        cuda_synchronize();
        std::vector<std::uint16_t> result(in.q.size());
        dout.copy_to_host(result.data(), result.size() * 2);
        failures += dout.verify_guards(label + " out");
        return result;
    }

    // causal_swa B=1 of one segment alone at positions prefix...
    std::vector<std::uint16_t> ordinary(const Inputs& in) {
        const auto width = static_cast<std::int32_t>(in.k.size() / (kD * kKVH));
        const std::size_t workspace_bytes =
            ops::causal_swa_workspace_capacity_bytes(1, width, width);
        DeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
        WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
        std::vector<std::int32_t> positions(static_cast<std::size_t>(width));
        std::iota(positions.begin(), positions.end(), prefix_);
        const DeviceBuffer dq = to_device(in.q), dk = to_device(in.k), dv = to_device(in.v);
        const DeviceBuffer dp    = to_device(positions);
        const DeviceBuffer dlane = to_device(std::vector<std::int32_t>{kLane});
        DeviceBuffer dout(in.q.size() * 2);
        Tensor out(dout.p, DType::BF16, {kD, kQH, width, 1});
        ops::causal_swa(Tensor(dq.p, DType::BF16, {kD, kQH, width, 1}),
                        Tensor(dk.p, DType::BF16, {kD, kKVH, width, 1}),
                        Tensor(dv.p, DType::BF16, {kD, kKVH, width, 1}),
                        Tensor(dp.p, DType::I32, {width, 1}), Tensor{},
                        Tensor(dlane.p, DType::I32, {1}), kScale, view(), workspace, out, nullptr);
        cuda_synchronize();
        return from_device<std::uint16_t>(dout, in.q.size());
    }

    std::vector<double> reference(const Inputs& in, const std::vector<Segment>& segments,
                                  const std::vector<std::int32_t>& columns) const {
        const auto first_of = [&](std::int32_t column) {
            std::size_t s = 0;
            while (s + 1 < segments.size() && segments[s + 1].first <= column) { ++s; }
            return segments[s].first;
        };
        return oracle(
            in.q, columns,
            [&](std::int32_t column, std::int32_t x, std::int32_t head, bool is_key, float* dst) {
                const std::uint16_t* source;
                if (x < prefix_) {
                    source =
                        &(is_key ? history_k_
                                 : history_v_)[(static_cast<std::size_t>(x) * kKVH + head) * kD];
                } else {
                    const std::int32_t own = first_of(column) + (x - prefix_);
                    source =
                        &(is_key ? in.k : in.v)[(static_cast<std::size_t>(own) * kKVH + head) * kD];
                }
                for (int d = 0; d < kD; ++d) { dst[d] = bf16(source[d]); }
            },
            [&](std::int32_t column) {
                const std::int32_t p = prefix_ + column - first_of(column);
                return std::pair<std::int32_t, std::int32_t>{std::max(0, p - (kWindow - 1)), p};
            });
    }

    int verify_ring(const std::string& label) const {
        std::vector<std::uint16_t> k(ring_bytes() / 2), v(k.size());
        ring_k_.copy_to_host(k.data(), ring_bytes());
        ring_v_.copy_to_host(v.data(), ring_bytes());
        int failures = verify_exact((label + " ring k unchanged").c_str(), k, initial_k_);
        failures += verify_exact((label + " ring v unchanged").c_str(), v, initial_v_);
        return failures + ring_k_.verify_guards(label) + ring_v_.verify_guards(label);
    }

private:
    static std::size_t ring_bytes() {
        return static_cast<std::size_t>(kD) * kWindow * kKVH * kLanes * 2;
    }

    CyclicKVCacheLayerView view() {
        CyclicKVCacheLayerView ring;
        ring.k               = Tensor(ring_k_.data(), DType::BF16, {kD, kWindow, kKVH, kLanes});
        ring.v               = Tensor(ring_v_.data(), DType::BF16, {kD, kWindow, kKVH, kLanes});
        ring.capacity        = kWindow;
        ring.padded_capacity = kWindow;
        ring.num_kv_heads    = kKVH;
        ring.head_dim        = kD;
        ring.lane_capacity   = kLanes;
        return ring;
    }

    std::int32_t prefix_;
    std::vector<std::uint16_t> history_k_, history_v_; // [128,2,prefix]
    GuardedDeviceBuffer ring_k_, ring_v_;
    std::vector<std::uint16_t> initial_k_, initial_v_;
};

int run_ring(std::int32_t prefix, const std::vector<std::int32_t>& lengths, std::uint32_t seed) {
    const std::vector<Segment> segments = tile(lengths);
    const std::int32_t n                = columns_of(segments);
    const std::string label =
        "causal_swa_segmented prefix=" + std::to_string(prefix) + " " + layout_name(lengths);
    RingState state(prefix, seed);
    const Inputs in = make_inputs(n, seed + 200u);
    int failures    = 0;

    const std::vector<std::uint16_t> packed = state.segmented(in, segments, failures, label);
    failures += verify_exact((label + " repeat").c_str(),
                             state.segmented(in, segments, failures, label), packed);
    failures += state.verify_ring(label);

    const std::vector<std::int32_t> columns = checked_columns(segments);
    const std::vector<double> reference     = state.reference(in, segments, columns);
    std::vector<double> got                 = gather(packed, columns);
    report("packed vs oracle", got, reference);
    failures += verify_reduction(label + " packed", got, reference, kBf16Criterion);

    Comparison comparison;
    int ordinary_differing = 0;
    for (std::size_t s : alone_segments(segments)) {
        const Segment segment = segments[s];
        const Inputs one      = slice(in, segment);
        const std::vector<std::uint16_t> alone =
            state.segmented(one, {{0, segment.length}}, failures, label + " alone");
        compare(comparison, column_rows(packed, segment.first, segment.length),
                column_rows(alone, 0, segment.length));
        if (state.ordinary(one) != alone) { ++ordinary_differing; }
    }
    if (ordinary_differing != 0) {
        std::cerr << label << ": " << ordinary_differing
                  << " one-segment call(s) differ from causal_swa\n";
        failures += ordinary_differing;
    }
    std::printf("  packed vs alone: %d/%d segments bit-identical, max |diff|=%.3e\n",
                comparison.identical, comparison.segments, comparison.max_abs);
    std::printf("%s %s (alone == causal_swa bitwise on %d segments)\n",
                failures == 0 ? "PASS" : "FAIL", label.c_str(), comparison.segments);
    return failures;
}

// Branch layouts: single tokens and branches, 16 mixed branches, a full 1024-column pass of 16
// branches, 64 one-token branches, and a pass with a branch longer than the window.
std::vector<std::vector<std::int32_t>> layouts() {
    std::vector<std::vector<std::int32_t>> out = {
        {1},
        {37},
        {3, 1, 12, 64, 5, 2, 9, 70, 1, 33, 8, 15, 4, 100, 6, 21},
    };
    std::vector<std::int32_t> full;
    Random random(4242);
    std::int32_t used = 0;
    for (int s = 0; s < 15; ++s) {
        const std::int32_t length = 8 + random.below(110);
        full.push_back(length);
        used += length;
    }
    full.push_back(1024 - used);
    out.push_back(full);
    out.emplace_back(64, 1);
    return out;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no CUDA device\n";
            return 0;
        }
        std::fesetround(FE_TONEAREST);
        int failures                             = 0;
        std::uint32_t seed                       = 1;
        const std::vector<std::int32_t> prefixes = {1, 2047, 2048, 2049, 8191};
        for (const auto& lengths : layouts()) {
            for (std::int32_t prefix : prefixes) {
                failures += run_paged(Codec::Fq4, prefix, lengths, ++seed);
                failures += run_ring(prefix, lengths, ++seed);
            }
            failures += run_paged(Codec::Bf16, 2049, lengths, ++seed);
        }
        // Long branches: own columns past the window, and a pass wider than one page of rows.
        const std::vector<std::int32_t> long_pass = {2300, 7, 1, 180};
        for (std::int32_t prefix : {5, 2049}) {
            failures += run_paged(Codec::Fq4, prefix, long_pass, ++seed);
            failures += run_ring(prefix, long_pass, ++seed);
        }
        failures += run_paged(Codec::Bf16, 8191, long_pass, ++seed);
        // Workspace the Program provisions for a pass of up to 8192 columns.
        for (std::int32_t columns : {1024, 2048, 8192}) {
            std::printf(
                "workspace N<=%d: fq4g32 %zu bf16 %zu causal_swa %zu bytes\n", columns,
                ops::gqa_attention_segmented_workspace_capacity_bytes(kQH, DType::I8, columns),
                ops::gqa_attention_segmented_workspace_capacity_bytes(kQH, DType::BF16, columns),
                ops::causal_swa_segmented_workspace_capacity_bytes(columns));
        }
        if (failures != 0) {
            std::cerr << failures << " segmented head-128 attention check(s) failed\n";
            return 1;
        }
        std::cout << "segmented head-128 attention: all checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
