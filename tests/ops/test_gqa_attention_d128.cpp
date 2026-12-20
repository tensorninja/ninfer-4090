// Head-128, group-16 attention routes: the fq4g32 KV codec through A2, paged causal GQA A1/A3 on
// BF16 and fq4g32 caches, causal sliding-window attention over the cyclic ring with its prefix
// commit, and the QK-norm/RoPE prologue. Every route is checked against an independent FP64
// oracle (exact for the codec and the commit), and A1 and causal_swa are batch invariant: a row's
// output bits are the same alone, in any batch and under any envelope.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/kv_cache_append_prefix.h"
#include "ninfer/ops/qk_rmsnorm_rope.h"
#include "ops/d128_attention_fixture.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::d128;

namespace {

// FP64 causal attention of selected query columns of one row over its logical cache.
// q: [128,32] BF16 per column; returns [selected][32][128].
std::vector<double> paged_oracle(const PagedCache& cache, const CacheBytes& bytes, std::int32_t row,
                                 const std::vector<const std::uint16_t*>& queries,
                                 const std::vector<std::int32_t>& positions) {
    const std::int32_t keys = *std::max_element(positions.begin(), positions.end()) + 1;
    std::vector<double> out(queries.size() * kQH * kD);
    std::vector<float> k_rows(static_cast<std::size_t>(keys) * kD);
    std::vector<float> v_rows(static_cast<std::size_t>(keys) * kD);
    for (std::int32_t head = 0; head < kKVH; ++head) {
        parallel_for(static_cast<std::size_t>(keys), [&](std::size_t x) {
            cache.logical(bytes, true, row, static_cast<std::int32_t>(x), head, &k_rows[x * kD]);
            cache.logical(bytes, false, row, static_cast<std::int32_t>(x), head, &v_rows[x * kD]);
        });
        parallel_for(queries.size() * kGroup, [&](std::size_t task) {
            const std::size_t column  = task / kGroup;
            const std::int32_t q_head = head * kGroup + static_cast<std::int32_t>(task % kGroup);
            double q[kD];
            for (int d = 0; d < kD; ++d) { q[d] = bf16(queries[column][q_head * kD + d]); }
            const std::int32_t visible = positions[column] + 1;
            std::vector<double> scores(static_cast<std::size_t>(visible));
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::int32_t x = 0; x < visible; ++x) {
                const float* key = &k_rows[static_cast<std::size_t>(x) * kD];
                double dot       = 0.0;
                for (int d = 0; d < kD; ++d) { dot += q[d] * key[d]; }
                scores[static_cast<std::size_t>(x)] = dot * static_cast<double>(kScale);
                maximum = std::max(maximum, scores[static_cast<std::size_t>(x)]);
            }
            double sum = 0.0, acc[kD] = {};
            for (std::int32_t x = 0; x < visible; ++x) {
                const double p = std::exp(scores[static_cast<std::size_t>(x)] - maximum);
                sum += p;
                const float* value = &v_rows[static_cast<std::size_t>(x) * kD];
                for (int d = 0; d < kD; ++d) { acc[d] += p * value[d]; }
            }
            double* destination = &out[(column * kQH + q_head) * kD];
            for (int d = 0; d < kD; ++d) { destination[d] = acc[d] / sum; }
        });
    }
    return out;
}

struct PagedCase {
    Codec codec;
    Mapping mapping;
    std::int32_t width;
    std::vector<std::int32_t> history;    // L_b
    std::vector<std::int32_t> valid;      // empty: dense
    std::vector<std::int32_t> table_rows; // empty: b
    std::uint32_t seed;
    float v_amplitude = 1.0f;
};

std::string paged_label(const PagedCase& c) {
    std::string label = std::string("d128 A1 ") + codec_name(c.codec) + " " +
                        mapping_name(c.mapping) + " B=" + std::to_string(c.history.size()) +
                        " W=" + std::to_string(c.width) +
                        " |V|<=" + std::to_string(static_cast<int>(c.v_amplitude)) + " L=";
    for (std::size_t b = 0; b < c.history.size(); ++b) {
        label += (b ? "," : "") + std::to_string(c.history[b]);
    }
    if (!c.valid.empty()) {
        label += " valid=";
        for (std::size_t b = 0; b < c.valid.size(); ++b) {
            label += (b ? "," : "") + std::to_string(c.valid[b]);
        }
    }
    return label;
}

// A1 (and for B=1 A3 and the A2 rewrite) of one case against the exact encoding and the oracle.
int run_paged_case(const PagedCase& c) {
    const std::int32_t batch       = static_cast<std::int32_t>(c.history.size());
    const std::int32_t width       = c.width;
    const bool masked              = !c.valid.empty();
    std::vector<std::int32_t> rows = c.table_rows;
    if (rows.empty()) {
        rows.resize(static_cast<std::size_t>(batch));
        std::iota(rows.begin(), rows.end(), 0);
    }
    std::vector<std::int32_t> valid(static_cast<std::size_t>(batch), width);
    if (masked) { valid = c.valid; }
    std::int32_t max_end = 1, min_end = std::numeric_limits<std::int32_t>::max();
    for (std::int32_t b = 0; b < batch; ++b) {
        if (valid[b] > 0) {
            max_end = std::max(max_end, c.history[b] + valid[b]);
            min_end = std::min(min_end, c.history[b] + valid[b]);
        }
    }
    min_end                       = std::min(min_end, max_end);
    const std::int32_t table_rows = *std::max_element(rows.begin(), rows.end()) + 1;
    std::int32_t longest          = 0;
    for (std::int32_t b = 0; b < batch; ++b) { longest = std::max(longest, c.history[b] + width); }
    const std::int32_t logical_pages = (longest + kPage - 1) / kPage + 1;
    const std::size_t record_bytes =
        static_cast<std::size_t>(c.codec == Codec::Fq4 ? 80 : 256) * 2 * kKVH;
    if (insufficient_cuda_memory(record_bytes * kPage *
                                 (static_cast<std::size_t>(table_rows) * logical_pages + 8))) {
        return 0;
    }
    const std::string label = paged_label(c);
    PagedCache cache(c.codec, table_rows, logical_pages, c.mapping, c.seed);
    CacheBytes expected = cache.snapshot();
    for (std::int32_t b = 0; b < batch; ++b) {
        populate(cache, expected, rows[b], c.history[b],
                 c.seed * 31u + static_cast<std::uint32_t>(b), c.v_amplitude);
    }

    // Inputs. Invalid-tail columns carry safe values and repeat the final valid position.
    const std::size_t q_elements  = static_cast<std::size_t>(kD) * kQH * width * batch;
    const std::size_t kv_elements = static_cast<std::size_t>(kD) * kKVH * width * batch;
    std::vector<std::uint16_t> q(q_elements), k(kv_elements), v(kv_elements);
    fill_bf16(q, c.seed + 11u, 6.7f);
    fill_bf16(k, c.seed + 12u, 1.7f);
    fill_bf16(v, c.seed + 13u, c.v_amplitude);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(width) * batch);
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t j = 0; j < width; ++j) {
            positions[static_cast<std::size_t>(b) * width + j] =
                valid[b] == 0 ? 0 : c.history[b] + std::min(j, valid[b] - 1);
        }
    }
    const DeviceBuffer dq = to_device(q), dk = to_device(k), dv = to_device(v);
    const DeviceBuffer dp     = to_device(positions);
    const DeviceBuffer drows  = to_device(rows);
    const DeviceBuffer dvalid = to_device(valid);
    const ops::GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(min_end),
                                             static_cast<std::uint32_t>(max_end)};
    const std::size_t workspace_bytes = ops::gqa_attention_workspace_capacity_bytes(
        kQH, c.codec == Codec::Fq4 ? DType::I8 : DType::BF16, envelope, batch, width, width);
    DeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
    GuardedDeviceBuffer dout(q_elements * 2);
    const std::vector<std::uint16_t> canary(q_elements, kCanary);
    dout.copy_from_host(canary.data(), canary.size() * 2);
    Tensor out(dout.data(), DType::BF16, {kD, kQH, width, batch});
    ops::gqa_attention(Tensor(dq.p, DType::BF16, {kD, kQH, width, batch}),
                       Tensor(dk.p, DType::BF16, {kD, kKVH, width, batch}),
                       Tensor(dv.p, DType::BF16, {kD, kKVH, width, batch}),
                       Tensor(dp.p, DType::I32, {width, batch}),
                       masked ? Tensor(dvalid.p, DType::I32, {batch}) : Tensor{},
                       Tensor(drows.p, DType::I32, {batch}), kScale, cache.batch_view(), envelope,
                       workspace, out, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> a1(q_elements);
    dout.copy_to_host(a1.data(), a1.size() * 2);

    // Exact cache: every valid column encoded, nothing else touched.
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t j = 0; j < valid[b]; ++j) {
            for (std::int32_t head = 0; head < kKVH; ++head) {
                const std::size_t offset =
                    ((static_cast<std::size_t>(b) * width + j) * kKVH + head) * kD;
                cache.encode_into(expected, rows[b], c.history[b] + j, head, &k[offset],
                                  &v[offset]);
            }
        }
    }
    const CacheBytes after = cache.snapshot();
    int failures           = verify_bytes(label + " cache", after, expected);

    // Attention: invalid columns exact zero, valid columns against the oracle.
    std::vector<double> got, reference;
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t j = valid[b]; j < width; ++j) {
            const std::size_t base = (static_cast<std::size_t>(b) * width + j) * kQH * kD;
            for (std::size_t i = 0; i < static_cast<std::size_t>(kQH) * kD; ++i) {
                if (a1[base + i] != 0) {
                    std::cerr << label << ": invalid column b=" << b << " j=" << j
                              << " is not exact zero\n";
                    ++failures;
                    break;
                }
            }
        }
        if (valid[b] == 0) { continue; }
        const std::vector<std::int32_t> columns = selected_columns(valid[b]);
        std::vector<const std::uint16_t*> queries;
        std::vector<std::int32_t> column_positions;
        for (std::int32_t j : columns) {
            queries.push_back(&q[(static_cast<std::size_t>(b) * width + j) * kQH * kD]);
            column_positions.push_back(c.history[b] + j);
        }
        const std::vector<double> ideal =
            paged_oracle(cache, after, rows[b], queries, column_positions);
        reference.insert(reference.end(), ideal.begin(), ideal.end());
        for (std::int32_t j : columns) {
            const std::size_t base = (static_cast<std::size_t>(b) * width + j) * kQH * kD;
            for (std::size_t i = 0; i < static_cast<std::size_t>(kQH) * kD; ++i) {
                got.push_back(bf16(a1[base + i]));
            }
        }
    }
    const ReductionCriterion criterion = c.codec == Codec::Fq4 ? kFq4Criterion : kBf16Criterion;
    failures += verify_reduction(label, got, reference, criterion);

    if (batch == 1 && !masked) {
        // A3 over the populated cache equals A1 bit for bit and leaves the cache unchanged.
        dout.copy_from_host(canary.data(), canary.size() * 2);
        ops::gqa_attention_cached(Tensor(dq.p, DType::BF16, {kD, kQH, width}),
                                  Tensor(dp.p, DType::I32, {width}), kScale,
                                  cache.row_view(rows[0]), envelope, workspace, out, nullptr);
        cuda_synchronize();
        std::vector<std::uint16_t> a3(q_elements);
        dout.copy_to_host(a3.data(), a3.size() * 2);
        failures += verify_exact((label + " A3 == A1").c_str(), a3, a1);
        failures += verify_bytes(label + " A3 cache unchanged", cache.snapshot(), after);
        // A2 rewriting the chunk reproduces A1's bytes.
        append_a2(cache, rows[0], k.data(), v.data(), c.history[0], width);
        failures += verify_bytes(label + " A2 rewrite", cache.snapshot(), after);
    }
    failures += dout.verify_guards(label + " out");
    failures += cache.verify_guards(label);
    std::printf("%s %s workspace=%zu bytes\n", failures == 0 ? "PASS" : "FAIL", label.c_str(),
                workspace_bytes);
    return failures;
}

// fq4g32 encoder edges through A2: ties, span == 0 (abs(high) fallback), all-zero, negative-only,
// positive-only, tiny (subnormal FP16 scale) and wide groups, at a page-crossing position.
int run_encoder_edges() {
    // The host encoder itself: ties round half to even.
    {
        std::uint16_t record[kD];
        for (int d = 0; d < kD; ++d) { record[d] = f32_to_bf16(d % 32 == 31 ? 15.0f / 16 : 0.0f); }
        record[1] = f32_to_bf16(1.0f / 32); // x/s - o = 0.5 -> 0
        record[2] = f32_to_bf16(3.0f / 32); // 1.5 -> 2
        record[3] = f32_to_bf16(5.0f / 32); // 2.5 -> 2
        record[4] = f32_to_bf16(7.0f / 32); // 3.5 -> 4
        std::uint8_t codes[kFq4RecordBytes];
        std::uint16_t meta[kFq4MetaHalves];
        fq4_encode(record, codes, meta);
        const auto code = [&](int d) { return (codes[d / 2] >> (4 * (d & 1))) & 15; };
        if (code(1) != 0 || code(2) != 2 || code(3) != 2 || code(4) != 4 || code(31) != 15 ||
            f16_bits_to_f32(meta[0]) != 1.0f / 16 || meta[1] != 0) {
            std::cerr << "fq4 host encoder tie sanity failed\n";
            return 1;
        }
    }
    int failures                   = 0;
    constexpr std::int32_t kTokens = 12;
    constexpr std::int32_t kFirst  = 58;
    for (Mapping mapping : {Mapping::Identity, Mapping::Offset, Mapping::Fragmented}) {
        PagedCache cache(Codec::Fq4, 2, 3, mapping, 91u);
        CacheBytes expected = cache.snapshot();
        std::vector<std::uint16_t> k(static_cast<std::size_t>(kD) * kKVH * kTokens);
        std::vector<std::uint16_t> v(k.size());
        Random random(5);
        for (std::size_t group = 0; group < k.size() / 32; ++group) {
            for (std::vector<std::uint16_t>* plane : {&k, &v}) {
                std::uint16_t* values = plane->data() + group * 32;
                const int kind        = random.below(9);
                for (int i = 0; i < 32; ++i) {
                    float x = 0.0f;
                    switch (kind) {
                    case 0: // lo = 0, s = 1/16: half-integer x/s are exact ties
                        x = (i == 31  ? 15.0f
                             : i == 0 ? 0.0f
                                      : static_cast<float>(random.below(31)) * 0.5f) /
                            16;
                        break;
                    case 1:
                        x = 0.75f;
                        break; // span 0, positive
                    case 2:
                        x = -1.25f;
                        break; // span 0, negative
                    case 3:
                        x = 0.0f;
                        break; // all zero
                    case 4:
                        x = -1.0f - std::fabs(random.uniform(2.0f));
                        break; // negative-only
                    case 5:
                        x = 2.0f + std::fabs(random.uniform(2.0f));
                        break; // positive-only
                    case 6:
                        x = random.uniform(3.0e-6f);
                        break; // subnormal scale
                    case 7:
                        x = random.uniform(300.0f);
                        break; // wide
                    default:
                        x = random.uniform(1.7f);
                        break;
                    }
                    values[i] = f32_to_bf16(x);
                }
            }
        }
        append_a2(cache, 1, k.data(), v.data(), kFirst, kTokens);
        for (std::int32_t t = 0; t < kTokens; ++t) {
            for (std::int32_t head = 0; head < kKVH; ++head) {
                const std::size_t offset = (static_cast<std::size_t>(t) * kKVH + head) * kD;
                cache.encode_into(expected, 1, kFirst + t, head, &k[offset], &v[offset]);
            }
        }
        const std::string label = std::string("fq4g32 encoder edges ") + mapping_name(mapping);
        const int case_failures =
            verify_bytes(label, cache.snapshot(), expected) + cache.verify_guards(label);
        std::printf("%s %s\n", case_failures == 0 ? "PASS" : "FAIL", label.c_str());
        failures += case_failures;
    }
    return failures;
}

int run_paged_cases() {
    int failures = 0;
    for (Codec codec : {Codec::Bf16, Codec::Fq4}) {
        const std::vector<PagedCase> cases = {
            {codec, Mapping::Identity, 1, {0}, {}, {}, 1u},
            {codec, Mapping::Offset, 1, {61}, {}, {}, 2u},
            {codec, Mapping::Fragmented, 15, {61}, {}, {}, 3u},
            {codec, Mapping::Identity, 16, {63}, {}, {}, 4u},
            {codec, Mapping::Offset, 17, {64}, {}, {}, 5u},
            {codec, Mapping::Fragmented, 64, {1000}, {}, {}, 6u},
            {codec, Mapping::Identity, 300, {37}, {}, {}, 7u},
            {codec, Mapping::Offset, 2048, {5}, {}, {}, 8u},
            {codec, Mapping::Fragmented, 8192, {3000}, {}, {}, 9u},
            {codec, Mapping::Identity, 1, {131071}, {}, {}, 10u},
            {codec, Mapping::Fragmented, 16, {200000}, {}, {}, 11u},
            {codec, Mapping::Identity, 1, {0, 5000}, {}, {}, 12u},
            {codec, Mapping::Offset, 2, {7, 64, 4000}, {}, {2, 0, 1}, 13u},
            {codec, Mapping::Fragmented, 16, {63, 0, 777, 20000}, {16, 5, 0, 1}, {2, 0, 3, 1}, 14u},
            {codec, Mapping::Identity, 7, {1, 2, 3, 4, 5}, {7, 0, 3, 6, 1}, {}, 15u},
            {codec,
             Mapping::Fragmented,
             3,
             {0, 100, 100000, 64, 65, 9, 1000, 40000},
             {3, 2, 1, 0, 3, 3, 1, 2},
             {7, 6, 5, 4, 3, 2, 1, 0},
             16u},
            {codec, Mapping::Offset, 1, {70000, 1, 63, 64, 128, 3000, 50000, 2}, {}, {}, 17u},
        };
        for (const PagedCase& c : cases) { failures += run_paged_case(c); }
    }
    // Large V: the FP16 P.V tile partials of the fq4g32 route stay in range and accurate.
    failures += run_paged_case({Codec::Fq4, Mapping::Offset, 300, {5000}, {}, {}, 20u, 512.0f});
    failures += run_paged_case({Codec::Fq4, Mapping::Identity, 1, {40000}, {}, {}, 21u, 512.0f});
    // Visible-key envelope maximum on the compact cache: the last visible key is 1,048,575.
    failures += run_paged_case({Codec::Fq4, Mapping::Identity, 4, {1048572}, {}, {}, 18u});
    failures +=
        run_paged_case({Codec::Fq4, Mapping::Identity, 16, {1048560, 300000}, {16, 9}, {}, 19u});
    return failures;
}

// ---------------------------------------------------------------------------------------------
// Batch invariance: a row's A1 output bits do not depend on the batch it runs in, its index, the
// other rows' lengths and masks, or the envelope (tight, or the capacity a captured graph uses).

// One row's call inputs, [128,32,W] q and [128,2,W] k/v, from its own seed.
struct RowInput {
    std::vector<std::uint16_t> q, k, v;
};

RowInput row_input(std::uint32_t seed, std::int32_t width) {
    RowInput input;
    input.q.resize(static_cast<std::size_t>(kD) * kQH * width);
    input.k.resize(static_cast<std::size_t>(kD) * kKVH * width);
    input.v.resize(input.k.size());
    fill_bf16(input.q, seed * 7u + 1u, 6.7f);
    fill_bf16(input.k, seed * 7u + 2u, 1.7f);
    fill_bf16(input.v, seed * 7u + 3u, 1.0f);
    return input;
}

// One A1 call over rows (table row, history, valid columns, inputs); returns out [128,32,W,B].
struct BatchRow {
    std::int32_t table_row;
    std::int32_t history;
    std::int32_t valid;
    const RowInput* input;
};

std::vector<std::uint16_t> paged_call(PagedCache& cache, std::int32_t width,
                                      const std::vector<BatchRow>& rows, std::uint32_t max_keys,
                                      DeviceBuffer& workspace_buffer) {
    const std::int32_t batch = static_cast<std::int32_t>(rows.size());
    std::vector<std::uint16_t> q, k, v;
    std::vector<std::int32_t> positions, table_rows, valid;
    for (const BatchRow& row : rows) {
        q.insert(q.end(), row.input->q.begin(), row.input->q.end());
        k.insert(k.end(), row.input->k.begin(), row.input->k.end());
        v.insert(v.end(), row.input->v.begin(), row.input->v.end());
        for (std::int32_t j = 0; j < width; ++j) {
            positions.push_back(row.valid == 0 ? 0 : row.history + std::min(j, row.valid - 1));
        }
        table_rows.push_back(row.table_row);
        valid.push_back(row.valid);
    }
    const DeviceBuffer dq = to_device(q), dk = to_device(k), dv = to_device(v);
    const DeviceBuffer dp = to_device(positions), drows = to_device(table_rows);
    const DeviceBuffer dvalid = to_device(valid);
    DeviceBuffer dout(q.size() * 2);
    Tensor out(dout.p, DType::BF16, {kD, kQH, width, batch});
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.p, workspace_buffer.bytes});
    ops::gqa_attention(Tensor(dq.p, DType::BF16, {kD, kQH, width, batch}),
                       Tensor(dk.p, DType::BF16, {kD, kKVH, width, batch}),
                       Tensor(dv.p, DType::BF16, {kD, kKVH, width, batch}),
                       Tensor(dp.p, DType::I32, {width, batch}),
                       Tensor(dvalid.p, DType::I32, {batch}), Tensor(drows.p, DType::I32, {batch}),
                       kScale, cache.batch_view(), ops::GqaExecutionEnvelope{1, max_keys},
                       workspace, out, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> result(q.size());
    dout.copy_to_host(result.data(), result.size() * 2);
    return result;
}

std::span<const std::uint16_t> row_output(const std::vector<std::uint16_t>& out, std::int32_t width,
                                          std::int32_t b) {
    const std::size_t row = static_cast<std::size_t>(kD) * kQH * width;
    return {out.data() + row * b, row};
}

int run_paged_invariance(Codec codec) {
    constexpr std::int32_t kRows               = 8;
    constexpr std::int32_t kCapacity           = 65536;
    const std::vector<std::int32_t> neighbours = {7, 640, 3000, 20000, 64000, 129, 40000};
    const std::size_t record_bytes = static_cast<std::size_t>(codec == Codec::Fq4 ? 80 : 256) * 2;
    if (insufficient_cuda_memory(record_bytes * kKVH * kCapacity * kRows + (256u << 20))) {
        return 0;
    }
    PagedCache cache(codec, kRows, kCapacity / kPage, Mapping::Fragmented, 77u);
    const auto fill_history = [&](std::int32_t row, std::int32_t length) {
        std::vector<std::uint16_t> k(static_cast<std::size_t>(kD) * kKVH * length), v(k.size());
        fill_bf16(k, 501u + static_cast<std::uint32_t>(row) * 2u, 1.7f);
        fill_bf16(v, 502u + static_cast<std::uint32_t>(row) * 2u, 1.0f);
        append_a2(cache, row, k.data(), v.data(), 0, length);
    };
    fill_history(0, 60000);
    for (std::int32_t r = 1; r < kRows; ++r) {
        fill_history(r, neighbours[static_cast<std::size_t>(r - 1)]);
    }
    const DType dtype = codec == Codec::Fq4 ? DType::I8 : DType::BF16;
    int failures      = 0;
    for (std::int32_t width : {1, 2, 4, 8, 12, 16}) {
        std::size_t workspace_bytes = 256;
        for (std::int32_t batch = 1; batch <= kRows; ++batch) {
            workspace_bytes =
                std::max(workspace_bytes, ops::gqa_attention_workspace_capacity_bytes(
                                              kQH, dtype, {1, kCapacity}, batch, width, width));
        }
        DeviceBuffer workspace(workspace_bytes);
        std::vector<RowInput> inputs;
        for (std::int32_t r = 0; r < kRows; ++r) {
            inputs.push_back(row_input(900u + static_cast<std::uint32_t>(r * 31 + width), width));
        }
        int checked = 0, differing = 0;
        for (std::int32_t history : {0, 100, 1000, 4500, 33000, 59000}) {
            for (std::int32_t valid : {width, std::max(1, width - 3)}) {
                if (valid != width && width == 1) { continue; }
                const BatchRow target{0, history, valid, &inputs[0]};
                const std::vector<std::uint16_t> alone = paged_call(
                    cache, width, {target},
                    static_cast<std::uint32_t>(std::max(history + valid, width)), workspace);
                const std::span<const std::uint16_t> expected = row_output(alone, width, 0);
                for (std::int32_t batch = 2; batch <= kRows; ++batch) {
                    for (const bool loose : {false, true}) {
                        std::vector<BatchRow> rows;
                        std::int32_t max_end = std::max(history + valid, width);
                        for (std::int32_t r = 1; r < batch; ++r) {
                            const std::int32_t length = neighbours[static_cast<std::size_t>(r - 1)];
                            const std::int32_t mask   = (r * 5 + width + batch) % (width + 1);
                            rows.push_back({r, length, mask, &inputs[static_cast<std::size_t>(r)]});
                            if (mask > 0) { max_end = std::max(max_end, length + mask); }
                        }
                        const std::int32_t index = (batch * 3 + width + (loose ? 1 : 0)) % batch;
                        rows.insert(rows.begin() + index, target);
                        const std::vector<std::uint16_t> out = paged_call(
                            cache, width, rows,
                            static_cast<std::uint32_t>(loose ? kCapacity : max_end), workspace);
                        const std::span<const std::uint16_t> got = row_output(out, width, index);
                        ++checked;
                        if (!std::equal(got.begin(), got.end(), expected.begin())) {
                            if (differing++ < 4) {
                                std::cerr << "d128 A1 " << codec_name(codec) << " W=" << width
                                          << " L=" << history << " valid=" << valid
                                          << " B=" << batch << " index=" << index
                                          << (loose ? " capacity" : " tight")
                                          << " envelope: row output differs from the row alone\n";
                            }
                        }
                    }
                }
            }
            if (width == 1 || width == 16) {
                // A3 under the capacity envelope equals A1 alone.
                const BatchRow target{0, history, width, &inputs[0]};
                const std::vector<std::uint16_t> alone = paged_call(
                    cache, width, {target}, static_cast<std::uint32_t>(history + width), workspace);
                std::vector<std::int32_t> positions(static_cast<std::size_t>(width));
                std::iota(positions.begin(), positions.end(), history);
                const DeviceBuffer dq = to_device(inputs[0].q), dp = to_device(positions);
                DeviceBuffer dout(inputs[0].q.size() * 2);
                Tensor out(dout.p, DType::BF16, {kD, kQH, width});
                WorkspaceArena arena(DeviceSpan{workspace.p, workspace.bytes});
                ops::gqa_attention_cached(Tensor(dq.p, DType::BF16, {kD, kQH, width}),
                                          Tensor(dp.p, DType::I32, {width}), kScale,
                                          cache.row_view(0), {1, kCapacity}, arena, out, nullptr);
                cuda_synchronize();
                std::vector<std::uint16_t> a3(inputs[0].q.size());
                dout.copy_to_host(a3.data(), a3.size() * 2);
                ++checked;
                if (a3 != alone) {
                    ++differing;
                    std::cerr << "d128 A3 " << codec_name(codec) << " W=" << width
                              << " L=" << history << " capacity envelope differs from A1 alone\n";
                }
            }
        }
        std::printf("%s d128 A1 %s W=%d batch invariance (%d calls)\n",
                    differing == 0 ? "PASS" : "FAIL", codec_name(codec), width, checked);
        failures += differing;
    }
    failures += cache.verify_guards("d128 invariance");
    return failures;
}

// ---------------------------------------------------------------------------------------------
// causal_swa over the ring, committed through the cyclic kv_cache_append_prefix.

class SwaHarness {
public:
    explicit SwaHarness(std::int32_t lanes)
        : lanes_(lanes), history_(static_cast<std::size_t>(lanes)), ring_k_(ring_bytes()),
          ring_v_(ring_bytes()) {
        ring_k_.fill(0xff);
        ring_v_.fill(0xff);
        workspace_bytes_ = 0;
        for (std::int32_t b = 1; b <= 8; ++b) {
            workspace_bytes_ =
                std::max(workspace_bytes_,
                         ops::causal_swa_workspace_capacity_bytes(b, 1, b == 1 ? 8192 : 16));
        }
        workspace_buffer_ = DeviceBuffer(std::max<std::size_t>(workspace_bytes_, 256));
    }

    [[nodiscard]] std::size_t workspace_bytes() const { return workspace_bytes_; }

    [[nodiscard]] std::int32_t length(std::int32_t lane) const {
        return static_cast<std::int32_t>(history_[static_cast<std::size_t>(lane)].size() /
                                         (2 * kKVH * kD));
    }

    // One call: attention over lanes with `valid` columns, then commit `accept` columns
    // (for B=1 wide calls the last min(accept, 2048) of them).
    int step(const std::vector<std::int32_t>& lanes, std::int32_t width,
             const std::vector<std::int32_t>& valid_in, const std::vector<std::int32_t>& accept,
             std::uint32_t seed) {
        const std::int32_t batch = static_cast<std::int32_t>(lanes.size());
        const bool masked        = !valid_in.empty();
        std::vector<std::int32_t> valid =
            masked ? valid_in : std::vector<std::int32_t>(lanes.size(), width);
        const std::size_t q_elements  = static_cast<std::size_t>(kD) * kQH * width * batch;
        const std::size_t kv_elements = static_cast<std::size_t>(kD) * kKVH * width * batch;
        std::vector<std::uint16_t> q(q_elements), k(kv_elements), v(kv_elements);
        fill_bf16(q, seed * 3u + 1u, 6.7f);
        fill_bf16(k, seed * 3u + 2u, 1.7f);
        fill_bf16(v, seed * 3u + 3u, 1.0f);
        std::vector<std::int32_t> positions(static_cast<std::size_t>(width) * batch);
        for (std::int32_t b = 0; b < batch; ++b) {
            const std::int32_t base = length(lanes[b]);
            for (std::int32_t j = 0; j < width; ++j) {
                positions[static_cast<std::size_t>(b) * width + j] =
                    valid[b] == 0 ? 0 : base + std::min(j, valid[b] - 1);
            }
        }
        const DeviceBuffer dq = to_device(q), dk = to_device(k), dv = to_device(v);
        const DeviceBuffer dp = to_device(positions), dl = to_device(lanes);
        const DeviceBuffer dvalid = to_device(valid);
        GuardedDeviceBuffer dout(q_elements * 2);
        const std::vector<std::uint16_t> canary(q_elements, kCanary);
        dout.copy_from_host(canary.data(), canary.size() * 2);
        Tensor out(dout.data(), DType::BF16, {kD, kQH, width, batch});
        WorkspaceArena workspace(DeviceSpan{workspace_buffer_.p, workspace_buffer_.bytes});
        ops::causal_swa(Tensor(dq.p, DType::BF16, {kD, kQH, width, batch}),
                        Tensor(dk.p, DType::BF16, {kD, kKVH, width, batch}),
                        Tensor(dv.p, DType::BF16, {kD, kKVH, width, batch}),
                        Tensor(dp.p, DType::I32, {width, batch}),
                        masked ? Tensor(dvalid.p, DType::I32, {batch}) : Tensor{},
                        Tensor(dl.p, DType::I32, {batch}), kScale, view(), workspace, out, nullptr);
        cuda_synchronize();
        std::vector<std::uint16_t> result(q_elements);
        dout.copy_to_host(result.data(), result.size() * 2);

        std::string label =
            "causal_swa B=" + std::to_string(batch) + " W=" + std::to_string(width) + " L=";
        for (std::int32_t b = 0; b < batch; ++b) {
            label += (b ? "," : "") + std::to_string(length(lanes[b]));
        }
        int failures = dout.verify_guards(label + " out");
        std::vector<double> got, reference;
        for (std::int32_t b = 0; b < batch; ++b) {
            for (std::int32_t j = valid[b]; j < width; ++j) {
                const std::size_t base = (static_cast<std::size_t>(b) * width + j) * kQH * kD;
                if (!std::all_of(result.begin() + static_cast<std::ptrdiff_t>(base),
                                 result.begin() + static_cast<std::ptrdiff_t>(base + kQH * kD),
                                 [](std::uint16_t x) { return x == 0; })) {
                    std::cerr << label << ": invalid column not exact zero\n";
                    ++failures;
                }
            }
            const std::vector<std::int32_t> columns = selected_columns(valid[b]);
            const std::vector<double> ideal         = oracle(lanes[b], q, k, v, b, width, columns);
            reference.insert(reference.end(), ideal.begin(), ideal.end());
            for (std::int32_t j : columns) {
                const std::size_t base = (static_cast<std::size_t>(b) * width + j) * kQH * kD;
                for (std::size_t i = 0; i < static_cast<std::size_t>(kQH) * kD; ++i) {
                    got.push_back(bf16(result[base + i]));
                }
            }
        }
        if (!got.empty()) { failures += verify_reduction(label, got, reference, kBf16Criterion); }

        // Commit the accepted prefix (B=1 wide: its last ring-capacity columns).
        std::vector<std::int32_t> counts(static_cast<std::size_t>(batch));
        std::int32_t skip = 0;
        if (batch == 1 && accept[0] > kWindow) { skip = accept[0] - kWindow; }
        std::int32_t max_count = 0;
        for (std::int32_t b = 0; b < batch; ++b) {
            counts[b] = accept[b] - skip;
            max_count = std::max(max_count, counts[b]);
        }
        const std::int32_t commit_width = width - skip;
        const DeviceBuffer dcounts      = to_device(counts);
        const auto kv_offset            = static_cast<std::ptrdiff_t>(kD) * kKVH * skip;
        ops::kv_cache_append_prefix(
            Tensor(static_cast<std::uint16_t*>(dk.p) + kv_offset, DType::BF16,
                   {kD, kKVH, commit_width, batch}),
            Tensor(static_cast<std::uint16_t*>(dv.p) + kv_offset, DType::BF16,
                   {kD, kKVH, commit_width, batch}),
            Tensor(static_cast<std::int32_t*>(dp.p) + skip, DType::I32, {commit_width, batch}),
            Tensor(dcounts.p, DType::I32, {batch}), Tensor(dl.p, DType::I32, {batch}),
            {0, static_cast<std::uint32_t>(max_count)}, view(), nullptr);
        cuda_synchronize();
        for (std::int32_t b = 0; b < batch; ++b) {
            std::vector<std::uint16_t>& h = history_[static_cast<std::size_t>(lanes[b])];
            for (std::int32_t j = 0; j < accept[b]; ++j) {
                const std::size_t offset = (static_cast<std::size_t>(b) * width + j) * kKVH * kD;
                h.insert(h.end(), k.begin() + static_cast<std::ptrdiff_t>(offset),
                         k.begin() + static_cast<std::ptrdiff_t>(offset + kKVH * kD));
                h.insert(h.end(), v.begin() + static_cast<std::ptrdiff_t>(offset),
                         v.begin() + static_cast<std::ptrdiff_t>(offset + kKVH * kD));
            }
        }
        std::printf("%s %s\n", failures == 0 ? "PASS" : "FAIL", label.c_str());
        return failures;
    }

    // One causal_swa call without a commit, each row's q/k/v from its own seed; returns out.
    std::vector<std::uint16_t> attend(const std::vector<std::int32_t>& lanes, std::int32_t width,
                                      const std::vector<std::int32_t>& valid,
                                      const std::vector<std::uint32_t>& seeds) {
        const std::int32_t batch = static_cast<std::int32_t>(lanes.size());
        std::vector<std::uint16_t> q, k, v;
        std::vector<std::int32_t> positions;
        for (std::int32_t b = 0; b < batch; ++b) {
            const RowInput input = row_input(seeds[static_cast<std::size_t>(b)], width);
            q.insert(q.end(), input.q.begin(), input.q.end());
            k.insert(k.end(), input.k.begin(), input.k.end());
            v.insert(v.end(), input.v.begin(), input.v.end());
            const std::int32_t base = length(lanes[static_cast<std::size_t>(b)]);
            const std::int32_t live = valid[static_cast<std::size_t>(b)];
            for (std::int32_t j = 0; j < width; ++j) {
                positions.push_back(live == 0 ? 0 : base + std::min(j, live - 1));
            }
        }
        const DeviceBuffer dq = to_device(q), dk = to_device(k), dv = to_device(v);
        const DeviceBuffer dp = to_device(positions), dl = to_device(lanes);
        const DeviceBuffer dvalid = to_device(valid);
        DeviceBuffer dout(q.size() * 2);
        Tensor out(dout.p, DType::BF16, {kD, kQH, width, batch});
        WorkspaceArena workspace(DeviceSpan{workspace_buffer_.p, workspace_buffer_.bytes});
        ops::causal_swa(Tensor(dq.p, DType::BF16, {kD, kQH, width, batch}),
                        Tensor(dk.p, DType::BF16, {kD, kKVH, width, batch}),
                        Tensor(dv.p, DType::BF16, {kD, kKVH, width, batch}),
                        Tensor(dp.p, DType::I32, {width, batch}),
                        Tensor(dvalid.p, DType::I32, {batch}), Tensor(dl.p, DType::I32, {batch}),
                        kScale, view(), workspace, out, nullptr);
        cuda_synchronize();
        std::vector<std::uint16_t> result(q.size());
        dout.copy_to_host(result.data(), result.size() * 2);
        return result;
    }

    // Ring bytes equal the last committed position of each slot; untouched slots keep poison.
    int verify_ring() const {
        const std::size_t elements = ring_bytes() / 2;
        std::vector<std::uint16_t> k(elements), v(elements);
        ring_k_.copy_to_host(k.data(), ring_bytes());
        ring_v_.copy_to_host(v.data(), ring_bytes());
        std::vector<std::uint16_t> ek(elements, 0xffffu), ev(elements, 0xffffu);
        for (std::int32_t lane = 0; lane < lanes_; ++lane) {
            const std::vector<std::uint16_t>& h = history_[static_cast<std::size_t>(lane)];
            for (std::int32_t x = 0; x < length(lane); ++x) {
                for (std::int32_t head = 0; head < kKVH; ++head) {
                    const std::size_t slot =
                        ((static_cast<std::size_t>(lane) * kKVH + head) * kWindow + (x % kWindow)) *
                        kD;
                    const std::size_t source = (static_cast<std::size_t>(x) * 2 * kKVH) * kD;
                    std::memcpy(&ek[slot], &h[source + static_cast<std::size_t>(head) * kD],
                                kD * 2);
                    std::memcpy(&ev[slot], &h[source + static_cast<std::size_t>(kKVH + head) * kD],
                                kD * 2);
                }
            }
        }
        int failures = verify_exact("causal_swa ring k after commits", k, ek);
        failures += verify_exact("causal_swa ring v after commits", v, ev);
        failures += ring_k_.verify_guards("ring k") + ring_v_.verify_guards("ring v");
        std::printf("%s kv_cache_append_prefix cyclic Hkv=2 ring contents\n",
                    failures == 0 ? "PASS" : "FAIL");
        return failures;
    }

private:
    [[nodiscard]] std::size_t ring_bytes() const {
        return static_cast<std::size_t>(kD) * kWindow * kKVH * lanes_ * 2;
    }

    CyclicKVCacheLayerView view() {
        CyclicKVCacheLayerView ring;
        ring.k               = Tensor(ring_k_.data(), DType::BF16, {kD, kWindow, kKVH, lanes_});
        ring.v               = Tensor(ring_v_.data(), DType::BF16, {kD, kWindow, kKVH, lanes_});
        ring.capacity        = kWindow;
        ring.padded_capacity = kWindow;
        ring.num_kv_heads    = kKVH;
        ring.head_dim        = kD;
        ring.lane_capacity   = lanes_;
        return ring;
    }

    // FP64 sliding-window oracle from the full absolute history: keys x in [p-2047, p].
    std::vector<double> oracle(std::int32_t lane, const std::vector<std::uint16_t>& q,
                               const std::vector<std::uint16_t>& k,
                               const std::vector<std::uint16_t>& v, std::int32_t b,
                               std::int32_t width, const std::vector<std::int32_t>& columns) const {
        const std::vector<std::uint16_t>& h = history_[static_cast<std::size_t>(lane)];
        const std::int32_t base             = length(lane);
        const auto key_row                  = [&](std::int32_t x, std::int32_t head,
                                 bool key) -> const std::uint16_t* {
            if (x < base) {
                return &h[(static_cast<std::size_t>(x) * 2 * kKVH + (key ? 0 : kKVH) + head) * kD];
            }
            const std::size_t offset =
                ((static_cast<std::size_t>(b) * width + (x - base)) * kKVH + head) * kD;
            return key ? &k[offset] : &v[offset];
        };
        std::vector<double> out(columns.size() * kQH * kD);
        parallel_for(columns.size() * kQH, [&](std::size_t task) {
            const std::int32_t j      = columns[task / kQH];
            const std::int32_t q_head = static_cast<std::int32_t>(task % kQH);
            const std::int32_t head   = q_head / kGroup;
            const std::int32_t p      = base + j;
            const std::int32_t lo     = std::max(0, p - (kWindow - 1));
            const std::uint16_t* query =
                &q[((static_cast<std::size_t>(b) * width + j) * kQH + q_head) * kD];
            std::vector<double> scores(static_cast<std::size_t>(p - lo + 1));
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::int32_t x = lo; x <= p; ++x) {
                const std::uint16_t* key = key_row(x, head, true);
                double dot               = 0.0;
                for (int d = 0; d < kD; ++d) {
                    dot += static_cast<double>(bf16(query[d])) * bf16(key[d]);
                }
                scores[static_cast<std::size_t>(x - lo)] = dot * static_cast<double>(kScale);
                maximum = std::max(maximum, scores[static_cast<std::size_t>(x - lo)]);
            }
            double sum = 0.0, acc[kD] = {};
            for (std::int32_t x = lo; x <= p; ++x) {
                const double weight = std::exp(scores[static_cast<std::size_t>(x - lo)] - maximum);
                sum += weight;
                const std::uint16_t* value = key_row(x, head, false);
                for (int d = 0; d < kD; ++d) { acc[d] += weight * bf16(value[d]); }
            }
            double* destination = &out[task * kD];
            for (int d = 0; d < kD; ++d) { destination[d] = acc[d] / sum; }
        });
        return out;
    }

    std::int32_t lanes_;
    std::vector<std::vector<std::uint16_t>> history_; // per position: K heads then V heads
    GuardedDeviceBuffer ring_k_, ring_v_;
    std::size_t workspace_bytes_;
    DeviceBuffer workspace_buffer_{256};
};

int run_swa_cases() {
    SwaHarness swa(8);
    int failures       = 0;
    std::uint32_t seed = 100;
    // Prefill chunks (B=1, every W); a chunk wider than the ring commits its last 2048 columns.
    const std::vector<std::vector<std::int32_t>> chunks = {{1, 100, 2047, 1, 2049},
                                                           {4100, 16},
                                                           {2048, 2048, 5},
                                                           {},
                                                           {64},
                                                           {3000},
                                                           {2047},
                                                           {2049, 300}};
    for (std::int32_t lane = 0; lane < 8; ++lane) {
        for (std::int32_t width : chunks[static_cast<std::size_t>(lane)]) {
            failures += swa.step({lane}, width, {}, {width}, ++seed);
        }
    }
    // Speculative verify: rejected drafts never enter the ring.
    failures += swa.step({5, 3, 0, 6}, 16, {16, 3, 0, 16}, {7, 3, 0, 16}, ++seed);
    failures += swa.step({5, 3, 0, 6}, 16, {}, {16, 1, 2, 9}, ++seed);
    failures += swa.step({2}, 16, {}, {4}, ++seed);
    failures += swa.step({1, 7}, 2, {}, {1, 2}, ++seed);
    // Compact decode.
    for (int round = 0; round < 3; ++round) {
        failures += swa.step({7, 6, 5, 4, 3, 2, 1, 0}, 1, {}, {1, 1, 1, 1, 1, 1, 1, 1}, ++seed);
    }
    failures += swa.step({4, 1, 6}, 5, {5, 0, 2}, {5, 0, 1}, ++seed);
    failures += swa.verify_ring();

    // Batch invariance: a lane's output bits alone equal those in batches of 2..8 at any index,
    // whatever the other lanes' lengths and masks.
    for (std::int32_t width : {1, 2, 4, 8, 12, 16}) {
        int checked = 0, differing = 0;
        for (std::int32_t target : {0, 3, 4}) {
            for (std::int32_t valid : {width, std::max(1, width - 3)}) {
                if (valid != width && width == 1) { continue; }
                const std::uint32_t target_seed = 7000u + static_cast<std::uint32_t>(width);
                const std::vector<std::uint16_t> alone =
                    swa.attend({target}, width, {valid}, {target_seed});
                const std::span<const std::uint16_t> expected = row_output(alone, width, 0);
                for (std::int32_t batch = 2; batch <= 8; ++batch) {
                    std::vector<std::int32_t> lanes, masks;
                    std::vector<std::uint32_t> seeds;
                    for (std::int32_t lane = 0; lane < 8 && std::ssize(lanes) < batch - 1; ++lane) {
                        if (lane == target) { continue; }
                        lanes.push_back(lane);
                        masks.push_back((lane * 3 + width + batch) % (width + 1));
                        seeds.push_back(7100u + static_cast<std::uint32_t>(lane));
                    }
                    const std::int32_t index = (batch * 5 + width) % batch;
                    lanes.insert(lanes.begin() + index, target);
                    masks.insert(masks.begin() + index, valid);
                    seeds.insert(seeds.begin() + index, target_seed);
                    const std::vector<std::uint16_t> out = swa.attend(lanes, width, masks, seeds);
                    const std::span<const std::uint16_t> got = row_output(out, width, index);
                    ++checked;
                    if (!std::equal(got.begin(), got.end(), expected.begin()) && differing++ < 4) {
                        std::cerr << "causal_swa W=" << width << " lane=" << target
                                  << " L=" << swa.length(target) << " valid=" << valid
                                  << " B=" << batch << ": row output differs from the row alone\n";
                    }
                }
            }
        }
        std::printf("%s causal_swa W=%d batch invariance (%d calls)\n",
                    differing == 0 ? "PASS" : "FAIL", width, checked);
        failures += differing;
    }
    std::printf("causal_swa workspace (B<=8, W<=16; B=1, W<=8192) = %zu bytes\n",
                swa.workspace_bytes());
    return failures;
}

// ---------------------------------------------------------------------------------------------
// qk_rmsnorm_rope against the FP64 formula with the contract's BF16/FP32 seams.

double bf16_ulp(double magnitude) {
    if (magnitude == 0.0) { return 0x1p-133; }
    int exponent = 0;
    std::frexp(magnitude, &exponent);
    return std::ldexp(1.0, exponent - 8);
}

int run_rope_case(std::int32_t columns, float rope_theta, std::uint32_t seed) {
    constexpr float kEps        = 1.0e-5f;
    constexpr float kMultiplier = 3.87f;
    std::vector<std::uint16_t> q(static_cast<std::size_t>(kD) * kQH * columns);
    std::vector<std::uint16_t> k(static_cast<std::size_t>(kD) * kKVH * columns);
    Random random(seed);
    for (std::size_t row = 0; row < q.size() / kD; ++row) {
        const float amplitude = std::ldexp(1.0f, random.below(16) - 8);
        for (int d = 0; d < kD; ++d) { q[row * kD + d] = f32_to_bf16(random.uniform(amplitude)); }
    }
    for (std::size_t row = 0; row < k.size() / kD; ++row) {
        const float amplitude = std::ldexp(1.0f, random.below(16) - 8);
        for (int d = 0; d < kD; ++d) { k[row * kD + d] = f32_to_bf16(random.uniform(amplitude)); }
    }
    std::vector<std::int32_t> positions(static_cast<std::size_t>(columns));
    for (std::int32_t t = 0; t < columns; ++t) {
        positions[t] = t < 4 ? t : t == 4 ? 1048575 : t == 5 ? 262143 : random.below(1048576);
    }
    const DeviceBuffer dp = to_device(positions);
    GuardedDeviceBuffer dq(q.size() * 2), dk(k.size() * 2);
    dq.copy_from_host(q.data(), q.size() * 2);
    dk.copy_from_host(k.data(), k.size() * 2);
    Tensor tq(dq.data(), DType::BF16, {kD, kQH, columns});
    Tensor tk(dk.data(), DType::BF16, {kD, kKVH, columns});
    ops::qk_rmsnorm_rope(Tensor(dp.p, DType::I32, {columns}), kEps, kMultiplier, rope_theta, tq, tk,
                         nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> out_q(q.size()), out_k(k.size());
    dq.copy_to_host(out_q.data(), out_q.size() * 2);
    dk.copy_to_host(out_k.data(), out_k.size() * 2);

    // Frequencies and angles carry the contract's FP32 roundings.
    float frequency[64];
    for (int i = 0; i < 64; ++i) {
        const auto power = static_cast<float>(std::pow(static_cast<double>(rope_theta), i / 64.0));
        frequency[i]     = 1.0f / power;
    }
    double max_ratio = 0.0;
    int failures     = 0;
    const auto check = [&](const std::vector<std::uint16_t>& in,
                           const std::vector<std::uint16_t>& got, std::int32_t heads, bool is_q) {
        for (std::int32_t t = 0; t < columns; ++t) {
            for (std::int32_t head = 0; head < heads; ++head) {
                const std::size_t base = (static_cast<std::size_t>(t) * heads + head) * kD;
                double mean            = 0.0;
                for (int d = 0; d < kD; ++d) { mean += std::pow(bf16(in[base + d]), 2); }
                mean /= kD;
                const double inverse = 1.0 / std::sqrt(mean + static_cast<double>(kEps));
                double m[kD];
                for (int d = 0; d < kD; ++d) {
                    double n = bf16(f32_to_bf16(static_cast<float>(bf16(in[base + d]) * inverse)));
                    if (is_q) {
                        n = bf16(
                            f32_to_bf16(static_cast<float>(n * static_cast<double>(kMultiplier))));
                    }
                    m[d] = n;
                }
                for (int d = 0; d < kD; ++d) {
                    double reference = m[d];
                    double pair      = std::fabs(m[d]);
                    if (rope_theta > 0.0f) {
                        const int i       = d % 64;
                        const float angle = static_cast<float>(positions[t]) * frequency[i];
                        const double c    = std::cos(static_cast<double>(angle));
                        const double s    = std::sin(static_cast<double>(angle));
                        reference = d < 64 ? m[d] * c - m[d + 64] * s : m[d] * c + m[d - 64] * s;
                        pair      = std::max(std::fabs(m[i]), std::fabs(m[i + 64]));
                    }
                    // One BF16 ulp of the output, plus one of the pair magnitude for a rare
                    // FP32-vs-FP64 flip of the n/m roundings near a BF16 tie.
                    const double limit = bf16_ulp(std::fabs(reference)) + bf16_ulp(pair);
                    const double error = std::fabs(bf16(got[base + d]) - reference);
                    max_ratio          = std::max(max_ratio, error / limit);
                    if (!(error <= limit) && failures++ < 4) {
                        std::cerr << "qk_rmsnorm_rope mismatch t=" << t << " head=" << head
                                  << " d=" << d << " got=" << bf16(got[base + d])
                                  << " ref=" << reference << '\n';
                    }
                }
            }
        }
    };
    check(q, out_q, kQH, true);
    check(k, out_k, kKVH, false);
    failures += dq.verify_guards("rope q") + dk.verify_guards("rope k");
    std::printf("%s qk_rmsnorm_rope N=%d theta=%g max_error/limit=%.3f\n",
                failures == 0 ? "PASS" : "FAIL", columns, static_cast<double>(rope_theta),
                max_ratio);
    return failures;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no CUDA device\n";
            return 0;
        }
        std::fesetround(FE_TONEAREST);
        int failures = run_encoder_edges();
        failures += run_rope_case(4099, 500000.0f, 1u);
        failures += run_rope_case(37, 0.0f, 2u);
        failures += run_paged_cases();
        failures += run_paged_invariance(Codec::Bf16);
        failures += run_paged_invariance(Codec::Fq4);
        failures += run_swa_cases();
        if (failures != 0) {
            std::cerr << failures << " head-128 attention check(s) failed\n";
            return 1;
        }
        std::cout << "head-128 attention: all checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
