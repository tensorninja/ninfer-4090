// Public-contract qualification for sample().
//
// The deterministic branch is checked exactly against an independent CPU
// argmax.  The stochastic branch is checked against one FP64 mathematical
// distribution oracle built from the BF16 values represented at the public
// input.  The test never reproduces the device RNG algorithm or uses another
// production path as a golden.
#include "ninfer/ops/sampling.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

struct Candidate {
    double adjusted = 0.0;
    int token       = 0;
};

struct Distribution {
    std::vector<int> tokens;
    std::vector<double> probabilities;
};

struct RunResult {
    std::vector<int> tokens;
    std::vector<std::vector<int>> counts;
    int integrity_failures = 0;
};

bool same_config(const ops::SamplingConfig& a, const ops::SamplingConfig& b) {
    return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p &&
           a.min_p == b.min_p && a.presence_penalty == b.presence_penalty &&
           a.frequency_penalty == b.frequency_penalty && a.seed == b.seed &&
           a.token_counts == b.token_counts;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

// Device logits in the requested storage dtype plus the exact bytes, for read-only checks.
struct DeviceLogits {
    std::vector<std::uint8_t> bytes;
    DeviceBuffer buffer;
};

DeviceLogits upload_logits(const std::vector<float>& logits, DType dtype) {
    std::vector<std::uint8_t> bytes;
    if (dtype == DType::FP32) {
        bytes.resize(logits.size() * sizeof(float));
        std::memcpy(bytes.data(), logits.data(), bytes.size());
    } else {
        const std::vector<std::uint16_t> bits = bf16_bits(logits);
        bytes.resize(bits.size() * sizeof(std::uint16_t));
        std::memcpy(bytes.data(), bits.data(), bytes.size());
    }
    DeviceBuffer buffer = to_device(bytes);
    return {std::move(bytes), std::move(buffer)};
}

std::vector<float> repeat_column(const std::vector<float>& column, int columns) {
    std::vector<float> logits(column.size() * static_cast<std::size_t>(columns));
    for (int t = 0; t < columns; ++t) {
        std::copy(column.begin(), column.end(),
                  logits.begin() + static_cast<std::ptrdiff_t>(t) * column.size());
    }
    return logits;
}

std::vector<int> greedy_oracle(const std::vector<float>& logits, int physical_rows,
                               int token_domain, int columns) {
    std::vector<int> expected(static_cast<std::size_t>(columns));
    for (int t = 0; t < columns; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * physical_rows;
        int best               = 0;
        for (int token = 1; token < token_domain; ++token) {
            if (logits[base + token] > logits[base + best]) { best = token; }
        }
        expected[static_cast<std::size_t>(t)] = best;
    }
    return expected;
}

Distribution distribution_oracle(const std::vector<float>& column, int token_domain,
                                 const ops::SamplingConfig& config,
                                 const std::vector<int>* counts = nullptr,
                                 ops::SamplerCandidates bound   = ops::SamplerCandidates::Top20) {
    std::vector<Candidate> candidates(static_cast<std::size_t>(token_domain));
    for (int token = 0; token < token_domain; ++token) {
        const int count = counts == nullptr ? 0 : (*counts)[static_cast<std::size_t>(token)];
        double adjusted = static_cast<double>(column[static_cast<std::size_t>(token)]);
        if (count > 0) { adjusted -= static_cast<double>(config.presence_penalty); }
        adjusted -= static_cast<double>(config.frequency_penalty) * static_cast<double>(count);
        candidates[static_cast<std::size_t>(token)] = {adjusted, token};
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.adjusted != b.adjusted) { return a.adjusted > b.adjusted; }
        return a.token < b.token;
    });

    const int k_max = static_cast<int>(bound);
    int cap         = k_max;
    if (config.top_k > 0 && config.top_k < k_max) { cap = config.top_k; }
    cap = std::min(cap, token_domain);
    candidates.resize(static_cast<std::size_t>(cap));

    std::vector<double> weights(static_cast<std::size_t>(cap));
    const double max_scaled = candidates.front().adjusted / config.temperature;
    double total_weight     = 0.0;
    for (int rank = 0; rank < cap; ++rank) {
        const double weight = std::exp(
            candidates[static_cast<std::size_t>(rank)].adjusted / config.temperature - max_scaled);
        weights[static_cast<std::size_t>(rank)] = weight;
        total_weight += weight;
    }

    const bool use_min_p     = config.min_p > 0.0f;
    const bool use_top_p     = config.top_p < 1.0f;
    const double min_weight  = static_cast<double>(config.min_p) * weights.front();
    const double top_p_limit = static_cast<double>(config.top_p) * total_weight;
    double cumulative        = 0.0;
    int support              = 0;
    for (int rank = 0; rank < cap; ++rank) {
        if (use_min_p && weights[static_cast<std::size_t>(rank)] < min_weight) { break; }
        cumulative += weights[static_cast<std::size_t>(rank)];
        support = rank + 1;
        if (use_top_p && cumulative >= top_p_limit) { break; }
    }
    support = std::max(support, 1);

    Distribution out;
    out.tokens.reserve(static_cast<std::size_t>(support));
    out.probabilities.reserve(static_cast<std::size_t>(support));
    double kept_weight = 0.0;
    for (int rank = 0; rank < support; ++rank) {
        kept_weight += weights[static_cast<std::size_t>(rank)];
    }
    for (int rank = 0; rank < support; ++rank) {
        out.tokens.push_back(candidates[static_cast<std::size_t>(rank)].token);
        out.probabilities.push_back(weights[static_cast<std::size_t>(rank)] / kept_weight);
    }
    return out;
}

RunResult run_batch(const std::vector<float>& logits, int physical_rows, int token_domain,
                    std::vector<ops::SamplingConfig> configs,
                    const std::vector<int>& logical_positions, int purpose,
                    const std::vector<std::vector<int>>& initial_counts = {},
                    DType logit_dtype                                   = DType::BF16,
                    ops::SamplerCandidates candidates = ops::SamplerCandidates::Top20) {
    const int batch = static_cast<int>(configs.size());
    if (batch <= 0 || logical_positions.size() != configs.size() ||
        logits.size() != static_cast<std::size_t>(physical_rows) * configs.size() ||
        (!initial_counts.empty() && initial_counts.size() != configs.size())) {
        throw std::invalid_argument("invalid sample batch fixture");
    }
    const DeviceLogits device_logits = upload_logits(logits, logit_dtype);
    GuardedDeviceBuffer device_out(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    const std::vector<int> output_sentinel(static_cast<std::size_t>(batch), -777777);
    device_out.copy_from_host(output_sentinel.data(),
                              output_sentinel.size() * sizeof(std::int32_t));

    std::vector<std::unique_ptr<GuardedDeviceBuffer>> device_counts;
    if (!initial_counts.empty()) {
        device_counts.reserve(configs.size());
        for (std::size_t row = 0; row < configs.size(); ++row) {
            if (initial_counts[row].size() != static_cast<std::size_t>(token_domain)) {
                throw std::invalid_argument("invalid sample token-count fixture");
            }
            auto counts = std::make_unique<GuardedDeviceBuffer>(initial_counts[row].size() *
                                                                sizeof(std::int32_t));
            counts->copy_from_host(initial_counts[row].data(), counts->bytes());
            configs[row].token_counts = static_cast<std::int32_t*>(counts->data());
            device_counts.push_back(std::move(counts));
        }
    }
    const std::vector<ops::SamplingConfig> expected_configs = configs;
    DeviceBuffer device_configs                             = to_device(configs);
    DeviceBuffer device_positions                           = to_device(logical_positions);

    Tensor logits_tensor(device_logits.buffer.p, logit_dtype, {physical_rows, batch});
    Tensor out_tensor(device_out.data(), DType::I32, {batch});
    Tensor positions_tensor(device_positions.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::sampling_workspace_capacity_bytes(token_domain, batch, batch, candidates);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::sample(logits_tensor, out_tensor, token_domain, candidates,
                static_cast<const ops::SamplingConfig*>(device_configs.p), positions_tensor,
                purpose, workspace, nullptr);
    cuda_synchronize();

    RunResult result;
    result.tokens = from_device<int>(device_out.data(), static_cast<std::size_t>(batch));
    result.integrity_failures += device_out.verify_guards("sample output");
    result.integrity_failures +=
        verify_exact("sample read-only logits",
                     from_device<std::uint8_t>(device_logits.buffer, device_logits.bytes.size()),
                     device_logits.bytes);

    const std::vector<ops::SamplingConfig> actual_configs =
        from_device<ops::SamplingConfig>(device_configs, configs.size());
    for (std::size_t row = 0; row < configs.size(); ++row) {
        if (!same_config(actual_configs[row], expected_configs[row])) {
            std::cerr << "sample modified SamplingConfig row " << row << '\n';
            ++result.integrity_failures;
        }
    }
    result.integrity_failures += verify_exact(
        "sample read-only logical positions",
        from_device<std::int32_t>(device_positions, configs.size()), logical_positions);

    result.counts.reserve(device_counts.size());
    for (std::size_t row = 0; row < device_counts.size(); ++row) {
        result.counts.push_back(
            from_device<int>(device_counts[row]->data(), static_cast<std::size_t>(token_domain)));
        result.integrity_failures += device_counts[row]->verify_guards("sample token_counts");
    }
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "sample workspace query/execution high-water mismatch\n";
        ++result.integrity_failures;
    }
    return result;
}

RunResult run_homogeneous_batch(const std::vector<float>& logits, int physical_rows,
                                int token_domain, int batch, ops::SamplingConfig config,
                                int first_position, int purpose,
                                const std::vector<int>* initial_counts = nullptr,
                                DType logit_dtype                      = DType::BF16,
                                ops::SamplerCandidates candidates = ops::SamplerCandidates::Top20) {
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch), config);
    std::vector<int> positions(static_cast<std::size_t>(batch));
    for (int row = 0; row < batch; ++row) {
        positions[static_cast<std::size_t>(row)] = first_position + row;
    }
    std::vector<std::vector<int>> row_counts;
    if (initial_counts != nullptr) {
        row_counts.assign(static_cast<std::size_t>(batch), *initial_counts);
    }
    return run_batch(logits, physical_rows, token_domain, std::move(configs), positions, purpose,
                     row_counts, logit_dtype, candidates);
}

RunResult run_repeated(const std::vector<float>& column, int token_domain, int total, int batch,
                       ops::SamplingConfig config, int position, int purpose,
                       DType logit_dtype                 = DType::BF16,
                       ops::SamplerCandidates candidates = ops::SamplerCandidates::Top20) {
    if (batch <= 0 || total <= 0 || total % batch != 0) {
        throw std::invalid_argument("repeated sample count must be a positive batch multiple");
    }
    const int physical_rows                     = static_cast<int>(column.size());
    const std::vector<float> logits             = repeat_column(column, batch);
    const DeviceLogits device_logits            = upload_logits(logits, logit_dtype);
    GuardedDeviceBuffer collected(static_cast<std::size_t>(total) * sizeof(std::int32_t));
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch), config);
    const std::vector<ops::SamplingConfig> expected_configs = configs;
    DeviceBuffer device_configs                             = to_device(configs);
    std::vector<int> positions(static_cast<std::size_t>(total));
    for (int i = 0; i < total; ++i) { positions[static_cast<std::size_t>(i)] = position + i; }
    DeviceBuffer device_positions = to_device(positions);

    Tensor logits_tensor(device_logits.buffer.p, logit_dtype, {physical_rows, batch});
    const std::size_t workspace_bytes =
        ops::sampling_workspace_capacity_bytes(token_domain, batch, batch, candidates);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));

    for (int produced = 0; produced < total; produced += batch) {
        auto* out = static_cast<std::int32_t*>(collected.data()) + produced;
        auto* pos = static_cast<std::int32_t*>(device_positions.p) + produced;
        Tensor out_tensor(out, DType::I32, {batch});
        Tensor positions_tensor(pos, DType::I32, {batch});
        ops::sample(logits_tensor, out_tensor, token_domain, candidates,
                    static_cast<const ops::SamplingConfig*>(device_configs.p), positions_tensor,
                    purpose, workspace, nullptr);
    }
    cuda_synchronize();

    RunResult result;
    result.tokens = from_device<int>(collected.data(), static_cast<std::size_t>(total));
    result.integrity_failures += collected.verify_guards("sample repeated output");
    result.integrity_failures +=
        verify_exact("sample repeated read-only logits",
                     from_device<std::uint8_t>(device_logits.buffer, device_logits.bytes.size()),
                     device_logits.bytes);
    const std::vector<ops::SamplingConfig> actual_configs =
        from_device<ops::SamplingConfig>(device_configs, configs.size());
    for (std::size_t row = 0; row < configs.size(); ++row) {
        if (!same_config(actual_configs[row], expected_configs[row])) {
            std::cerr << "sample repeated modified SamplingConfig row " << row << '\n';
            ++result.integrity_failures;
        }
    }
    result.integrity_failures +=
        verify_exact("sample repeated read-only logical positions",
                     from_device<std::int32_t>(device_positions, positions.size()), positions);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << "sample repeated workspace query/execution high-water mismatch\n";
        ++result.integrity_failures;
    }
    return result;
}

int verify_distribution(const char* label, const std::vector<int>& samples,
                        const Distribution& expected) {
    std::vector<int> observed(expected.tokens.size(), 0);
    for (int token : samples) {
        const auto it = std::find(expected.tokens.begin(), expected.tokens.end(), token);
        if (it == expected.tokens.end()) {
            std::cerr << label << ": sampled token " << token << " outside oracle support\n";
            return 1;
        }
        ++observed[static_cast<std::size_t>(it - expected.tokens.begin())];
    }

    const double n              = static_cast<double>(samples.size());
    double max_standardized_gap = 0.0;
    for (std::size_t i = 0; i < expected.tokens.size(); ++i) {
        const double probability = expected.probabilities[i];
        const double frequency   = static_cast<double>(observed[i]) / n;
        const double sigma       = std::sqrt(probability * (1.0 - probability) / n);
        const double limit       = 7.0 * sigma + 2.0 / n;
        const double gap         = std::abs(frequency - probability);
        if (gap > limit) {
            std::cerr << label << ": token=" << expected.tokens[i] << " frequency=" << frequency
                      << " oracle=" << probability << " gap=" << gap << " limit=" << limit << '\n';
            return 1;
        }
        if (sigma > 0.0) { max_standardized_gap = std::max(max_standardized_gap, gap / sigma); }
    }
    std::cout << "    " << label << " FP64 distribution match (max z=" << max_standardized_gap
              << ")\n";
    return 0;
}

int greedy_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int batch         = 8;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -9.0f);
    for (int row = 0; row < batch; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * physical_rows;
        int first              = (17 + 7919 * row) % token_domain;
        int second             = token_domain - 1 - ((31 + 65537 * row) % token_domain);
        if (second == first) { second = (first + 1) % token_domain; }
        if (second < first) { std::swap(first, second); }
        logits[base + first]             = row == 0 ? -0.0f : 16.0f + row;
        logits[base + second]            = row == 0 ? 0.0f : 16.0f + row;
        logits[base + token_domain]      = 100.0f;
        logits[base + physical_rows - 1] = 200.0f;
    }
    round_to_bf16(logits);

    std::vector<int> counts(static_cast<std::size_t>(token_domain), 0);
    counts[17] = 9;
    ops::SamplingConfig config;
    config.temperature       = 0.0f;
    config.top_k             = 1;
    config.top_p             = 0.01f;
    config.min_p             = 0.99f;
    config.presence_penalty  = 100.0f;
    config.frequency_penalty = 100.0f;
    config.seed              = 12345;

    const RunResult result = run_homogeneous_batch(logits, physical_rows, token_domain, batch,
                                                   config, 77, ops::kSamplePurposeDecode, &counts);
    int failures           = result.integrity_failures;
    failures += verify_exact("sample greedy mathematical result", result.tokens,
                             greedy_oracle(logits, physical_rows, token_domain, batch));
    for (const std::vector<int>& row_counts : result.counts) {
        failures += verify_exact("sample greedy skips token_counts updates", row_counts, counts);
    }
    return failures;
}

int deterministic_stochastic_contract() {
    std::vector<float> column = {5.0f, 4.5f, 4.0f, 3.0f, -1.0f};
    round_to_bf16(column);
    int failures = 0;

    struct Case {
        const char* label;
        float presence;
        float frequency;
        std::vector<int> counts;
    };

    const Case cases[] = {
        {"sample positive-temperature presence penalty", 1.0f, 0.0f, {1, 0, 0, 0, 0}},
        {"sample positive-temperature frequency penalty", 0.0f, 0.5f, {2, 0, 0, 0, 0}},
        {"sample adjusted-logit tie break", 0.5f, 0.0f, {1, 0, 0, 0, 0}},
    };
    for (const Case& test_case : cases) {
        ops::SamplingConfig config;
        config.temperature       = 0.8f;
        config.top_k             = 1;
        config.presence_penalty  = test_case.presence;
        config.frequency_penalty = test_case.frequency;
        config.seed              = 9981;
        const Distribution oracle =
            distribution_oracle(column, static_cast<int>(column.size()), config, &test_case.counts);
        RunResult result = run_homogeneous_batch(column, static_cast<int>(column.size()),
                                                 static_cast<int>(column.size()), 1, config, 11,
                                                 ops::kSamplePurposeDecode, &test_case.counts);

        std::vector<int> expected_counts = test_case.counts;
        ++expected_counts[static_cast<std::size_t>(oracle.tokens.front())];
        failures += result.integrity_failures;
        failures += verify_exact(test_case.label, result.tokens, {oracle.tokens.front()});
        failures += verify_exact("sample increments only selected token", result.counts.front(),
                                 expected_counts);
    }
    return failures;
}

int heterogeneous_batch_contract() {
    constexpr int physical_rows = 260;
    constexpr int token_domain  = 257;
    constexpr int batch         = 4;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -8.0f);
    const auto set = [&](int row, int token, float value) {
        logits[static_cast<std::size_t>(row) * physical_rows + token] = value;
    };
    set(0, 5, 4.0f);
    set(0, 7, 3.0f);
    set(1, 11, 4.0f);
    set(1, 12, 3.0f);
    set(2, 13, 5.0f);
    set(2, 17, 4.5f);
    set(3, 19, 2.0f);
    set(3, 23, 2.0f);
    for (int row = 0; row < batch; ++row) { set(row, physical_rows - 1, 100.0f); }
    round_to_bf16(logits);

    std::vector<ops::SamplingConfig> configs(batch);
    configs[0].temperature      = 0.0f;
    configs[1].temperature      = 0.7f;
    configs[1].top_k            = 1;
    configs[1].seed             = 101;
    configs[2].temperature      = 0.7f;
    configs[2].top_k            = 1;
    configs[2].presence_penalty = 1.0f;
    configs[2].seed             = 202;
    configs[3].temperature      = 0.0f;

    std::vector<std::vector<int>> counts(batch, std::vector<int>(token_domain, 0));
    counts[0][5]           = 9;
    counts[2][13]          = 1;
    const RunResult result = run_batch(logits, physical_rows, token_domain, std::move(configs),
                                       {7, 103, 999, 41}, ops::kSamplePurposeDecode, counts);

    int failures = result.integrity_failures;
    failures += verify_exact("sample heterogeneous batch tokens", result.tokens, {5, 11, 17, 19});
    std::vector<std::vector<int>> expected = counts;
    ++expected[1][11];
    ++expected[2][17];
    for (int row = 0; row < batch; ++row) {
        failures += verify_exact("sample heterogeneous batch isolated token counts",
                                 result.counts[static_cast<std::size_t>(row)],
                                 expected[static_cast<std::size_t>(row)]);
    }
    return failures;
}

int filtered_distribution_contract() {
    std::vector<float> column = {3.0f, 2.7f,  2.7f,  2.1f,  1.5f,  0.7f,
                                 0.1f, -0.4f, -1.0f, -2.0f, -3.0f, -4.0f};
    round_to_bf16(column);
    ops::SamplingConfig config;
    config.temperature = 0.75f;
    config.top_k       = 6;
    config.top_p       = 0.86f;
    config.min_p       = 0.12f;
    config.seed        = 20260726;

    const Distribution oracle =
        distribution_oracle(column, static_cast<int>(column.size()), config);
    if (oracle.tokens.size() < 2 || oracle.tokens.size() >= 6) {
        std::cerr << "filtered distribution fixture did not exercise both filters\n";
        return 1;
    }

    constexpr int samples  = 16384;
    const RunResult result = run_repeated(column, static_cast<int>(column.size()), samples, 8,
                                          config, 400, ops::kSamplePurposeDecode);
    return result.integrity_failures +
           verify_distribution("sample top-k/top-p/min-p", result.tokens, oracle);
}

int capped_distribution_contract() {
    std::vector<float> column(24, 0.0f);
    for (int token = 0; token < 24; ++token) {
        column[static_cast<std::size_t>(token)] = 2.0f - 0.1f * token;
    }
    round_to_bf16(column);
    ops::SamplingConfig config;
    config.temperature = 1.1f;
    config.top_k       = 64;
    config.seed        = 884422;

    const Distribution oracle =
        distribution_oracle(column, static_cast<int>(column.size()), config);
    if (oracle.tokens.size() != 20) {
        std::cerr << "top-k cap oracle fixture has unexpected support\n";
        return 1;
    }

    constexpr int samples  = 16384;
    const RunResult result = run_repeated(column, static_cast<int>(column.size()), samples, 8,
                                          config, 900, ops::kSamplePurposePrefill);
    return result.integrity_failures +
           verify_distribution("sample top-k public cap", result.tokens, oracle);
}

int real_shape_distribution_contract() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    std::vector<float> column(physical_rows, -20.0f);
    const int ids[]      = {17, 7919, 65537, 200003};
    const float logits[] = {3.0f, 2.0f, 1.0f, 0.0f};
    for (int i = 0; i < 4; ++i) { column[ids[i]] = logits[i]; }
    column[token_domain]      = 100.0f;
    column[physical_rows - 1] = 200.0f;
    round_to_bf16(column);

    ops::SamplingConfig config;
    config.temperature        = 1.0f;
    config.top_k              = 4;
    config.seed               = 7654321;
    const Distribution oracle = distribution_oracle(column, token_domain, config);

    constexpr int samples = 4096;
    RunResult result =
        run_repeated(column, token_domain, samples, 8, config, 2000, ops::kSamplePurposeDecode);
    return result.integrity_failures +
           verify_distribution("sample real token-domain B=8", result.tokens, oracle);
}

int rng_key_contract() {
    std::vector<float> column = {0.0f, 0.0f};
    round_to_bf16(column);
    ops::SamplingConfig config;
    config.temperature = 1.0f;
    config.top_k       = 2;
    config.seed        = 424242;

    constexpr int samples = 128;
    const RunResult baseline =
        run_repeated(column, 2, samples, 8, config, 100, ops::kSamplePurposeDecode);
    const RunResult repeat =
        run_repeated(column, 2, samples, 8, config, 100, ops::kSamplePurposeDecode);
    const RunResult rechunked =
        run_repeated(column, 2, samples, 1, config, 100, ops::kSamplePurposeDecode);
    const RunResult shifted =
        run_repeated(column, 2, samples, 8, config, 101, ops::kSamplePurposeDecode);
    const RunResult other_purpose =
        run_repeated(column, 2, samples, 8, config, 100, ops::kSamplePurposePrefill);
    ops::SamplingConfig other_seed_config = config;
    ++other_seed_config.seed;
    const RunResult other_seed =
        run_repeated(column, 2, samples, 8, other_seed_config, 100, ops::kSamplePurposeDecode);

    int failures = baseline.integrity_failures + repeat.integrity_failures +
                   rechunked.integrity_failures + shifted.integrity_failures +
                   other_purpose.integrity_failures + other_seed.integrity_failures;
    failures += verify_exact("sample identical counter key is reproducible", repeat.tokens,
                             baseline.tokens);
    failures += verify_exact("sample RNG does not depend on compact row", rechunked.tokens,
                             baseline.tokens);
    failures += verify_exact("sample position selects the corresponding counter",
                             std::vector<int>(shifted.tokens.begin(), shifted.tokens.end() - 1),
                             std::vector<int>(baseline.tokens.begin() + 1, baseline.tokens.end()));
    if (other_purpose.tokens == baseline.tokens) {
        std::cerr << "sample purpose did not separate the counter stream\n";
        ++failures;
    }
    if (other_seed.tokens == baseline.tokens) {
        std::cerr << "sample seed did not separate the counter stream\n";
        ++failures;
    }
    return failures;
}

int workspace_route_boundary_contract() {
    constexpr int token_domain = 257;
    constexpr int batch        = 8;
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * batch, 0.0f);
    const RunResult result =
        run_homogeneous_batch(logits, token_domain, token_domain, batch, ops::SamplingConfig{}, 0,
                              ops::kSamplePurposeDecode);
    int failures = result.integrity_failures;
    failures +=
        verify_exact("sample workspace route boundary", result.tokens, std::vector<int>(batch, 0));
    return failures;
}

// FP32 logits at the Inkling geometry: 201024 physical rows, 200058 real tokens. The winners
// differ by less than one BF16 step, so only an exact FP32 read selects them; padding rows hold
// larger values and must not participate.
int fp32_greedy_contract() {
    constexpr int physical_rows = 201024;
    constexpr int token_domain  = 200058;
    constexpr int batch         = 8;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -29.0f);
    for (int row = 0; row < batch; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * physical_rows;
        const int near         = (101 + 7919 * row) % token_domain;
        const int best         = token_domain - 1 - ((13 + 65537 * row) % token_domain);
        logits[base + near]              = 27.5f;
        logits[base + best]              = 27.5f + 0.01f * static_cast<float>(row + 1);
        logits[base + token_domain]      = 30.0f;
        logits[base + physical_rows - 1] = 30.0f;
    }
    ops::SamplingConfig config;
    config.temperature = 0.0f;
    const RunResult result =
        run_homogeneous_batch(logits, physical_rows, token_domain, batch, config, 5,
                              ops::kSamplePurposeDecode, nullptr, DType::FP32);
    return result.integrity_failures +
           verify_exact("sample FP32 greedy mathematical result", result.tokens,
                        greedy_oracle(logits, physical_rows, token_domain, batch));
}

int fp32_distribution_contract() {
    constexpr int physical_rows = 201024;
    constexpr int token_domain  = 200058;
    std::vector<float> column(physical_rows, -30.0f);
    const int ids[]      = {3, 4099, 131071, 200057};
    // Gaps below one BF16 step at |x| ~ 20 (0.125): the FP32 values set the distribution.
    const float values[] = {20.0f, 19.95f, 19.9f, 19.8f};
    for (int i = 0; i < 4; ++i) { column[ids[i]] = values[i]; }
    column[token_domain]      = 30.0f;
    column[physical_rows - 1] = 30.0f;

    ops::SamplingConfig config;
    config.temperature        = 0.1f;
    config.top_k              = 4;
    config.seed               = 2718281;
    const Distribution oracle = distribution_oracle(column, token_domain, config);
    constexpr int samples     = 4096;
    const RunResult result = run_repeated(column, token_domain, samples, 8, config, 300,
                                          ops::kSamplePurposeDecode, DType::FP32);
    return result.integrity_failures +
           verify_distribution("sample FP32 Inkling token-domain B=8", result.tokens, oracle);
}

// A row's token does not depend on the batch width (and so on the single-block or multi-block
// route) or on the column it occupies: one FP32 call over `total` rows against calls over windows
// of the listed widths. Rows mix greedy and filtered stochastic configs whose top candidates
// differ by less than one BF16 step.
int fp32_call_invariance_contract(
    int physical_rows, int token_domain, int total, std::initializer_list<int> widths,
    ops::SamplerCandidates candidates = ops::SamplerCandidates::Top20) {
    std::vector<float> base(physical_rows);
    fill_uniform(base, 4242U, -30.0f, 0.0f);
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * total);
    std::vector<ops::SamplingConfig> configs(total);
    std::vector<int> positions(total);
    for (int col = 0; col < total; ++col) {
        float* column = logits.data() + static_cast<std::size_t>(col) * physical_rows;
        std::copy(base.begin(), base.end(), column);
        std::uint32_t h = 2654435761U * static_cast<std::uint32_t>(col + 1);
        for (int k = 0; k < 24; ++k) {
            h                 = h * 1664525U + 1013904223U;
            const int token   = static_cast<int>(h % static_cast<std::uint32_t>(token_domain));
            column[token]     = 20.0f - 0.03125f * static_cast<float>(k) - 1.0e-3f * static_cast<float>(col % 7);
        }
        column[token_domain]      = 40.0f;
        column[physical_rows - 1] = 40.0f;
        ops::SamplingConfig& config = configs[static_cast<std::size_t>(col)];
        config.temperature          = col % 5 == 0 ? 0.0f : 0.25f + 0.25f * static_cast<float>(col % 4);
        config.top_k =
            col % 3 == 0 ? 0 : 3 + col % (candidates == ops::SamplerCandidates::Top64 ? 61 : 11);
        config.top_p                = col % 4 == 1 ? 0.8f : 1.0f;
        config.min_p                = col % 6 == 2 ? 0.05f : 0.0f;
        config.seed                 = 1000003ULL * static_cast<std::uint64_t>(col % 13);
        positions[static_cast<std::size_t>(col)] = 77 + col;
    }
    DeviceBuffer device_logits    = to_device(logits);
    DeviceBuffer device_configs   = to_device(configs);
    DeviceBuffer device_positions = to_device(positions);
    const auto call = [&](int offset, int width) {
        DeviceBuffer out(static_cast<std::size_t>(width) * sizeof(std::int32_t));
        Tensor logits_tensor(static_cast<float*>(device_logits.p) +
                                 static_cast<std::size_t>(offset) * physical_rows,
                             DType::FP32, {physical_rows, width});
        Tensor out_tensor(out.p, DType::I32, {width});
        Tensor positions_tensor(static_cast<std::int32_t*>(device_positions.p) + offset, DType::I32,
                                {width});
        WorkspaceArena workspace(std::max<std::size_t>(
            256, ops::sampling_workspace_capacity_bytes(token_domain, width, width, candidates)));
        ops::sample(logits_tensor, out_tensor, token_domain, candidates,
                                  static_cast<const ops::SamplingConfig*>(device_configs.p) + offset,
                                  positions_tensor, ops::kSamplePurposeDecode, workspace, nullptr);
        cuda_synchronize();
        return from_device<int>(out, static_cast<std::size_t>(width));
    };
    const std::vector<int> full = call(0, total);
    int failures                = 0;
    for (const int width : widths) {
        for (const int offset : {0, 5, 601}) {
            if (offset + width > total) { continue; }
            const std::vector<int> part = call(offset, width);
            for (int i = 0; i < width; ++i) {
                if (part[static_cast<std::size_t>(i)] != full[static_cast<std::size_t>(offset + i)]) {
                    std::cerr << "sample FP32 call invariance: width " << width << " offset "
                              << offset << " row " << i << " token " << part[static_cast<std::size_t>(i)]
                              << " != full-call token " << full[static_cast<std::size_t>(offset + i)]
                              << '\n';
                    ++failures;
                    break;
                }
            }
        }
    }
    if (failures == 0) {
        std::cout << "    sample FP32 call invariance K=" << static_cast<int>(candidates)
                  << " rows=" << token_domain << "/" << physical_rows << " B=" << total
                  << ": identical tokens across widths and offsets\n";
    }
    return failures;
}

// ---- SamplerCandidates::Top64 (Muse Glimmer: 202048 rows, generation config top_k = 64) ----

constexpr auto kTop64     = ops::SamplerCandidates::Top64;
constexpr int kMuseRows   = 202048;
constexpr int kMuseDomain = 202048;

// Greedy rows on the Top64 route are the exact argmax, including a +0/-0 tie and padding rows
// that would win, in BF16 and FP32, with penalties and filters ignored.
int top64_greedy_contract() {
    int failures = 0;
    for (const DType dtype : {DType::BF16, DType::FP32}) {
        constexpr int physical_rows = kMuseRows + 64;
        constexpr int batch         = 8;
        std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -9.0f);
        for (int row = 0; row < batch; ++row) {
            const std::size_t base = static_cast<std::size_t>(row) * physical_rows;
            int first              = (17 + 7919 * row) % kMuseDomain;
            int second             = kMuseDomain - 1 - ((31 + 65537 * row) % kMuseDomain);
            if (second < first) { std::swap(first, second); }
            logits[base + first]             = row == 0 ? -0.0f : 16.0f + row;
            logits[base + second]            = row == 0 ? 0.0f : 16.0f + row;
            logits[base + kMuseDomain]       = 100.0f;
            logits[base + physical_rows - 1] = 200.0f;
        }
        if (dtype == DType::BF16) { round_to_bf16(logits); }
        std::vector<int> counts(static_cast<std::size_t>(kMuseDomain), 0);
        counts[17] = 9;
        ops::SamplingConfig config;
        config.temperature      = 0.0f;
        config.top_k            = 64;
        config.presence_penalty = 100.0f;
        config.seed             = 12345;
        const RunResult result =
            run_homogeneous_batch(logits, physical_rows, kMuseDomain, batch, config, 77,
                                  ops::kSamplePurposeDecode, &counts, dtype, kTop64);
        failures += result.integrity_failures;
        failures += verify_exact("sample top64 greedy mathematical result", result.tokens,
                                 greedy_oracle(logits, physical_rows, kMuseDomain, batch));
        for (const std::vector<int>& row_counts : result.counts) {
            failures += verify_exact("sample top64 greedy skips token_counts", row_counts, counts);
        }
    }
    return failures;
}

// A Muse-shaped column: `hot` candidates spread over every 4096-token tile with values that keep
// ranks 21..64 (and beyond) material, over a low background.
std::vector<float> top64_column(int hot, float step, std::uint32_t seed) {
    std::vector<float> column(static_cast<std::size_t>(kMuseRows), 0.0f);
    fill_uniform(column, seed, -40.0f, -20.0f);
    for (int r = 0; r < hot; ++r) {
        const int token = static_cast<int>((1009ULL + 2654435761ULL * static_cast<unsigned>(r)) %
                                           static_cast<unsigned>(kMuseDomain));
        column[static_cast<std::size_t>(token)] = 4.0f - step * static_cast<float>(r);
    }
    round_to_bf16(column);
    return column;
}

// top_k = 0, top_k = 64 and a larger top_k all keep exactly 64 candidates; a top_k in 21..63
// keeps that many. Draws match the FP64 oracle of the documented Top64 distribution.
int top64_capped_distribution_contract() {
    int failures                    = 0;
    const std::vector<float> column = top64_column(96, 0.03125f, 77);

    struct Case {
        const char* label;
        std::int32_t top_k;
        std::size_t support;
    };

    for (const Case c : {Case{"sample top64 top_k=0 keeps 64", 0, 64},
                         Case{"sample top64 top_k=64 keeps 64", 64, 64},
                         Case{"sample top64 top_k=500 keeps 64", 500, 64},
                         Case{"sample top64 top_k=37 keeps 37", 37, 37}}) {
        ops::SamplingConfig config;
        config.temperature = 1.0f;
        config.top_k       = c.top_k;
        config.seed        = 884422;
        const Distribution oracle =
            distribution_oracle(column, kMuseDomain, config, nullptr, kTop64);
        if (oracle.tokens.size() != c.support) {
            std::cerr << c.label << ": oracle fixture has unexpected support\n";
            ++failures;
            continue;
        }
        constexpr int samples  = 32768;
        const RunResult result = run_repeated(column, kMuseDomain, samples, 16, config, 900,
                                              ops::kSamplePurposeDecode, DType::BF16, kTop64);
        failures += result.integrity_failures + verify_distribution(c.label, result.tokens, oracle);
    }
    return failures;
}

// Muse's generation preset (T=1, top_k=64, top_p=0.95) and a min_p cut, at the real FP32 shape.
int top64_filtered_distribution_contract() {
    int failures              = 0;
    std::vector<float> column = top64_column(120, 0.05f, 91);
    for (const auto& [label, top_p, min_p, temperature] :
         {std::tuple{"sample top64 muse preset top_p=0.95", 0.95f, 0.0f, 1.0f},
          std::tuple{"sample top64 min_p=0.08 T=0.7", 1.0f, 0.08f, 0.7f}}) {
        ops::SamplingConfig config;
        config.temperature = temperature;
        config.top_k       = 64;
        config.top_p       = top_p;
        config.min_p       = min_p;
        config.seed        = 20261219;
        const Distribution oracle =
            distribution_oracle(column, kMuseDomain, config, nullptr, kTop64);
        if (oracle.tokens.size() <= 20 || oracle.tokens.size() >= 64) {
            std::cerr << label << ": fixture did not cut inside ranks 21..63 ("
                      << oracle.tokens.size() << ")\n";
            ++failures;
            continue;
        }
        constexpr int samples  = 32768;
        const RunResult result = run_repeated(column, kMuseDomain, samples, 16, config, 4000,
                                              ops::kSamplePurposeDecode, DType::FP32, kTop64);
        failures += result.integrity_failures + verify_distribution(label, result.tokens, oracle);
    }
    return failures;
}

// Penalties adjust the ranking before the cut and the drawn token's count is incremented, on a
// heterogeneous batch of greedy and stochastic rows.
int top64_heterogeneous_batch_contract() {
    constexpr int physical_rows = kMuseRows;
    constexpr int batch         = 4;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -8.0f);
    const auto set = [&](int row, int token, float value) {
        logits[static_cast<std::size_t>(row) * physical_rows + token] = value;
    };
    set(0, 5, 4.0f);
    set(0, 7, 3.0f);
    set(1, 110011, 4.0f);
    set(1, 12, 3.0f);
    set(2, 13, 5.0f);
    set(2, 170017, 4.5f);
    set(3, 19, 2.0f);
    set(3, 202047, 2.0f);
    round_to_bf16(logits);

    std::vector<ops::SamplingConfig> configs(batch);
    configs[0].temperature      = 0.0f;
    configs[1].temperature      = 0.7f;
    configs[1].top_k            = 1;
    configs[1].seed             = 101;
    configs[2].temperature      = 0.7f;
    configs[2].top_k            = 1;
    configs[2].presence_penalty = 1.0f;
    configs[2].seed             = 202;
    configs[3].temperature      = 0.0f;

    std::vector<std::vector<int>> counts(batch, std::vector<int>(kMuseDomain, 0));
    counts[0][5]  = 9;
    counts[2][13] = 1;
    const RunResult result =
        run_batch(logits, physical_rows, kMuseDomain, std::move(configs), {7, 103, 999, 41},
                  ops::kSamplePurposeDecode, counts, DType::BF16, kTop64);
    int failures = result.integrity_failures;
    failures += verify_exact("sample top64 heterogeneous batch tokens", result.tokens,
                             {5, 110011, 170017, 19});
    std::vector<std::vector<int>> expected = counts;
    ++expected[1][110011];
    ++expected[2][170017];
    for (int row = 0; row < batch; ++row) {
        failures += verify_exact("sample top64 isolated token counts",
                                 result.counts[static_cast<std::size_t>(row)],
                                 expected[static_cast<std::size_t>(row)]);
    }
    return failures;
}

// Supplementary: for every top_k in [1,20] both routes draw from the same exact candidates with
// the same support routine and RNG key, so their tokens agree.
int top64_agrees_with_top20_contract() {
    constexpr int total = 512;
    std::vector<float> logits(static_cast<std::size_t>(kMuseRows) * total);
    std::vector<ops::SamplingConfig> configs(total);
    std::vector<int> positions(total);
    for (int col = 0; col < total; ++col) {
        const std::vector<float> column =
            top64_column(40, 0.0625f, 500U + static_cast<unsigned>(col % 9));
        std::copy(column.begin(), column.end(),
                  logits.begin() + static_cast<std::ptrdiff_t>(col) * kMuseRows);
        ops::SamplingConfig& c = configs[static_cast<std::size_t>(col)];
        c.temperature          = col % 7 == 0 ? 0.0f : 0.5f + 0.25f * static_cast<float>(col % 3);
        c.top_k                = 1 + col % 20;
        c.top_p                = col % 4 == 1 ? 0.8f : 1.0f;
        c.min_p                = col % 6 == 2 ? 0.05f : 0.0f;
        c.seed                 = 7919ULL * static_cast<std::uint64_t>(col % 17);
        positions[static_cast<std::size_t>(col)] = 3 + col;
    }
    int failures = 0;
    for (int first = 0; first < total; first += 16) {
        const auto slice = [&](auto& v, int width) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            return std::vector<T>(v.begin() + first * width, v.begin() + (first + 16) * width);
        };
        const std::vector<float> part_logits                = slice(logits, kMuseRows);
        const std::vector<ops::SamplingConfig> part_configs = slice(configs, 1);
        const std::vector<int> part_positions               = slice(positions, 1);
        const RunResult top20 = run_batch(part_logits, kMuseRows, kMuseDomain, part_configs,
                                          part_positions, ops::kSamplePurposeDecode);
        const RunResult top64 =
            run_batch(part_logits, kMuseRows, kMuseDomain, part_configs, part_positions,
                      ops::kSamplePurposeDecode, {}, DType::BF16, kTop64);
        failures += top20.integrity_failures + top64.integrity_failures;
        if (top20.tokens != top64.tokens) {
            std::cerr << "sample top64 disagrees with top20 for top_k <= 20 at rows " << first
                      << "..\n";
            ++failures;
        }
    }
    if (failures == 0) { std::cout << "    sample top64 == top20 for top_k in [1,20], 512 rows\n"; }
    return failures;
}

int top64_workspace_contract() {
    int failures = 0;
    try {
        (void)ops::sampling_workspace_capacity_bytes(262145, 1, 1, kTop64);
        std::cerr << "sampling top64 workspace accepted an oversized token domain\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    if (ops::sampling_workspace_capacity_bytes(257, 1, 16, ops::SamplerCandidates::Top20) !=
            ops::sampling_workspace_capacity_bytes(257, 1, 16) ||
        ops::sampling_workspace_capacity_bytes(kMuseDomain, 1, 8, kTop64) !=
            ops::sampling_workspace_capacity_bytes(kMuseDomain, 8, 8, kTop64)) {
        std::cerr << "sampling top64 workspace profile is wrong\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures            = 0;
    const std::size_t at_16 = ops::sampling_workspace_capacity_bytes(257, 16, 16);
    if (ops::sampling_workspace_capacity_bytes(256, 1, 16) != 0 || at_16 == 0 ||
        ops::sampling_workspace_capacity_bytes(257, 17, 17) != 0 ||
        ops::sampling_workspace_capacity_bytes(257, 1, 17) != at_16) {
        std::cerr << "sampling workspace route boundary contract failed\n";
        ++failures;
    }
    try {
        (void)ops::sampling_workspace_capacity_bytes(257, 0, 16);
        std::cerr << "sampling workspace accepted an invalid lane interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += greedy_contract();
    failures += deterministic_stochastic_contract();
    failures += heterogeneous_batch_contract();
    failures += filtered_distribution_contract();
    failures += capped_distribution_contract();
    failures += real_shape_distribution_contract();
    failures += rng_key_contract();
    failures += workspace_route_boundary_contract();
    failures += fp32_greedy_contract();
    failures += fp32_distribution_contract();
    // Inkling geometry up to 513 columns, and every width on fewer rows (each < 1 GiB).
    failures +=
        fp32_call_invariance_contract(201024, 200058, 1200, {1, 2, 8, 16, 17, 63, 64, 65, 513});
    failures += fp32_call_invariance_contract(32768, 32000, 4700, {1, 2, 16, 17, 65, 513, 4096});
    failures += top64_workspace_contract();
    failures += top64_greedy_contract();
    failures += top64_capped_distribution_contract();
    failures += top64_filtered_distribution_contract();
    failures += top64_heterogeneous_batch_contract();
    failures += top64_agrees_with_top20_contract();
    failures +=
        fp32_call_invariance_contract(kMuseRows, kMuseDomain, 600, {1, 2, 8, 17, 64, 513}, kTop64);

    std::cout << (failures == 0 ? "OK" : "FAIL") << " sample public contract\n";
    return failures == 0 ? 0 : 1;
}
