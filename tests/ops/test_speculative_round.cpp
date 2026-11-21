#include "ninfer/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

template <typename T>
void initialize(GuardedDeviceBuffer& buffer, const std::vector<T>& values) {
    buffer.copy_from_host(values.data(), values.size() * sizeof(T));
}

template <typename T>
std::vector<T> read(const GuardedDeviceBuffer& buffer, std::size_t count) {
    return from_device<T>(buffer.data(), count);
}

DeviceBuffer device_config(const ops::SamplingConfig& config) {
    return to_device(std::vector<ops::SamplingConfig>{config});
}

struct VerifyInputsExpected {
    std::vector<std::int32_t> verify_ids;
    std::vector<std::int32_t> positions;
};

VerifyInputsExpected verify_inputs_oracle(std::int32_t token,
                                          const std::vector<std::int32_t>& drafts,
                                          std::int32_t length) {
    VerifyInputsExpected expected{
        .verify_ids = std::vector<std::int32_t>(drafts.size() + 1),
        .positions  = std::vector<std::int32_t>(drafts.size() + 1),
    };
    expected.verify_ids[0] = token;
    for (std::size_t i = 0; i < drafts.size(); ++i) expected.verify_ids[i + 1] = drafts[i];
    for (std::size_t i = 0; i < expected.positions.size(); ++i) {
        expected.positions[i] = length + static_cast<std::int32_t>(i);
    }
    return expected;
}

int prepare_verify_case(int k) {
    const std::int32_t token_value  = 70000 + k;
    const std::int32_t length_value = 1000 - k;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) drafts[static_cast<std::size_t>(i)] = 37 + 7919 * i;
    const auto expected = verify_inputs_oracle(token_value, drafts, length_value);

    DeviceBuffer d_token  = to_device<std::int32_t>({token_value});
    DeviceBuffer d_drafts = to_device(drafts);
    DeviceBuffer d_length = to_device<std::int32_t>({length_value});
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    GuardedDeviceBuffer d_verify(expected.verify_ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_positions(expected.positions.size() * sizeof(std::int32_t));
    d_verify.fill(0xcd);
    d_positions.fill(0xef);

    Tensor token(d_token.p, DType::I32, {1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor length(d_length.p, DType::I32, {1});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor verify(d_verify.data(), DType::I32, {k + 1});
    Tensor positions(d_positions.data(), DType::I32, {k + 1});
    ops::speculative_prepare_verify_inputs(token, draft_tensor, length, extent, verify, positions,
                                           nullptr);
    cuda_synchronize();

    const std::string label = "speculative prepare K=" + std::to_string(k);
    int failures =
        verify_exact((label + " verify ids").c_str(),
                     read<std::int32_t>(d_verify, expected.verify_ids.size()), expected.verify_ids);
    failures += verify_exact((label + " positions").c_str(),
                             read<std::int32_t>(d_positions, expected.positions.size()),
                             expected.positions);
    failures += verify_exact((label + " token unchanged").c_str(),
                             from_device<std::int32_t>(d_token, 1), {token_value});
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " length unchanged").c_str(),
                             from_device<std::int32_t>(d_length, 1), {length_value});
    failures += d_verify.verify_guards((label + " verify guards").c_str());
    failures += d_positions.verify_guards((label + " positions guards").c_str());
    return failures;
}

struct AcceptExpected {
    std::vector<std::int32_t> sampled;
    std::int32_t num_sampled;
    std::int32_t accepted;
    std::int32_t length;
    std::int32_t token;
};

AcceptExpected accept_state_oracle(const std::vector<std::int32_t>& drafts, std::int32_t accepted,
                                   std::int32_t terminal_token, std::int32_t initial_length) {
    const int k = static_cast<int>(drafts.size());
    AcceptExpected expected{
        .sampled     = std::vector<std::int32_t>(static_cast<std::size_t>(k + 1), 0),
        .num_sampled = accepted + 1,
        .accepted    = accepted,
        .length      = initial_length + accepted + 1,
        .token       = terminal_token,
    };
    for (int i = 0; i < accepted; ++i) {
        expected.sampled[static_cast<std::size_t>(i)] = drafts[static_cast<std::size_t>(i)];
    }
    expected.sampled[static_cast<std::size_t>(accepted)] = terminal_token;
    return expected;
}

int execute_accept_case(const std::string& label, const std::vector<std::int32_t>& target_tokens,
                        const std::vector<std::uint16_t>& logits_bits, int physical_rows,
                        const std::vector<std::int32_t>& drafts, std::int32_t initial_length,
                        int token_domain, ops::SamplingConfig config,
                        const std::vector<std::int32_t>& initial_token_counts,
                        const AcceptExpected& expected) {
    const int k              = static_cast<int>(drafts.size());
    DeviceBuffer d_targets   = to_device(target_tokens);
    DeviceBuffer d_logits    = to_device(logits_bits);
    DeviceBuffer d_drafts    = to_device(drafts);
    DeviceBuffer d_counts    = to_device(initial_token_counts);
    config.token_counts      = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config    = device_config(config);
    const auto config_before = from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig));

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    initialize(d_length, std::vector<std::int32_t>{initial_length});
    initialize(d_token, std::vector<std::int32_t>{-1234567});
    d_sampled.fill(0x9d);
    initialize(d_num, std::vector<std::int32_t>{-11});
    initialize(d_accepted, std::vector<std::int32_t>{-13});

    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits(d_logits.p, DType::BF16, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(
        targets, logits, draft_tensor, extent, length, token, sampled, num_sampled, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_config.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " sampled").c_str(), read<std::int32_t>(d_sampled, k + 1),
                                expected.sampled);
    failures += verify_exact((label + " num sampled").c_str(), read<std::int32_t>(d_num, 1),
                             {expected.num_sampled});
    failures += verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                             {expected.accepted});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {expected.length});
    failures +=
        verify_exact((label + " token").c_str(), read<std::int32_t>(d_token, 1), {expected.token});

    failures +=
        verify_exact((label + " target tokens unchanged").c_str(),
                     from_device<std::int32_t>(d_targets, target_tokens.size()), target_tokens);
    failures += verify_exact((label + " logits unchanged").c_str(),
                             from_device<std::uint16_t>(d_logits, logits_bits.size()), logits_bits);
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " config unchanged").c_str(),
                             from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig)),
                             config_before);

    auto expected_counts = initial_token_counts;
    if (config.temperature > 0.0f) {
        for (int i = 0; i < expected.num_sampled; ++i) {
            ++expected_counts[static_cast<std::size_t>(
                expected.sampled[static_cast<std::size_t>(i)])];
        }
    }
    failures +=
        verify_exact((label + " token counts").c_str(),
                     from_device<std::int32_t>(d_counts, expected_counts.size()), expected_counts);

    failures += d_length.verify_guards((label + " length guards").c_str());
    failures += d_token.verify_guards((label + " token guards").c_str());
    failures += d_sampled.verify_guards((label + " sampled guards").c_str());
    failures += d_num.verify_guards((label + " num guards").c_str());
    failures += d_accepted.verify_guards((label + " accepted guards").c_str());
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int greedy_accept_case(int k, int accepted_count, int token_domain = 64) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        targets[static_cast<std::size_t>(i)] = 3 + 2 * i;
        if (i < k) drafts[static_cast<std::size_t>(i)] = targets[static_cast<std::size_t>(i)];
    }
    if (accepted_count < k) {
        drafts[static_cast<std::size_t>(accepted_count)] =
            targets[static_cast<std::size_t>(accepted_count)] + 1;
    }
    const std::int32_t initial_length = 200 + k;
    const auto expected               = accept_state_oracle(
        drafts, accepted_count, targets[static_cast<std::size_t>(accepted_count)], initial_length);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(token_domain) * (k + 1));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<std::uint16_t>(0x3f00u + (i % 127u));
    }
    std::vector<std::int32_t> token_counts(token_domain);
    for (int i = 0; i < token_domain; ++i) token_counts[static_cast<std::size_t>(i)] = i % 5;
    return execute_accept_case("speculative greedy K=" + std::to_string(k) +
                                   " A=" + std::to_string(accepted_count),
                               targets, logits, token_domain, drafts, initial_length, token_domain,
                               ops::SamplingConfig{}, token_counts, expected);
}

int deterministic_sampling_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 101 + i;
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) logits_bits[i] = f32_to_bf16(logits[i]);

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    config.top_p       = 0.9f;
    config.min_p       = 0.5f;
    config.seed        = 0x123456789abcdef0ull;
    return execute_accept_case("speculative sampling deterministic support", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected);
}

int batched_sampling_workspace_stride_case() {
    constexpr int physical_rows = 257;
    constexpr int token_domain  = 257;
    constexpr int k             = 3;
    constexpr int batch         = 2;
    constexpr int columns       = k + 1;

    const std::vector<std::int32_t> drafts{10, 11, 12, 30, 31, 32};
    const std::vector<std::int32_t> winners{10, 20, 21, 22, 30, 31, 32, 33};
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns * batch,
                                      f32_to_bf16(-20.0f));
    for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < columns; ++col) {
            const std::size_t base =
                (static_cast<std::size_t>(row) * columns + col) * physical_rows;
            logits[base + static_cast<std::size_t>(winners[row * columns + col])] =
                f32_to_bf16(20.0f);
        }
    }

    DeviceBuffer d_targets = to_device(winners);
    DeviceBuffer d_logits  = to_device(logits);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device<std::int32_t>({k, k});
    DeviceBuffer d_lengths = to_device<std::int32_t>({100, 200});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1, -1});
    DeviceBuffer d_licensed(static_cast<std::size_t>(columns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    const std::vector<ops::SamplingConfig> configs{config, config};
    DeviceBuffer d_configs = to_device(configs);

    Tensor targets(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_tensor(d_logits.p, DType::BF16, {physical_rows, columns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {columns, batch});
    Tensor counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch,
                                                                       batch);
    WorkspaceArena workspace(workspace_bytes);
    ops::speculative_accept_greedy_drafts(
        targets, logits_tensor, draft_tensor, extents, lengths, anchors, licensed, counts, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact("speculative sampling B=2 licensed",
                                from_device<std::int32_t>(d_licensed, columns * batch),
                                {10, 20, 0, 0, 30, 31, 32, 33});
    failures += verify_exact("speculative sampling B=2 counts",
                             from_device<std::int32_t>(d_counts, batch), {2, 4});
    failures += verify_exact("speculative sampling B=2 accepted",
                             from_device<std::int32_t>(d_accepted, batch), {1, 3});
    failures += verify_exact("speculative sampling B=2 lengths",
                             from_device<std::int32_t>(d_lengths, batch), {102, 204});
    failures += verify_exact("speculative sampling B=2 anchors",
                             from_device<std::int32_t>(d_anchors, batch), {20, 33});
    return failures;
}

int prepare_block_verify_case(int k, int batch) {
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k) * batch);
    std::vector<std::int32_t> expected(static_cast<std::size_t>(k + 1) * batch);
    for (int b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)]            = 90000 + b;
        expected[static_cast<std::size_t>(b) * (k + 1)] = 90000 + b;
        for (int i = 0; i < k; ++i) {
            const std::int32_t id                                   = 1000 * i + 17 * b;
            drafts[static_cast<std::size_t>(i) * batch + b]         = id;
            expected[static_cast<std::size_t>(b) * (k + 1) + 1 + i] = id;
        }
    }
    DeviceBuffer d_anchors = to_device(anchors);
    DeviceBuffer d_drafts  = to_device(drafts);
    GuardedDeviceBuffer d_ids(expected.size() * sizeof(std::int32_t));
    d_ids.fill(0xcd);
    Tensor anchor_tensor(d_anchors.p, DType::I32, {batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {batch, k});
    Tensor ids(d_ids.data(), DType::I32, {k + 1, batch});
    ops::speculative_prepare_block_verify_ids(anchor_tensor, draft_tensor, ids, nullptr);
    cuda_synchronize();
    const std::string label =
        "speculative block verify ids K=" + std::to_string(k) + " B=" + std::to_string(batch);
    int failures =
        verify_exact(label.c_str(), read<std::int32_t>(d_ids, expected.size()), expected);
    failures += d_ids.verify_guards((label + " guards").c_str());
    return failures;
}

// speculative_accept_block_drafts: drafts [B,K] and draft logits [rows,B,K] are step-major,
// target logits [rows,K+1,B] and licensed tokens [K+1,B] are row-major.
struct BlockAcceptRun {
    std::vector<std::int32_t> licensed;
    std::vector<std::int32_t> counts;
    std::vector<std::int32_t> accepted;
};

// Launches `trials` independent rounds that share logits and configs and differ in drafts and
// lengths, then checks the output invariants every round must satisfy.
BlockAcceptRun run_block_accept(const std::string& label, int& failures, int physical_rows,
                                int token_domain, int k, int batch, int trials,
                                const std::vector<float>& target,
                                const std::vector<std::uint16_t>& draft_bits,
                                const std::vector<std::int32_t>& drafts,
                                const std::vector<std::int32_t>& lengths,
                                const std::vector<ops::SamplingConfig>& configs,
                                const std::vector<ops::SamplingConfig>& draft_configs) {
    const auto rounds       = static_cast<std::size_t>(trials);
    const auto columns      = static_cast<std::size_t>(k + 1) * batch;
    DeviceBuffer d_target   = to_device(target);
    DeviceBuffer d_draft    = to_device(draft_bits);
    DeviceBuffer d_drafts   = to_device(drafts);
    DeviceBuffer d_lengths  = to_device(lengths);
    DeviceBuffer d_configs  = to_device(configs);
    DeviceBuffer d_dconfigs = to_device(draft_configs);
    GuardedDeviceBuffer d_licensed(rounds * columns * sizeof(std::int32_t));
    GuardedDeviceBuffer d_counts(rounds * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(rounds * batch * sizeof(std::int32_t));
    d_licensed.fill(0x9d);
    d_counts.fill(0x9d);
    d_accepted.fill(0x9d);

    const std::size_t bytes =
        ops::speculative_accept_block_drafts_workspace_capacity_bytes(token_domain, k, batch);
    WorkspaceArena workspace(bytes);
    Tensor target_tensor(d_target.p, DType::FP32, {physical_rows, k + 1, batch});
    Tensor draft_tensor(d_draft.p, DType::BF16, {physical_rows, batch, k});
    for (int t = 0; t < trials; ++t) {
        const auto offset = static_cast<std::size_t>(t);
        Tensor ids(static_cast<std::int32_t*>(d_drafts.p) + offset * k * batch, DType::I32,
                   {batch, k});
        Tensor length(static_cast<std::int32_t*>(d_lengths.p) + offset * batch, DType::I32,
                      {batch});
        Tensor licensed(static_cast<std::int32_t*>(d_licensed.data()) + offset * columns,
                        DType::I32, {k + 1, batch});
        Tensor counts(static_cast<std::int32_t*>(d_counts.data()) + offset * batch, DType::I32,
                      {batch});
        Tensor accepted(static_cast<std::int32_t*>(d_accepted.data()) + offset * batch, DType::I32,
                        {batch});
        ops::speculative_accept_block_drafts(
            target_tensor, draft_tensor, ids, length, licensed, counts, accepted, token_domain,
            static_cast<const ops::SamplingConfig*>(d_configs.p),
            static_cast<const ops::SamplingConfig*>(d_dconfigs.p), workspace, nullptr);
    }
    cuda_synchronize();

    BlockAcceptRun run{
        .licensed = read<std::int32_t>(d_licensed, rounds * columns),
        .counts   = read<std::int32_t>(d_counts, rounds * batch),
        .accepted = read<std::int32_t>(d_accepted, rounds * batch),
    };
    failures += d_licensed.verify_guards((label + " licensed guards").c_str());
    failures += d_counts.verify_guards((label + " counts guards").c_str());
    failures += d_accepted.verify_guards((label + " accepted guards").c_str());
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " lengths unchanged").c_str(),
                             from_device<std::int32_t>(d_lengths, lengths.size()), lengths);
    if (workspace.used() != 0 || workspace.peak_used() != bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    int malformed = 0;
    for (std::size_t r = 0; r < rounds * batch; ++r) {
        const int a          = run.accepted[r];
        const std::size_t t  = r / batch;
        const std::size_t b  = r % batch;
        const auto* tokens   = run.licensed.data() + r * (k + 1);
        const auto* proposal = drafts.data() + t * k * batch;
        bool ok              = a >= 0 && a <= k && run.counts[r] == a + 1 && tokens[a] >= 0 &&
                  tokens[a] < token_domain;
        for (int i = 0; ok && i < a; ++i) {
            ok = tokens[i] == proposal[static_cast<std::size_t>(i) * batch + b];
        }
        for (int i = a + 1; ok && i <= k; ++i) { ok = tokens[i] == 0; }
        if (!ok) { ++malformed; }
    }
    if (malformed != 0) {
        std::cerr << label << ": " << malformed << " malformed licensed rows\n";
        ++failures;
    }
    return run;
}

// The truncated distribution sample() builds at temperature `temperature` with no penalties,
// top-p or min-p: softmax over the best kSamplerCandidateCap (20) logits, ties to lower ids.
std::vector<double> truncated_distribution(const float* logits, int token_domain,
                                           float temperature) {
    std::vector<int> order(static_cast<std::size_t>(token_domain));
    for (int v = 0; v < token_domain; ++v) order[static_cast<std::size_t>(v)] = v;
    std::partial_sort(order.begin(), order.begin() + 20, order.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    std::vector<double> p(static_cast<std::size_t>(token_domain), 0.0);
    const double m = logits[order[0]] / temperature;
    double sum     = 0.0;
    for (int j = 0; j < 20; ++j) {
        const double e = std::exp(logits[order[static_cast<std::size_t>(j)]] / temperature - m);
        p[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])] = e;
        sum += e;
    }
    for (double& x : p) x /= sum;
    return p;
}

int draw(const std::vector<double>& p, std::mt19937_64& rng) {
    std::discrete_distribution<int> dist(p.begin(), p.end());
    return dist(rng);
}

// Empirical frequencies of `tokens` against `p`: every bin within five binomial standard errors.
int check_distribution(const std::string& label, const std::vector<int>& tokens,
                       const std::vector<double>& p) {
    std::vector<double> freq(p.size(), 0.0);
    for (const int t : tokens) freq[static_cast<std::size_t>(t)] += 1.0;
    const double n = static_cast<double>(tokens.size());
    int failures   = 0;
    for (std::size_t v = 0; v < p.size(); ++v) {
        const double sigma = std::sqrt(std::max(p[v] * (1.0 - p[v]), 1e-4) / n);
        if (std::abs(freq[v] / n - p[v]) > 5.0 * sigma + 1e-3) {
            std::cerr << label << ": token " << v << " frequency " << freq[v] / n << " expected "
                      << p[v] << " (n=" << n << ")\n";
            ++failures;
        }
    }
    return failures;
}

// Rejection sampling must emit, at every position reached, exactly the target distribution, and
// accept proposal i with probability sum_v min(p_i(v), q_i(v)).
int block_accept_statistics_case(bool point_mass) {
    constexpr int physical_rows = 1040;
    constexpr int token_domain  = 1024;
    constexpr int k             = 3;
    constexpr int batch         = 8;
    constexpr int trials        = 3000;
    const std::string label =
        std::string("speculative block accept statistics ") + (point_mass ? "point" : "sampled");

    std::vector<float> target(static_cast<std::size_t>(physical_rows) * (k + 1) * batch, -40.0f);
    std::vector<float> draft(static_cast<std::size_t>(physical_rows) * batch * k, -40.0f);
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j <= k; ++j) {
            float* column =
                target.data() + (static_cast<std::size_t>(b) * (k + 1) + j) * physical_rows;
            for (int s = 0; s < 6; ++s) column[100 + 3 * j + s] = 2.0f - 0.5f * s;
            column[token_domain] = 50.0f; // outside the domain: never a candidate
        }
        for (int i = 0; i < k; ++i) {
            float* column =
                draft.data() + (static_cast<std::size_t>(i) * batch + b) * physical_rows;
            for (int s = 0; s < 6; ++s) column[101 + 3 * i + s] = 1.0f + 0.25f * ((s * 5) % 6);
        }
    }
    std::vector<std::uint16_t> draft_bits(draft.size());
    for (std::size_t i = 0; i < draft.size(); ++i) {
        draft_bits[i] = f32_to_bf16(draft[i]);
        draft[i]      = bf16_to_f32(draft_bits[i]);
    }

    constexpr float draft_temperature = 0.7f;
    std::vector<std::vector<double>> p(k + 1);
    std::vector<std::vector<double>> q(k);
    std::vector<double> accept_rate(k, 0.0);
    for (int j = 0; j <= k; ++j) {
        p[static_cast<std::size_t>(j)] = truncated_distribution(
            target.data() + static_cast<std::size_t>(j) * physical_rows, token_domain, 1.0f);
    }
    for (int i = 0; i < k; ++i) {
        const float* column = draft.data() + static_cast<std::size_t>(i) * batch * physical_rows;
        auto& qi            = q[static_cast<std::size_t>(i)];
        if (point_mass) {
            qi.assign(token_domain, 0.0);
            qi[static_cast<std::size_t>(std::max_element(column, column + token_domain) - column)] =
                1.0;
        } else {
            qi = truncated_distribution(column, token_domain, draft_temperature);
        }
        for (int v = 0; v < token_domain; ++v) {
            accept_rate[static_cast<std::size_t>(i)] +=
                std::min(p[static_cast<std::size_t>(i)][v], qi[static_cast<std::size_t>(v)]);
        }
    }

    std::mt19937_64 rng(0x5eedu + (point_mass ? 1u : 0u));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(trials) * k * batch);
    std::vector<std::int32_t> lengths(static_cast<std::size_t>(trials) * batch);
    for (int t = 0; t < trials; ++t) {
        for (int b = 0; b < batch; ++b) {
            lengths[static_cast<std::size_t>(t) * batch + b] = 37 + 11 * t + b;
            for (int i = 0; i < k; ++i) {
                drafts[(static_cast<std::size_t>(t) * k + i) * batch + b] =
                    draw(q[static_cast<std::size_t>(i)], rng);
            }
        }
    }
    std::vector<ops::SamplingConfig> configs(batch);
    std::vector<ops::SamplingConfig> draft_configs(batch);
    for (int b = 0; b < batch; ++b) {
        configs[static_cast<std::size_t>(b)].temperature = 1.0f;
        configs[static_cast<std::size_t>(b)].seed        = 0x9e3779b97f4a7c15ull * (b + 1);
        draft_configs[static_cast<std::size_t>(b)].temperature =
            point_mass ? 0.0f : draft_temperature;
    }

    int failures = 0;
    const auto run =
        run_block_accept(label, failures, physical_rows, token_domain, k, batch, trials, target,
                         draft_bits, drafts, lengths, configs, draft_configs);

    // Position j is reached when proposals 0..j-1 were accepted; it then holds proposal j when
    // accepted and otherwise the correction (or the bonus at j=K). Either way it follows p_j.
    for (int j = 0; j <= k; ++j) {
        std::vector<int> emitted;
        int reached = 0;
        int taken   = 0;
        for (std::size_t r = 0; r < run.accepted.size(); ++r) {
            if (run.accepted[r] < j) { continue; }
            ++reached;
            emitted.push_back(run.licensed[r * (k + 1) + j]);
            if (run.accepted[r] > j) { ++taken; }
        }
        failures += check_distribution(label + " position " + std::to_string(j), emitted,
                                       p[static_cast<std::size_t>(j)]);
        if (j < k) {
            const double rate  = accept_rate[static_cast<std::size_t>(j)];
            const double sigma = std::sqrt(rate * (1.0 - rate) / reached);
            if (std::abs(static_cast<double>(taken) / reached - rate) > 5.0 * sigma + 1e-3) {
                std::cerr << label << ": acceptance " << j << " = "
                          << static_cast<double>(taken) / reached << " expected " << rate << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

// Greedy rows license the longest matching prefix plus the target argmax. A top_k=1 stochastic row
// has a point-mass p, so it accepts exactly the matching prefix and corrects to the argmax too.
int block_accept_greedy_case() {
    constexpr int physical_rows = 600;
    constexpr int token_domain  = 520;
    constexpr int k             = 7;
    constexpr int batch         = 4;
    const std::vector<int> match{0, 3, 7, 5};
    std::vector<float> target(static_cast<std::size_t>(physical_rows) * (k + 1) * batch);
    std::vector<std::uint16_t> draft_bits(static_cast<std::size_t>(physical_rows) * batch * k);
    for (std::size_t i = 0; i < target.size(); ++i) target[i] = static_cast<float>(i % 97) * 0.01f;
    for (std::size_t i = 0; i < draft_bits.size(); ++i) {
        draft_bits[i] = f32_to_bf16(static_cast<float>(i % 89) * 0.01f);
    }
    std::vector<std::int32_t> argmax(static_cast<std::size_t>(k + 1) * batch);
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k) * batch);
    std::vector<std::int32_t> expected(static_cast<std::size_t>(k + 1) * batch, 0);
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j <= k; ++j) {
            const int winner                                  = 7 + 61 * j + b;
            argmax[static_cast<std::size_t>(b) * (k + 1) + j] = winner;
            target[(static_cast<std::size_t>(b) * (k + 1) + j) * physical_rows + winner] = 9.0f;
            target[(static_cast<std::size_t>(b) * (k + 1) + j) * physical_rows + token_domain] =
                90.0f;
        }
        for (int i = 0; i < k; ++i) {
            const int winner = argmax[static_cast<std::size_t>(b) * (k + 1) + i];
            drafts[static_cast<std::size_t>(i) * batch + b] =
                i < match[static_cast<std::size_t>(b)] ? winner : winner + 1;
        }
        const int a = match[static_cast<std::size_t>(b)];
        for (int i = 0; i < a; ++i) {
            expected[static_cast<std::size_t>(b) * (k + 1) + i] =
                drafts[static_cast<std::size_t>(i) * batch + b];
        }
        expected[static_cast<std::size_t>(b) * (k + 1) + a] =
            argmax[static_cast<std::size_t>(b) * (k + 1) + a];
    }
    std::vector<ops::SamplingConfig> configs(batch);
    std::vector<ops::SamplingConfig> draft_configs(batch);
    configs[3].temperature       = 1.0f;
    configs[3].top_k             = 1;
    configs[3].seed              = 99;
    draft_configs[3].temperature = 0.5f;
    const std::vector<std::int32_t> lengths{10, 20, 30, 40};

    int failures = 0;
    const auto run =
        run_block_accept("speculative block accept greedy", failures, physical_rows, token_domain,
                         k, batch, 1, target, draft_bits, drafts, lengths, configs, draft_configs);
    failures += verify_exact("speculative block accept greedy licensed", run.licensed, expected);
    failures += verify_exact("speculative block accept greedy accepted", run.accepted,
                             {match[0], match[1], match[2], match[3]});
    return failures;
}

int select_hidden_case(int rows, int columns, int accepted_value) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * columns);
    for (int col = 0; col < columns; ++col) {
        for (int row = 0; row < rows; ++row) {
            hidden[static_cast<std::size_t>(col) * rows + row] =
                static_cast<std::uint16_t>(0x0100u + ((col * 257 + row * 13) & 0x7fffu));
        }
    }
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows));
    std::copy_n(hidden.begin() + static_cast<std::ptrdiff_t>(accepted_value) * rows, rows,
                expected.begin());

    DeviceBuffer d_hidden   = to_device(hidden);
    DeviceBuffer d_accepted = to_device<std::int32_t>({accepted_value});
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
    d_out.fill(0xcd);
    Tensor hidden_tensor(d_hidden.p, DType::BF16, {rows, columns});
    Tensor accepted(d_accepted.p, DType::I32, {1});
    Tensor out(d_out.data(), DType::BF16, {rows, 1});
    ops::speculative_select_accepted_hidden(hidden_tensor, accepted, out, nullptr);
    cuda_synchronize();

    const std::string label =
        "speculative select D=" + std::to_string(rows) + " A=" + std::to_string(accepted_value);
    int failures = verify_exact((label + " output").c_str(),
                                read<std::uint16_t>(d_out, expected.size()), expected);
    failures += verify_exact((label + " hidden unchanged").c_str(),
                             from_device<std::uint16_t>(d_hidden, hidden.size()), hidden);
    failures += verify_exact((label + " accepted unchanged").c_str(),
                             from_device<std::int32_t>(d_accepted, 1), {accepted_value});
    failures += d_out.verify_guards((label + " output guards").c_str());
    return failures;
}

int remap_case(int token_count) {
    constexpr int map_size = 131072;
    std::vector<std::int32_t> id_map(map_size);
    for (int i = 0; i < map_size; ++i) {
        const auto value                    = 65537u * static_cast<std::uint32_t>(i) + 17u;
        id_map[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(value & (map_size - 1u));
    }
    std::vector<std::int32_t> proposals(static_cast<std::size_t>(token_count));
    for (int i = 0; i < token_count; ++i) {
        proposals[static_cast<std::size_t>(i)] =
            i == 0 ? 0 : (i == token_count - 1 ? map_size - 1 : (7919 * i) & (map_size - 1));
    }
    std::vector<std::int32_t> expected(proposals.size());
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        expected[i] = id_map[static_cast<std::size_t>(proposals[i])];
    }

    DeviceBuffer d_map = to_device(id_map);
    GuardedDeviceBuffer d_proposals(proposals.size() * sizeof(std::int32_t));
    initialize(d_proposals, proposals);
    Tensor proposal_tensor(d_proposals.data(), DType::I32, {token_count});
    ops::proposal_remap_token_ids(proposal_tensor, static_cast<const std::int32_t*>(d_map.p),
                                  map_size, nullptr);
    cuda_synchronize();

    const std::string label = "proposal remap T=" + std::to_string(token_count);
    int failures            = verify_exact((label + " in-place output").c_str(),
                                           read<std::int32_t>(d_proposals, proposals.size()), expected);
    failures += verify_exact((label + " map unchanged").c_str(),
                             from_device<std::int32_t>(d_map, id_map.size()), id_map);
    failures += d_proposals.verify_guards((label + " guards").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "speculative_round: SKIP (CUDA unavailable)\n";
        return 77;
    }

    int failures = 0;
    const std::size_t k15 =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 1);
    if (k15 == 0 || k15 != ops::sampling_workspace_capacity_bytes(257, 16, 16) ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 16, 16, 1, 1) != 0 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 1, 16, 1, 1) != k15 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 2) !=
            2 * k15) {
        std::cerr << "speculative accept workspace did not close over K+1 sampling columns\n";
        ++failures;
    }
    try {
        (void)ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 0, 15, 1, 1);
        std::cerr << "speculative accept workspace accepted an invalid draft interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    for (const int k : {1, 5, 15}) failures += prepare_verify_case(k);
    failures += greedy_accept_case(1, 0);
    failures += greedy_accept_case(5, 2);
    failures += greedy_accept_case(5, 5);
    failures += greedy_accept_case(15, 7, 257);
    failures += deterministic_sampling_case();
    failures += batched_sampling_workspace_stride_case();
    failures += prepare_block_verify_case(7, 1);
    failures += prepare_block_verify_case(7, 8);
    failures += prepare_block_verify_case(3, 5);
    failures += block_accept_greedy_case();
    failures += block_accept_statistics_case(false);
    failures += block_accept_statistics_case(true);
    failures += select_hidden_case(5120, 6, 0);
    failures += select_hidden_case(5120, 6, 5);
    failures += select_hidden_case(2048, 16, 7);
    failures += remap_case(1);
    failures += remap_case(15);
    failures += remap_case(120);

    if (failures != 0) {
        std::cerr << "speculative_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "speculative_round: PASS\n";
    return 0;
}
