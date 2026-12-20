#pragma once

#include <ninfer/targets/muse_glimmer/frontend.h>

#include "runtime/contract/vision_lease.h"
#include "targets/muse_glimmer/impl/vision/encoder.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::muse_glimmer::detail {

template <class Variant>
inline constexpr std::size_t vision_output_bytes =
    2ULL * Variant::TextConfig::hidden * VisionEncoder<Variant>::max_rows;

template <class Variant>
runtime::VisionLeaseLayout vision_lease_layout(std::size_t pinned_bytes) {
    return {pinned_bytes, VisionEncoder<Variant>::workspace_bytes(), vision_output_bytes<Variant>};
}

inline bool media_after(const PreparedPrompt& prompt, std::uint32_t depth) {
    if (prompt.media.empty()) { return false; }
    const auto& last = prompt.media.back().runs.back();
    return last.token_begin + last.count > depth;
}

// One image or a bounded batch of consecutive complete video groups. Text chunks may split
// groups. The output survives those chunks, while the encoder scratch is immediately reusable.
struct VisionBatch {
    std::size_t item, first, groups;
    std::uint32_t begin;
};

template <class Variant>
std::vector<VisionBatch> plan_vision(const PreparedPrompt& prompt, std::uint32_t depth) {
    std::vector<VisionBatch> batches;
    for (std::size_t item = 0; item < prompt.media.size(); ++item) {
        const auto& runs = prompt.media[item].runs;
        const auto first = std::find_if(runs.begin(), runs.end(), [depth](const auto& run) {
            return run.token_begin + run.count > depth;
        });
        if (first == runs.end()) { continue; }
        const std::size_t limit = VisionEncoder<Variant>::max_rows / first->count;
        for (std::size_t i = first - runs.begin(); i < runs.size(); i += limit) {
            batches.push_back({item, i, std::min(limit, runs.size() - i), runs[i].token_begin});
        }
    }
    return batches;
}

struct VisionSession {
    std::unique_ptr<runtime::VisionLease> lease;
    DeviceSpan output;
    std::vector<VisionBatch> batches;
    std::size_t next = 0;
    std::span<const PlaceholderRun> runs;

    template <class Variant>
    void prepare(PreparedPrompt& prompt, std::uint32_t& end,
                 const typename Variant::ModelView::Vision& weights, WorkspaceArena& workspace,
                 GenerationTimings& timings, DeviceContext& device) {
        using Clock = std::chrono::steady_clock;
        if (runs.empty()) {
            const auto& batch = batches[next];
            if (batch.begin >= end) { return; }
            auto& span     = prompt.media[batch.item];
            runs           = std::span(span.runs).subspan(batch.first, batch.groups);
            const int rows = static_cast<int>(batch.groups * runs.front().count);
            Tensor features(output.data, DType::BF16, {Variant::TextConfig::hidden, rows});
            const auto started = Clock::now();
            VisionEncoder<Variant>::encode(weights, span.item, static_cast<int>(batch.first),
                                           static_cast<int>(batch.groups), workspace, features,
                                           device.stream);
            device.synchronize();
            timings.vision_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            timings.encoded_vision_tokens += rows;
            ++next;
            if (next == batches.size() || batches[next].item != batch.item) {
                std::vector<std::uint8_t>().swap(span.item.patches);
            }
        }
        // Only clip when the next batch would overwrite still-live features.
        if (next < batches.size()) { end = std::min(end, batches[next].begin); }
    }

    void scatter(const Tensor& x, std::uint32_t begin, std::uint32_t end,
                 cudaStream_t stream) const {
        const auto stride = x.nb[1];
        for (const auto& run : runs) {
            const auto lo = std::max(begin, run.token_begin);
            const auto hi = std::min(end, run.token_begin + run.count);
            if (lo >= hi) { continue; }
            const auto row = run.feature_row - runs.front().feature_row + (lo - run.token_begin);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(x.data) + (lo - begin) * stride,
                                       static_cast<std::byte*>(output.data) + row * stride,
                                       (hi - lo) * stride, cudaMemcpyDeviceToDevice, stream));
        }
    }

    [[nodiscard]] bool finished(std::uint32_t end) {
        if (!runs.empty() && end >= runs.back().token_begin + runs.back().count) { runs = {}; }
        return runs.empty() && next == batches.size();
    }
};

// The steps a prefill of `prompt` over [begin, total) takes when each step ends at begin + chunk
// or the next of the ascending `frontiers` and, as VisionSession::prepare clips it, at the next of
// `batches` while an encoded batch's features are live. Mirrors prepare and finished exactly.
[[nodiscard]] inline std::uint64_t vision_prefill_steps(const PreparedPrompt& prompt,
                                                        std::span<const VisionBatch> batches,
                                                        std::uint32_t begin, std::uint32_t total,
                                                        std::uint32_t chunk,
                                                        std::span<const std::uint32_t> frontiers) {
    std::uint64_t steps    = 0;
    std::size_t next       = 0;
    std::size_t frontier   = 0;
    bool live              = false;
    std::uint32_t live_end = 0;
    while (begin < total) {
        while (frontier < frontiers.size() && frontiers[frontier] <= begin) { ++frontier; }
        std::uint32_t end = std::min(total, begin + chunk);
        if (frontier < frontiers.size()) { end = std::min(end, frontiers[frontier]); }
        if (!live && next < batches.size() && batches[next].begin < end) {
            const VisionBatch& batch = batches[next];
            const auto& last = prompt.media[batch.item].runs[batch.first + batch.groups - 1];
            live             = true;
            live_end         = last.token_begin + last.count;
            ++next;
        }
        if (live && next < batches.size()) { end = std::min(end, batches[next].begin); }
        if (end <= begin) { throw std::logic_error("a Vision batch boundary stalls the prefill"); }
        if (live && end >= live_end) { live = false; }
        begin = end;
        ++steps;
    }
    return steps;
}

} // namespace ninfer::targets::muse_glimmer::detail
