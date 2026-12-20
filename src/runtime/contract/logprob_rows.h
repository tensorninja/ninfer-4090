#pragma once

#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprobs.h"
#include "runtime/contract/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

// Marks `row` of a token_logprobs call as scored for a lane that asked for `scoring` and samples
// with `sampling`. A sampler-mode row carries the parameters its draws used.
inline void enable_logprob_row(ops::TokenLogprobRows& rows, std::int32_t row,
                               const LogprobScoring& scoring, const ops::SamplingConfig& sampling) {
    rows.enabled |= 1U << row;
    rows.top_n[row] = static_cast<std::int32_t>(scoring.top);
    if (scoring.mode == LogprobMode::Sampler) {
        rows.sampler |= 1U << row;
        rows.sampling[row] = {.temperature = sampling.temperature,
                              .top_k       = sampling.top_k,
                              .top_p       = sampling.top_p,
                              .min_p       = sampling.min_p};
    }
}

// Rows [first, first + count) of `rows`, renumbered from zero, for a call over just their columns.
inline ops::TokenLogprobRows logprob_row_slice(const ops::TokenLogprobRows& rows, std::size_t first,
                                               std::size_t count) {
    ops::TokenLogprobRows part{.cols_per_row = rows.cols_per_row, .candidates = rows.candidates};
    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t source = first + row;
        const std::uint32_t bit  = 1U << row;
        part.top_n[row]          = rows.top_n[source];
        part.sampling[row]       = rows.sampling[source];
        if (((rows.enabled >> source) & 1U) != 0) { part.enabled |= bit; }
        if (((rows.sampler >> source) & 1U) != 0) { part.sampler |= bit; }
    }
    return part;
}

} // namespace ninfer::runtime
