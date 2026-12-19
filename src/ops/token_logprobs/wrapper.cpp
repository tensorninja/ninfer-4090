// ninfer::ops - token_logprobs wrapper: public api validation and dispatch.
#include "ninfer/ops/token_logprobs.h"

#include "ops/token_logprobs/launch.h"
#include "ops/token_logprobs/layout.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {

namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

bool valid_domain(std::int32_t token_domain) {
    return token_domain > 0 && token_domain <= kTokenLogprobsMaxTokenDomain;
}

} // namespace

std::size_t token_logprobs_workspace_capacity_bytes(std::int32_t token_domain,
                                                    std::int32_t min_columns,
                                                    std::int32_t max_columns) {
    require(valid_domain(token_domain) && min_columns > 0 && max_columns >= min_columns &&
                max_columns <= kTokenLogprobsMaxColumns,
            "token_logprobs workspace: invalid profile or column interval");
    return detail::make_token_logprobs_workspace_layout(token_domain, max_columns,
                                                        kTokenLogprobsMaxTop)
        .bytes;
}

std::size_t token_logprobs_workspace_capacity_bytes(std::int32_t token_domain,
                                                    std::int32_t min_columns,
                                                    std::int32_t max_columns,
                                                    SamplerCandidates candidates) {
    if (candidates == SamplerCandidates::Top20) {
        return token_logprobs_workspace_capacity_bytes(token_domain, min_columns, max_columns);
    }
    require(candidates == SamplerCandidates::Top64 && token_domain > 0 &&
                token_domain <= kTokenLogprobsTop64MaxTokenDomain && min_columns > 0 &&
                max_columns >= min_columns && max_columns <= kTokenLogprobsMaxColumns,
            "token_logprobs workspace: invalid top-64 profile or column interval");
    return detail::make_token_logprobs_workspace_layout(token_domain, max_columns,
                                                        detail::kLogprobTop64Rank)
        .bytes;
}

void token_logprobs(const Tensor& logits, const Tensor& tokens, const Tensor* row_counts,
                    std::int32_t token_domain, const TokenLogprobRows& rows, LogprobRecord* out,
                    WorkspaceArena& workspace, cudaStream_t stream) {
    require(logits.dtype == DType::BF16 || logits.dtype == DType::FP32,
            "token_logprobs: logits must be BF16 or FP32");
    require(logits.data != nullptr && logits.ne[2] == 1 && logits.ne[3] == 1,
            "token_logprobs: logits must be rank-2 [physical_rows,C]");
    const std::int64_t element = static_cast<std::int64_t>(dtype_size(logits.dtype));
    const std::int32_t columns = logits.ne[1];
    require(columns > 0 && columns <= kTokenLogprobsMaxColumns,
            "token_logprobs: C must be in [1,64]");
    require(logits.ne[0] > 0 && logits.nb[0] == element && logits.nb[1] % element == 0 &&
                logits.nb[1] >= logits.ne[0] * element,
            "token_logprobs: logits need unit element stride and column stride >= physical_rows");
    require(rows.candidates == SamplerCandidates::Top20 ||
                rows.candidates == SamplerCandidates::Top64,
            "token_logprobs: candidates must be Top20 or Top64");
    if (rows.candidates == SamplerCandidates::Top64) {
        require(token_domain > 0 && token_domain <= kTokenLogprobsTop64MaxTokenDomain &&
                    token_domain <= logits.ne[0],
                "token_logprobs: top-64 token_domain must be in [1,min(physical_rows,262144)]");
    } else {
        require(valid_domain(token_domain) && token_domain <= logits.ne[0],
                "token_logprobs: token_domain must be in [1,min(physical_rows,417792)]");
    }
    require(rows.cols_per_row > 0 && columns % rows.cols_per_row == 0 &&
                columns / rows.cols_per_row <= kTokenLogprobsMaxRows,
            "token_logprobs: C must be cols_per_row times at most 8 rows");
    const std::int32_t row_count = columns / rows.cols_per_row;
    for (std::int32_t b = 0; b < row_count; ++b) {
        require(rows.top_n[b] >= 0 && rows.top_n[b] <= kTokenLogprobsMaxTop,
                "token_logprobs: top_n must be in [0,20]");
    }
    require((rows.sampler & ~rows.enabled) == 0u,
            "token_logprobs: sampler-mode rows must be scored rows");
    for (std::int32_t b = 0; b < row_count; ++b) {
        if (((rows.sampler >> b) & 1u) == 0u) { continue; }
        const TokenLogprobSampler& s = rows.sampling[b];
        require(std::isfinite(s.temperature) && std::isfinite(s.top_p) && std::isfinite(s.min_p),
                "token_logprobs: sampler parameters must be finite");
    }
    require(tokens.dtype == DType::I32 && tokens.data != nullptr && tokens.numel() == columns &&
                tokens.is_contiguous(),
            "token_logprobs: tokens must be contiguous I32 with C elements");
    const std::int32_t* counts = nullptr;
    if (row_counts != nullptr) {
        require(row_counts->dtype == DType::I32 && row_counts->data != nullptr &&
                    row_counts->numel() == row_count && row_counts->is_contiguous(),
                "token_logprobs: row_counts must be contiguous I32 with C/cols_per_row elements");
        counts = static_cast<const std::int32_t*>(row_counts->data);
    }
    require(out != nullptr, "token_logprobs: out must be non-null");

    TokenLogprobRows launch_rows = rows;
    launch_rows.enabled &= (1u << row_count) - 1u;
    launch_rows.sampler &= launch_rows.enabled;
    if (launch_rows.enabled == 0u) { return; }

    auto scratch_scope       = workspace.scope();
    const std::size_t bytes =
        token_logprobs_workspace_capacity_bytes(token_domain, columns, columns, rows.candidates);
    const DeviceSpan scratch = workspace.alloc_bytes(bytes);
    detail::token_logprobs_launch(logits, tokens, counts, token_domain, launch_rows, out, scratch,
                                  stream);
}

} // namespace ninfer::ops
