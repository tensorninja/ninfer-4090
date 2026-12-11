#pragma once

#include "ninfer/ops/token_logprobs.h"

namespace ninfer::ops::detail {

// Validated inputs from the wrapper; `workspace` holds the layout for logits.ne[1] columns.
void token_logprobs_launch(const Tensor& logits, const Tensor& tokens,
                           const std::int32_t* row_counts, std::int32_t token_domain,
                           const TokenLogprobRows& rows, LogprobRecord* out, DeviceSpan workspace,
                           cudaStream_t stream);

} // namespace ninfer::ops::detail
