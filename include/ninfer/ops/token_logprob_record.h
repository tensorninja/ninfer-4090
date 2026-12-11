#pragma once

#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kTokenLogprobsMaxTop = 20;

// One scored column of token_logprobs (token_logprobs.h). Plain data with 4-byte members only,
// so a LogprobRecord[C] array moves to host memory in a single copy.
struct LogprobRecord {
    float lp;                                  // log probability of the committed token
    float lse;                                 // logsumexp over the token domain
    std::int32_t top_id[kTokenLogprobsMaxTop]; // ranked alternatives, -1 past the row's top_n
    float top_lp[kTokenLogprobsMaxTop];        // their log probabilities, -inf past top_n
};
static_assert(sizeof(LogprobRecord) == 168);

} // namespace ninfer::ops
