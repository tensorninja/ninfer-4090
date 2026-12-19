#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

// Counter-based RNG subkey. Distinct purposes keep draws at the same logical position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    // A drafter's own proposal draw (DSpark), at the proposed token's logical position.
    kSamplePurposeSpeculativeDraft = 5,
};

// Candidate bound K_max of a sampling route: the most ranked candidates a stochastic row keeps,
// and therefore the ceiling of top_k. It is a host-selected route profile fixed by the caller's
// model contract, not a per-row parameter. Top64 serves checkpoints whose generation config
// samples with top_k = 64 (Muse Glimmer); every other registered package samples on Top20.
enum class SamplerCandidates : std::int32_t {
    Top20 = 20,
    Top64 = 64,
};

// Device-resident sampling parameters. token_counts is an optional device I32
// [token_domain] occurrence-count array used by both penalties.
struct SamplingConfig {
    float temperature          = 0.0f; // <= 0 => greedy argmax (bit-identical to argmax())
    std::int32_t top_k         = 0;    // clamped to K_max: top_k <= 0 or top_k > K_max => K_max
    float top_p                = 1.0f; // >= 1 => disabled
    float min_p                = 0.0f; // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr; // device [token_domain] i32, or null
};

// Caller-owned transient capacity for every parallel sampling-lane count in the inclusive
// interval. For sample(), one lane is one batch row; speculative acceptance uses the same
// workspace substrate for its verification columns. token_domain is the fixed route profile.
// Invalid profiles or intervals throw; a legal single-block route returns zero.
[[nodiscard]] std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain,
                                                            std::int32_t min_lanes,
                                                            std::int32_t max_lanes);

/**
 * Produces one token id per independent request row. `logits` is contiguous BF16 or FP32
 * [physical_rows,B] (float(.) below is the exact FP32 value of the stored element), `out` and
 * `logical_positions` are contiguous I32 [B], and only vocabulary rows v in [0,token_domain)
 * participate; rows [token_domain,physical_rows) are padding and are never read. `configs` is a device-resident contiguous
 * SamplingConfig[B] array. Greedy and stochastic rows may coexist in one invocation.
 *
 * For row b with configs[b].temperature<=0:
 *
 *   out[b] = min argmax_v float(logits[v,b]).
 *
 * Penalties, filters, RNG, and token_counts updates are skipped for that row. With positive
 * temperature, let c_v=configs[b].token_counts[v] (or zero when the pointer is null):
 *
 *   adjusted_v = float(logits[v,b])
 *                - configs[b].presence_penalty * (c_v > 0)
 *                - configs[b].frequency_penalty * c_v.
 *
 * Candidates are sorted by adjusted_v descending with lower token id breaking ties. Per-row top_k
 * in [1,19] keeps that many candidates; top_k<=0 or top_k>=20 keeps min(20,token_domain).
 * Candidate weights are exp(adjusted_v/temperature-max). min_p removes the suffix below
 * min_p*max_weight; top_p keeps the shortest remaining prefix whose cumulative weight reaches
 * top_p times the pre-truncation candidate weight. At least the best candidate remains, the
 * support is renormalized, and one id is drawn for that row.
 *
 * Row b uses counter-based RNG key
 * (configs[b].seed,logical_positions[b],purpose), without mutable RNG state or dependence on the
 * compact row index. In the positive-temperature branch the selected token atomically increments
 * configs[b].token_counts when it is non-null. Non-null token-count arrays belonging to distinct
 * active requests must not alias. `out` must not overlap logits, configs, logical_positions, or any
 * token-count array. The Op writes all of out, uses caller-owned transient storage reported by
 * sampling_workspace_capacity_bytes(), and has no other persistent-state side effect.
 */
void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            const SamplingConfig* configs, const Tensor& logical_positions, std::int32_t purpose,
            WorkspaceArena& workspace, cudaStream_t stream);

// Transient capacity of the sample() overload below for the given candidate bound. Top20 equals
// the three-argument form. Top64 requires token_domain <= kSamplerTop64MaxTokenDomain.
[[nodiscard]] std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain,
                                                            std::int32_t min_lanes,
                                                            std::int32_t max_lanes,
                                                            SamplerCandidates candidates);

// Largest token domain of the Top64 route (its final merge holds every tile candidate).
inline constexpr std::int32_t kSamplerTop64MaxTokenDomain = 262144;

/**
 * sample() with candidate bound K_max = `candidates`. The formula is the one above with every 20
 * replaced by K_max: top_k in [1,K_max-1] keeps that many candidates, and top_k <= 0 or
 * top_k >= K_max keeps min(K_max,token_domain). Greedy rows, penalties, the min_p/top_p cuts,
 * the RNG key and the inverse-CDF draw are unchanged. Top20 is exactly the overload above (same
 * route, same bits). Top64 is a separate tile-sort route over at most kSamplerTop64MaxTokenDomain
 * tokens and any positive B; its workspace is sampling_workspace_capacity_bytes(..., Top64).
 */
void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            SamplerCandidates candidates, const SamplingConfig* configs,
            const Tensor& logical_positions, std::int32_t purpose, WorkspaceArena& workspace,
            cudaStream_t stream);

} // namespace ninfer::ops
