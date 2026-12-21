#pragma once

#include "ninfer/ops/token_logprob_record.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::runtime {

using ::ninfer::FinishReason;
using ::ninfer::KvCapacityMode;
using ::ninfer::KvCapacityPolicy;
using ::ninfer::LogprobMode;
using ::ninfer::OutputChannel;
using ::ninfer::ResolvedSamplingParameters;
using ::ninfer::StopPolicy;
using ::ninfer::StopString;
using ::ninfer::TokenId;

// A scored request's ranked alternatives per token and the meaning of its scores.
struct LogprobScoring {
    std::uint32_t top = 0;
    LogprobMode mode  = LogprobMode::Model;
};

// Engine has already selected the registered model/mode preset, applied every explicit override,
// and validated these values before constructing the runtime request.
struct ResolvedExecutionOptions {
    ResolvedSamplingParameters sampling;
    std::uint32_t requested_output_tokens = 0;
    // Resident LoRA bank index, or -1 for the base weights. Engine has already rejected an
    // unregistered name, so this value is always admissible.
    std::int32_t adapter    = -1;
    bool allow_prefix_reuse = true;
    // How every generated token is scored when the request asked for token log probabilities;
    // nullopt scores nothing. Engine admits it only for a package that supports logprobs, and
    // sampler mode only without penalties.
    std::optional<LogprobScoring> logprobs;
    bool return_token_ids = false;
    // Request-owned output, filled by the Program before the executor publishes the result.
    std::shared_ptr<RouteTrace> routes;
};

// What a request on the decision route reads out at its branches: System One option
// probabilities through a decision adapter's pointer head, or one vector per branch through an
// embedding adapter's embedding head.
enum class BranchReadout : std::uint8_t {
    Decision,
    Embedding,
};

// The execution options of a request on the decision route. `adapter` is the pool index of an
// adapter of the readout's kind; Engine has already rejected every other selection. An embedding
// never reuses or retains state.
struct ResolvedDecisionOptions {
    std::int32_t adapter    = -1;
    bool allow_prefix_reuse = true;
    BranchReadout readout   = BranchReadout::Decision;
    // Embedding readout: the leading head rows each branch hands back, in [1, embedding_dim].
    std::uint32_t embedding_dimensions = 0;
};

struct ResolvedRequestOptions {
    ResolvedExecutionOptions execution;
    // Untrusted scheduler/cache alias. Targets must still verify exact prepared-prefix identity.
    std::optional<std::string> routing_hint;
    StopPolicy stop;
    OutputOptions output;
};

struct OutputDecision {
    std::uint32_t accepted_tokens = 0;
    FinishReason finish_reason    = FinishReason::None;

    [[nodiscard]] bool finished() const noexcept { return finish_reason != FinishReason::None; }
};

// Complete request-lifetime ownership in the three independently exhausted admission domains.
// Values are already rounded to the physical allocation granularity by the target.
struct AdmissionResources {
    std::uint32_t active_lanes     = 0;
    std::uint32_t main_kv_pages    = 0;
    std::uint32_t backend_kv_pages = 0;
};

// Paged-KV pages held by one lane, or required by one reservation. The engine reasons about
// restore feasibility in these units so it can pick a target lane before disturbing anything.
struct KvPageFootprint {
    std::uint32_t text_pages    = 0;
    std::uint32_t backend_pages = 0;
};

struct RequestPlanSummary {
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t reusable_prompt_tokens  = 0;
    std::uint32_t requested_output_tokens = 0;
    std::uint32_t effective_output_tokens = 0;
    FinishReason effective_limit_reason   = FinishReason::None;
    std::size_t transient_bytes           = 0;
    std::size_t transient_alignment       = 1;
    std::uint32_t kv_tail_pages           = 0;
    AdmissionResources admission;
    std::uint64_t service_work_quanta = 0;
};

struct BeginSummary {
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::FullReset;
};

// `logprobs` scores `tokens` element for element (ops::token_logprobs over the head logits that
// licensed each token). It is empty when no row of the round asked for log probabilities;
// otherwise only the records of the rows that asked hold values, and the others are stale.
struct GeneratedRound {
    std::span<const TokenId> tokens;
    std::span<const ops::LogprobRecord> logprobs;
};

struct BatchedGeneratedRound {
    std::span<const TokenId> tokens;
    std::span<const std::int32_t> row_counts;
    std::uint32_t row_stride = 1;
    std::span<const ops::LogprobRecord> logprobs;
};

struct PrefillStepResult {
    BeginSummary summary;
    GeneratedRound round;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool host_input_consumed              = false;
    bool holding_kv_tail                  = false;
    // The remaining prefill chunks will not read the shared request transient again.
    bool release_transient = false;
};

struct RoundBudget {
    std::uint32_t generated_tokens_remaining = 0;
};

// When a Program captures its decode CUDA Graphs. Eager captures, instantiates and uploads every
// one at construction (startup). Deferred (resume after suspend) reserves each one's planned
// device allowance at construction and captures it on its first round, or one at a time while
// the executor is idle, so the fully captured set of Eager is reached in steady state. A deferred
// capture that fails leaves its profile to eager rounds until the next construction.
enum class GraphCapture : std::uint8_t { Eager, Deferred };

// Target-produced affine reservation curve for one Main KV physical-capacity axis. The byte
// values come from complete target physical layout plans, not from a model geometry formula in
// the common runtime.
struct SequenceCapacityCurve {
    std::uint32_t main_page_tokens                   = 0;
    std::uint32_t minimum_main_page_groups           = 0;
    std::uint32_t maximum_main_page_groups           = 0;
    std::size_t minimum_device_reservation_bytes     = 0;
    std::size_t bytes_per_additional_main_page_group = 0;

    // Growth first consumes padding in the minimum persistent allocation, then buys
    // whole physical granules. Other startup allocations do not grow with page count.
    std::size_t allocation_granularity = 1;
    std::size_t minimum_padding_bytes  = 0;

    [[nodiscard]] std::size_t reservation_bytes(std::uint32_t main_page_groups) const;
    [[nodiscard]] std::uint32_t resolved_tokens(std::uint32_t main_page_groups) const;
};

struct KvCapacityResolution {
    KvCapacityMode mode                              = KvCapacityMode::Explicit;
    std::uint32_t main_page_groups                   = 0;
    std::uint32_t maximum_main_page_groups           = 0;
    std::uint32_t resolved_tokens                    = 0;
    std::size_t minimum_runtime_reservation_bytes    = 0;
    std::size_t bytes_per_additional_main_page_group = 0;
    std::size_t runtime_reservation_bytes            = 0;
    std::size_t available_after_weights_bytes        = 0;
    std::size_t available_after_startup_bytes        = 0;
    std::size_t automatic_headroom_bytes             = 0;
    std::size_t planned_slack_bytes                  = 0;
};

// One retained lane's complete session image (host bytes) for save/restore persistence. The
// byte layout is a target-private format; callers treat it as opaque and durable only across
// processes serving the identical model and KV configuration.
struct RetainedSessionSnapshot {
    std::vector<std::uint8_t> bytes;
    std::uint32_t tokens = 0;
    std::string session_digest;
};

} // namespace ninfer::runtime
