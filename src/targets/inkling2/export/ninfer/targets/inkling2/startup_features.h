#pragma once

#include "ninfer/types.h"

#include <stdexcept>

namespace ninfer::targets::inkling2 {

// Startup-fixed optional regions. A disabled region is still validated in the artifact but never
// uploaded. DSpark is the family's only drafter and is selected by `SpeculativeBackend::DSpark`.
struct StartupFeatures {
    bool dynamic_vision = false;
    bool vision = false;
    bool dspark = false;
    // Proposals per DSpark round, K in [1,7]; the verify span is K+1 columns. Zero without DSpark.
    std::uint32_t dspark_draft_tokens = 0;
    std::uint32_t vision_max_tokens   = 8192;

    bool operator==(const StartupFeatures&) const = default;
};

inline constexpr std::uint32_t kMaximumDSparkDraftTokens = 7;

// Reads options whose Vision mode the Engine has already resolved.
[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    if (options.vision_mode == VisionMode::Auto) {
        throw std::logic_error("Inkling2 startup features need a resolved Vision mode");
    }
    const SpeculativeOptions& speculative = options.speculative;
    switch (speculative.backend) {
    case SpeculativeBackend::None:
        if (speculative.draft_tokens != 0 || speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::DSpark:
        if (speculative.draft_tokens == 0 || speculative.draft_tokens > kMaximumDSparkDraftTokens) {
            throw std::invalid_argument("DSpark draft window must be in [1,7]");
        }
        if (speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("DSpark has no optimized proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
    case SpeculativeBackend::DFlash:
        throw std::invalid_argument("the Inkling2 family has no MTP or DFlash drafter");
    }
    if ((options.vision_mode != ninfer::VisionMode::Off) && options.vision_max_tokens == 0) {
        throw std::invalid_argument("Inkling2 vision_max_tokens must be positive");
    }
    const bool dspark = speculative.backend == SpeculativeBackend::DSpark;
    return StartupFeatures{.dynamic_vision      = options.vision_mode == VisionMode::Dynamic,
                           .vision              = (options.vision_mode != ninfer::VisionMode::Off),
                           .dspark              = dspark,
                           .dspark_draft_tokens = dspark ? speculative.draft_tokens : 0U,
                           .vision_max_tokens   = options.vision_max_tokens};
}

} // namespace ninfer::targets::inkling2
