#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::muse_glimmer {

// Startup-fixed optional artifact regions. A region present in the artifact but disabled here is
// validated and never uploaded. The DFlash-2 assistant is the family's only drafter.
struct StartupFeatures {
    bool vision         = false;
    bool dynamic_vision = false;
    std::uint32_t vision_max_tokens = 8192;
    bool assistant      = false;
    // Proposals per DFlash-2 round, in [1, block - 1]; zero without the assistant.
    std::uint32_t assistant_draft_tokens = 0;

    bool operator==(const StartupFeatures&) const = default;
};

// One DFlash-2 block is the anchor plus fifteen mask positions.
inline constexpr std::uint32_t kMaximumAssistantDraftTokens = 15;

// Reads options whose Vision mode the Engine has already resolved.
[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    if (options.vision_mode == VisionMode::Auto) {
        throw std::logic_error("Muse Glimmer startup features need a resolved Vision mode");
    }
    if (options.vision_mode != VisionMode::Off && options.vision_max_tokens == 0) {
        throw std::invalid_argument("Muse Glimmer Vision needs a positive token budget");
    }
    const SpeculativeOptions& speculative = options.speculative;
    switch (speculative.backend) {
    case SpeculativeBackend::None:
        if (speculative.draft_tokens != 0) {
            throw std::invalid_argument("disabled speculative decoding requires draft_tokens=0");
        }
        break;
    case SpeculativeBackend::DFlash:
        if (speculative.draft_tokens == 0 ||
            speculative.draft_tokens > kMaximumAssistantDraftTokens) {
            throw std::invalid_argument("DFlash-2 draft window must be in [1,15]");
        }
        if (speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "the Muse Glimmer DFlash-2 assistant drafts with the full output head");
        }
        break;
    case SpeculativeBackend::Mtp:
    case SpeculativeBackend::DSpark:
        throw std::invalid_argument(
            "the Muse Glimmer family drafts only with its DFlash-2 assistant");
    }
    const bool assistant = speculative.backend == SpeculativeBackend::DFlash;
    return StartupFeatures{.vision                 = options.vision_mode != VisionMode::Off,
                           .dynamic_vision         = options.vision_mode == VisionMode::Dynamic,
                           .vision_max_tokens      = options.vision_max_tokens,
                           .assistant              = assistant,
                           .assistant_draft_tokens = assistant ? speculative.draft_tokens : 0U};
}

} // namespace ninfer::targets::muse_glimmer
