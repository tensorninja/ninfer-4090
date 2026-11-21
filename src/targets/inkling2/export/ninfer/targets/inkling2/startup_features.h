#pragma once

#include "ninfer/types.h"

#include <stdexcept>

namespace ninfer::targets::inkling2 {

// Startup-fixed optional regions. A disabled region is still validated in the artifact but never
// uploaded. DSpark has no public backend selector yet; it joins `SpeculativeBackend` with the
// drafter's Program round.
struct StartupFeatures {
    bool vision = false;
    bool dspark = false;
    std::uint32_t vision_max_tokens = 8192;

    bool operator==(const StartupFeatures&) const = default;
};

[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::None) {
        throw std::invalid_argument(
            "the Inkling2 family has no MTP or DFlash drafter; its DSpark drafter is not "
            "selectable yet");
    }
    if (options.enable_vision && options.vision_max_tokens == 0) {
        throw std::invalid_argument("Inkling2 vision_max_tokens must be positive");
    }
    return StartupFeatures{.vision            = options.enable_vision,
                           .dspark            = false,
                           .vision_max_tokens = options.vision_max_tokens};
}

} // namespace ninfer::targets::inkling2
