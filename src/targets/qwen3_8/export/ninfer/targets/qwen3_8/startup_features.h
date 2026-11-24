#pragma once

#include "ninfer/types.h"

#include <stdexcept>

namespace ninfer::targets::qwen3_8 {

struct StartupFeatures {
    bool dynamic_vision             = false;
    bool vision                    = false;
    std::uint32_t vision_max_tokens = 8192;
    SpeculativeBackend speculative = SpeculativeBackend::None;
    ProposalHead proposal_head      = ProposalHead::Full;

    bool operator==(const StartupFeatures&) const = default;

    [[nodiscard]] bool speculative_enabled() const noexcept {
        return speculative != SpeculativeBackend::None;
    }

    [[nodiscard]] bool mtp() const noexcept { return speculative == SpeculativeBackend::Mtp; }

    [[nodiscard]] bool dflash() const noexcept { return speculative == SpeculativeBackend::DFlash; }

    [[nodiscard]] bool optimized_proposal() const noexcept {
        return speculative_enabled() && proposal_head == ProposalHead::Optimized;
    }
};

// Reads options whose Vision mode the Engine has already resolved.
[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) {
    if (options.vision_mode == VisionMode::Auto) {
        throw std::logic_error("Qwen3.8 startup features need a resolved Vision mode");
    }
    return StartupFeatures{
        .dynamic_vision    = options.vision_mode == VisionMode::Dynamic,
        .vision            = (options.vision_mode != ninfer::VisionMode::Off),
        .vision_max_tokens = options.vision_max_tokens > 0 ? options.vision_max_tokens : 8192,
        .speculative       = options.speculative.backend,
        .proposal_head     = options.speculative.proposal_head,
    };
}

} // namespace ninfer::targets::qwen3_8
