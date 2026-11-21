#pragma once

#include "ninfer/types.h"
#include "runtime/lora/slot_residency.h"

namespace ninfer::targets::qwen3_8 {

struct StartupFeatures {
    bool vision                    = false;
    std::uint32_t vision_max_tokens = 8192;
    SpeculativeBackend speculative = SpeculativeBackend::None;
    ProposalHead proposal_head     = ProposalHead::Full;
    // runtime::lora::StartupSlots: the resident slot count (zero emits no LoRA leaf) and the rank
    // the workspace is sized for.
    std::uint32_t lora_slots       = 0;
    std::uint32_t lora_sizing_rank = 0;

    bool operator==(const StartupFeatures&) const = default;

    [[nodiscard]] bool speculative_enabled() const noexcept {
        return speculative != SpeculativeBackend::None;
    }

    [[nodiscard]] bool mtp() const noexcept { return speculative == SpeculativeBackend::Mtp; }

    [[nodiscard]] bool dflash() const noexcept { return speculative == SpeculativeBackend::DFlash; }

    [[nodiscard]] bool optimized_proposal() const noexcept {
        return speculative_enabled() && proposal_head == ProposalHead::Optimized;
    }

    [[nodiscard]] bool lora() const noexcept { return lora_slots > 0; }
};

[[nodiscard]] inline StartupFeatures startup_features(const EngineOptions& options) noexcept {
    const runtime::lora::StartupSlots lora = runtime::lora::startup_slots(options.lora);
    return StartupFeatures{
        .vision            = options.enable_vision,
        .vision_max_tokens = options.vision_max_tokens > 0 ? options.vision_max_tokens : 8192,
        .speculative       = options.speculative.backend,
        .proposal_head     = options.speculative.proposal_head,
        .lora_slots        = lora.slots,
        .lora_sizing_rank  = lora.sizing_rank,
    };
}

} // namespace ninfer::targets::qwen3_8
