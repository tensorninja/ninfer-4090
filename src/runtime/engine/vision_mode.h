#pragma once

#include "ninfer/types.h"

#include <string_view>

namespace ninfer::runtime {

// The Vision mode the Engine runs and why it was chosen. The reason ends up in LoadSummary.
struct VisionModeResolution {
    VisionMode mode = VisionMode::Off;
    std::string_view reason;
};

// An unspecified mode that passed the static checks below runs dynamic only when its lease fits
// the planned KV pool; otherwise the encoder stays resident.
inline constexpr VisionModeResolution kVisionLeaseFits{VisionMode::Dynamic,
                                                       "the dynamic Vision lease fits the KV pool"};
inline constexpr VisionModeResolution kVisionLeaseDoesNotFit{
    VisionMode::On, "the dynamic Vision lease does not fit the KV pool"};

// Resolves EngineOptions::vision_mode from what is known before planning. An explicit mode passes
// through unchanged, and the planner or binder rejects a combination it cannot serve. Auto is off
// for text-only DFlash, packages without dynamic Vision and artifacts without Vision weights.
// Otherwise the caller confirms kVisionLeaseFits against the planned KV pool.
[[nodiscard]] constexpr VisionModeResolution
resolve_vision_mode(VisionMode requested, SpeculativeBackend speculative,
                    bool package_supports_dynamic_vision, bool supports_dflash_vision,
                    bool artifact_has_vision) noexcept {
    if (requested != VisionMode::Auto) { return {requested, "requested"}; }
    if (speculative == SpeculativeBackend::DFlash && !supports_dflash_vision) {
        return {VisionMode::Off, "DFlash is text-only"};
    }
    if (!package_supports_dynamic_vision) {
        return {VisionMode::Off, "this model has no dynamic Vision"};
    }
    if (!artifact_has_vision) { return {VisionMode::Off, "the artifact has no Vision weights"}; }
    return kVisionLeaseFits;
}

} // namespace ninfer::runtime
