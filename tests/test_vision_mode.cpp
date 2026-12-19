#include "runtime/engine/vision_mode.h"

namespace {

using ninfer::SpeculativeBackend;
using ninfer::VisionMode;
using ninfer::runtime::resolve_vision_mode;

constexpr VisionMode mode(VisionMode requested, SpeculativeBackend speculative, bool package,
                          bool artifact, bool multimodal_dflash = false) {
    return resolve_vision_mode(requested, speculative, package, multimodal_dflash, artifact).mode;
}

// Unspecified: a tentative dynamic unless text-only DFlash, the package, or the artifact rules
// Vision out. The registry confirms the tentative mode against the KV pool and falls back to
// kVisionLeaseDoesNotFit.
static_assert(mode(VisionMode::Auto, SpeculativeBackend::Mtp, true, true) == VisionMode::Dynamic);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::None, true, true) == VisionMode::Dynamic);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::DSpark, true, true) ==
              VisionMode::Dynamic);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::DFlash, true, true) == VisionMode::Off);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::None, false, true) == VisionMode::Off);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::None, true, false) == VisionMode::Off);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::DFlash, true, true, true) ==
              VisionMode::Dynamic);
static_assert(mode(VisionMode::Auto, SpeculativeBackend::DFlash, true, false, true) ==
              VisionMode::Off);
static_assert(ninfer::runtime::kVisionLeaseDoesNotFit.mode == VisionMode::On);

// Explicit: honored exactly, so the planner or binder rejects a conflict.
static_assert(mode(VisionMode::Dynamic, SpeculativeBackend::DFlash, true, true) ==
              VisionMode::Dynamic);
static_assert(mode(VisionMode::Dynamic, SpeculativeBackend::None, false, true) ==
              VisionMode::Dynamic);
static_assert(mode(VisionMode::On, SpeculativeBackend::None, true, false) == VisionMode::On);
static_assert(mode(VisionMode::Off, SpeculativeBackend::Mtp, true, true) == VisionMode::Off);

} // namespace

int main() { return 0; }
