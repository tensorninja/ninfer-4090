#include "runtime/lora/slot_residency.h"

#include "runtime/lora/bank.h"

#include <chrono>
#include <stdexcept>

namespace ninfer::runtime::lora {

SlotResidency::SlotResidency(std::uint32_t slots) : occupants_(slots, -1), used_(slots, 0) {}

std::int32_t SlotResidency::slot_of(std::int32_t adapter) const {
    if (adapter < 0) { return -1; }
    for (std::size_t slot = 0; slot < occupants_.size(); ++slot) {
        if (occupants_[slot] == adapter) { return static_cast<std::int32_t>(slot); }
    }
    throw std::logic_error("a running sequence selects a LoRA adapter that is not resident");
}

bool SlotResidency::pinned(std::size_t slot, const Generating& generating) const {
    const std::int32_t occupant = occupants_[slot];
    // A generating lane is executing against this slot's bytes right now. A merely retained lane
    // is an L1 optimization the caller can spend; it is soft, not pinned.
    return occupant >= 0 && generating(occupant);
}

bool SlotResidency::ensure_resident(std::int32_t adapter, Bank& bank, DeviceContext& device,
                                    const Generating& generating, const Displace& displace,
                                    Replacement* replacement) {
    if (adapter < 0) { return true; }
    if (occupants_.empty() || static_cast<std::size_t>(adapter) >= bank.pool().size()) {
        throw std::invalid_argument("selected LoRA adapter is outside the pool");
    }
    ++clock_;
    std::size_t victim = occupants_.size();
    for (std::size_t slot = 0; slot < occupants_.size(); ++slot) {
        if (occupants_[slot] == adapter) {
            if (replacement) {
                if (pinned(slot, generating)) { return false; }
                victim = slot;
                break;
            }
            used_[slot] = clock_;
            return true;
        }
    }

    // An empty slot first, then the least recently used slot no generating lane depends on. A
    // pinned slot is never a candidate: its occupant's state would become uninterpretable the
    // moment the bytes changed.
    if (victim == occupants_.size()) {
        for (std::size_t slot = 0; slot < occupants_.size(); ++slot) {
            if (occupants_[slot] < 0) {
                victim = slot;
                break;
            }
            if (pinned(slot, generating)) { continue; }
            if (victim == occupants_.size() || used_[slot] < used_[victim]) { victim = slot; }
        }
    }
    if (victim == occupants_.size()) { return false; }

    // File open, identity verification and host assembly can fail for ordinary input reasons.
    // Complete them before displacing retained state; commit below is then only one upload.
    const auto stage_started = std::chrono::steady_clock::now();
    if (!replacement) { bank.prepare(static_cast<std::size_t>(adapter)); }
    const std::int32_t evicted = occupants_[victim];
    if (evicted >= 0) { displace(evicted); }
    // Committed before the slot is recorded, so a failed upload leaves the slot unavailable rather
    // than claiming it holds bytes that did not arrive.
    occupants_[victim] = -1;
    if (replacement) {
        bank.replace(static_cast<std::uint32_t>(victim), static_cast<std::size_t>(adapter),
                     *replacement, device);
    } else {
        bank.commit(static_cast<std::uint32_t>(victim), device);
    }
    occupants_[victim] = adapter;
    used_[victim]      = clock_;
    ++stage_count_;
    stage_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started).count();
    return true;
}

void SlotResidency::forget(std::int32_t adapter) noexcept {
    for (std::size_t slot = 0; slot < occupants_.size(); ++slot) {
        if (occupants_[slot] == adapter) {
            occupants_[slot] = -1;
            used_[slot]      = 0;
        }
    }
}

std::vector<SlotState> SlotResidency::states(const Generating& generating) const {
    std::vector<SlotState> out;
    out.reserve(occupants_.size());
    for (std::size_t slot = 0; slot < occupants_.size(); ++slot) {
        out.push_back(SlotState{.adapter = occupants_[slot], .pinned = pinned(slot, generating)});
    }
    return out;
}

} // namespace ninfer::runtime::lora
