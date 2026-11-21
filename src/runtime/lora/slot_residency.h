#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::runtime::lora {

class Bank;

// The startup-fixed LoRA facts a family freezes into its workspace layout and schedule.
struct StartupSlots {
    // Resident slots. Zero means the LoRA leaves are never emitted, so the captured graph is
    // topologically identical to an engine built without adapter support. The pool an engine can
    // select from is unbounded and does not appear here: it changes which bytes a slot holds,
    // never the schedule.
    std::uint32_t slots = 0;
    // Rank the workspace is sized for. The layout is frozen before any adapter artifact is read,
    // so it is sized for the largest registered rank; the bank's actual rank lives on the model
    // view and is what the Op executes.
    std::uint32_t sizing_rank = 0;
};

// The layout is frozen before the pool is scanned, so the slot count is the requested one rather
// than the one the bank settles on after clamping to the pool size. A slot the pool cannot fill
// costs transient scratch, not device residency.
[[nodiscard]] StartupSlots startup_slots(const LoraOptions& options) noexcept;

// One device slot of the bank: the pool index staged into it (-1 when never staged), and whether
// a lane executing against it pins it against a swap.
struct SlotState {
    std::int32_t adapter = -1;
    bool pinned          = false;
};

// Which pool adapter occupies each bank slot, and the LRU policy that swaps them. The family
// supplies the lane facts through two callbacks: whether a lane that is prefilling, decoding or
// deciding executes against an adapter (which pins its slot), and the displacement of every lane
// still associated with an evicted adapter.
class SlotResidency {
public:
    // Reports whether some lane executes against `adapter` right now.
    using Generating = std::function<bool(std::int32_t adapter)>;
    // Releases retained lanes holding `adapter` and clears idle lanes' association with it.
    using Displace = std::function<void(std::int32_t adapter)>;

    SlotResidency() = default;
    // Every slot starts empty; the bank starts zeroed, so a replay before the first stage reads
    // an exact no-op.
    explicit SlotResidency(std::uint32_t slots);

    // The slot `adapter` occupies; -1 for the base weights, which the kernels read as "leave this
    // column alone". A live sequence whose adapter is not resident is a scheduling fault, not a
    // recoverable condition, because admission is the only place residency is decided.
    [[nodiscard]] std::int32_t slot_of(std::int32_t adapter) const;

    // Makes a pool adapter resident, staging it over an empty slot or else the least recently
    // used slot no generating lane depends on. Returns false, changing nothing, when every slot
    // is pinned. The base weights (-1) are always resident. File access and host assembly happen
    // before any lane is displaced; the commit is then only the device upload.
    [[nodiscard]] bool ensure_resident(std::int32_t adapter, Bank& bank, DeviceContext& device,
                                       const Generating& generating, const Displace& displace);

    [[nodiscard]] std::vector<SlotState> states(const Generating& generating) const;

    [[nodiscard]] std::uint64_t stage_count() const noexcept { return stage_count_; }

    // Execution-thread time of the stages counted above, from preparing the slab through the
    // displacement of lanes to the completed upload.
    [[nodiscard]] double stage_seconds() const noexcept { return stage_seconds_; }

private:
    [[nodiscard]] bool pinned(std::size_t slot, const Generating& generating) const;

    // Pool index resident in each slot, or -1 when the slot has never been staged. Parallel LRU
    // stamps; the clock advances on every resolution, not only on a stage, so a repeatedly
    // selected adapter keeps its slot.
    std::vector<std::int32_t> occupants_;
    std::vector<std::uint64_t> used_;
    std::uint64_t clock_       = 0;
    std::uint64_t stage_count_ = 0;
    double stage_seconds_      = 0.0;
};

} // namespace ninfer::runtime::lora
