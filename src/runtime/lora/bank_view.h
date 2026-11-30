#pragma once

#include "core/tensor.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ninfer::runtime::lora {

class Bank;

using Fingerprint = std::array<std::uint8_t, 32>;

// One registered low-rank correction site, banked over every resident slot.
//
// `a` holds slot 0's [rank, K] factor and `b` its [N, rank] factor; slot s is s strides further,
// so a slot index selects a plane by a fixed byte stride. A per-expert site carries one factor
// pair per expert, [experts, rank, K] and [experts, N, rank], so its tensors gain a trailing
// experts extent. The alpha/r scale is folded into `b` at conversion, so no runtime scale exists.
// A site whose `a` is null is outside the bank profile - no pool adapter trained it - and is never
// scheduled. A site inside the profile that the slot's current occupant did not train holds
// zeros, which contribute nothing.
struct SiteWeights {
    Tensor a;
    Tensor b;
    std::size_t a_adapter_stride = 0;
    std::size_t b_adapter_stride = 0;
    // The site's inventory group in the package's site table: an occupant trained this site
    // exactly when its inventory holds the group.
    std::uint32_t group = 0;

    [[nodiscard]] bool present() const noexcept { return a.data != nullptr; }
};

// Everything a package execution leaf needs to correct one site whose input it owns privately.
// The family passes this only when the bank is resident and the site was trained. `stored_rank`
// is the bank rank; `rank` is the leading rank the call evaluates, which is lower when every
// selected adapter trained at a lower rank (see ops::LoraGroup).
struct Application {
    const SiteWeights* site     = nullptr;
    const Tensor* adapter_index = nullptr;
    std::int32_t rank           = 0;
    std::int32_t stored_rank    = 0;
    std::int32_t slot_count     = 0;

    [[nodiscard]] bool active() const noexcept {
        return site != nullptr && site->present() && adapter_index != nullptr;
    }
};

// The pointer head planes of one slot.
struct DecisionHeadPlanes {
    Tensor query_weight;
    Tensor query_bias;
    Tensor key_weight;
    Tensor key_bias;
};

// The decision pointer head of every resident slot: BF16 [hidden, pointer_dim] weights (pointer_dim
// rows of hidden) and [pointer_dim] biases of the query and key projections. The planes are slot
// 0's; slot s is `slot_stride` bytes further. Absent unless the pool holds a decision adapter. A
// slot whose occupant is generative holds zeros here that no decision reads.
struct DecisionHeadWeights {
    Tensor query_weight;
    Tensor query_bias;
    Tensor key_weight;
    Tensor key_bias;
    std::size_t slot_stride = 0;

    [[nodiscard]] bool present() const noexcept { return query_weight.data != nullptr; }

    // Throws std::logic_error when the head is absent or `slot` is outside `slots`.
    [[nodiscard]] DecisionHeadPlanes slot(std::int32_t slot, std::uint32_t slots) const;
};

// The embedding head planes of one slot at its occupant's D: BF16 [hidden, dim] weight (dim rows of
// hidden) and [dim] bias.
struct EmbeddingHeadPlanes {
    Tensor weight;
    Tensor bias;
};

// The embedding head of every resident slot at the pool's largest D: BF16 [hidden, max_dim]
// weights and [max_dim] biases, slot 0's, with slot s `slot_stride` bytes further. Absent unless
// the pool holds an embedding adapter. An adapter of smaller D fills the leading rows.
struct EmbeddingHeadWeights {
    Tensor weight;
    Tensor bias;
    std::size_t slot_stride = 0;

    [[nodiscard]] bool present() const noexcept { return weight.data != nullptr; }

    [[nodiscard]] std::int32_t max_dim() const noexcept {
        return present() ? static_cast<std::int32_t>(weight.ne[1]) : 0;
    }

    // Throws std::logic_error when the head is absent, `slot` is outside `slots` or `dim` is
    // outside [1, max_dim()].
    [[nodiscard]] EmbeddingHeadPlanes slot(std::int32_t slot, std::uint32_t slots,
                                           std::int32_t dim) const;
};

// A startup-fixed bank of resident slots drawn from an unbounded adapter pool. The rank, the
// site geometry and the per-site slot stride are frozen here and enter the captured graph as
// constants; which slot a row selects is a device-resident value the graph re-reads on every
// replay. Restaging a slot therefore changes only its bytes, never the capture. A family view
// derives from this and adds its own site arrays.
struct BankView {
    // Device-resident slots, and the pool they are drawn from. A request names a pool adapter;
    // the engine owns which slot currently holds it.
    std::uint32_t slots     = 0;
    std::uint32_t pool_size = 0;
    std::int32_t rank       = 0;
    // The pool and staging mechanism the family's residency policy drives. Held by pointer so a
    // `const ModelView&` still reaches a mutable bank: which adapter occupies a slot changes
    // while the model itself does not.
    Bank* bank = nullptr;
    // Content fingerprint of every pool adapter, in pool order. This is an adapter's identity in
    // every persisted or cached form. A pool position is a load-order detail and a slot is a
    // residency detail; neither survives a restart or a swap, so neither may key state that
    // outlives the request that produced it.
    std::vector<Fingerprint> fingerprints;
    // Kind of every pool adapter, in pool order, and for a decision adapter the calibrated
    // temperature its pointer logits are divided by (1 for a generative adapter).
    std::vector<LoraAdapterKind> kinds;
    std::vector<float> decision_temperatures;
    // For an embedding adapter its head's D, else zero; in pool order.
    std::vector<std::int32_t> embedding_dims;
    // Device bytes committed for the whole bank. The bank is its own arena outside the weights
    // arena, so this is the only route by which the family's memory summary can account for it
    // instead of leaving it as unexplained missing free memory.
    std::uint64_t device_bytes = 0;
    DecisionHeadWeights decision_head;
    EmbeddingHeadWeights embedding_head;
};

// Stable cache scope for a pool adapter: "base" for -1, else the adapter's content fingerprint as
// lowercase hex. Continuation state produced under one adapter is invalid under any other.
// Throws std::invalid_argument for an index outside `fingerprints`.
[[nodiscard]] std::string adapter_scope(std::span<const Fingerprint> fingerprints,
                                        std::int32_t adapter);

} // namespace ninfer::runtime::lora
