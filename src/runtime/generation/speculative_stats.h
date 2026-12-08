#pragma once

#include <ninfer/types.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime {

// One request's speculative statistics. Every speculative backend counts the same way: a round
// that offered no draft is a fallback step, and a drafted round adds its offered drafts, the
// accepted prefix, and one hit for each accepted position.
[[nodiscard]] inline SpeculativeStats initial_speculative_stats(SpeculativeBackend backend,
                                                                std::uint32_t draft_window) {
    if (backend == SpeculativeBackend::None) { return {}; }
    return SpeculativeStats{.backend               = backend,
                            .enabled               = true,
                            .draft_window          = draft_window,
                            .accepted_per_position = std::vector<std::uint64_t>(draft_window, 0)};
}

inline void record_speculative_round(SpeculativeStats& stats, std::uint32_t drafted,
                                     std::uint32_t accepted) {
    if (drafted == 0) {
        stats.fallback_steps += 1;
        return;
    }
    if (accepted > drafted || drafted > stats.accepted_per_position.size()) {
        throw std::logic_error("speculative round exceeds its draft window");
    }
    stats.rounds += 1;
    stats.drafted_tokens += drafted;
    stats.accepted_tokens += accepted;
    for (std::uint32_t i = 0; i < accepted; ++i) { stats.accepted_per_position[i] += 1; }
}

} // namespace ninfer::runtime
