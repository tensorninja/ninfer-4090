#pragma once

#include "runtime/decision/decision.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime::decision {

// OpenAI prompt caching over a decision state. A boundary is a state depth d (delimiter included)
// whose prefix [0, d) is content-addressed under the request's adapter and `prompt_cache_key`
// partition. Implicit mode writes the whole state and the latest kImplicitWrittenMarkers
// explicit breakpoints; explicit mode writes the latest kExplicitWrittenMarkers breakpoints and
// never the whole state, so a state without breakpoints there is never reused or written. Both
// modes look up every written boundary and the latest kLookupMarkers breakpoints. A breakpoint at
// the state's end is the whole-state boundary. Branches are never cached.
inline constexpr std::size_t kImplicitWrittenMarkers = 3;
inline constexpr std::size_t kExplicitWrittenMarkers = 4;
inline constexpr std::size_t kLookupMarkers          = 80;

struct CacheBoundary {
    std::uint32_t depth = 0;
    bool write          = false;
};

// The boundaries a decision looks up, ascending and distinct. `markers` are
// DecisionPrompt::cache_breakpoints; any outside (1, state] is ignored.
[[nodiscard]] inline std::vector<CacheBoundary>
cache_boundaries(std::span<const std::uint32_t> markers, std::uint32_t state,
                 PromptCacheMode mode) {
    std::vector<std::uint32_t> valid;
    for (const std::uint32_t depth : markers) {
        if (depth > 1 && depth <= state && (valid.empty() || depth > valid.back())) {
            valid.push_back(depth);
        }
    }
    const bool implicit         = mode == PromptCacheMode::Implicit;
    const std::size_t written   = implicit ? kImplicitWrittenMarkers : kExplicitWrittenMarkers;
    const std::size_t first     = valid.size() > kLookupMarkers ? valid.size() - kLookupMarkers : 0;
    const std::size_t first_out = valid.size() > written ? valid.size() - written : 0;
    std::vector<CacheBoundary> out;
    out.reserve(valid.size() - first + 1);
    for (std::size_t index = first; index < valid.size(); ++index) {
        out.push_back({.depth = valid[index], .write = index >= first_out});
    }
    if (implicit && state != 0) {
        if (!out.empty() && out.back().depth == state) {
            out.back().write = true;
        } else {
            out.push_back({.depth = state, .write = true});
        }
    }
    return out;
}

template <class State, class BranchMedia>
[[nodiscard]] std::vector<CacheBoundary>
cache_boundaries(const DecisionPrompt<State, BranchMedia>& prompt) {
    return cache_boundaries(prompt.cache_breakpoints, prompt.state_tokens(), prompt.cache_mode);
}

// Whether a retained decision state of `frontier` tokens, already known to be a prefix of this
// state from the same adapter and partition, may continue it from L1. A retained lane holds its
// state at its frontier only, so the frontier is the one depth it can serve. Implicit mode
// continues any retained prefix, as a cached prefix match does; explicit mode only one at a
// looked-up breakpoint, and none when the request has no breakpoints.
template <class State, class BranchMedia>
[[nodiscard]] bool l1_continues(const DecisionPrompt<State, BranchMedia>& prompt,
                                std::uint32_t frontier) {
    if (prompt.cache_mode == PromptCacheMode::Implicit) { return true; }
    const std::vector<CacheBoundary> boundaries = cache_boundaries(prompt);
    return std::ranges::any_of(boundaries,
                               [&](const CacheBoundary& item) { return item.depth == frontier; });
}

// The interior depths (past `reuse_base`, inside the state) a lane prefill captures for
// publication, validated against the prompt's written boundaries. `depths` ascend.
template <class State, class BranchMedia>
[[nodiscard]] std::vector<std::uint32_t>
capture_frontiers(const DecisionPrompt<State, BranchMedia>& prompt,
                  std::span<const std::uint32_t> depths, std::uint32_t reuse_base) {
    const std::vector<CacheBoundary> boundaries = cache_boundaries(prompt);
    std::vector<std::uint32_t> out;
    for (const std::uint32_t depth : depths) {
        if (!std::ranges::any_of(boundaries, [&](const CacheBoundary& item) {
                return item.depth == depth && item.write;
            }) ||
            (!out.empty() && depth <= out.back())) {
            throw std::invalid_argument("capture depth is not a written decision cache boundary");
        }
        if (depth > reuse_base && depth < prompt.state_tokens()) { out.push_back(depth); }
    }
    return out;
}

} // namespace ninfer::runtime::decision
