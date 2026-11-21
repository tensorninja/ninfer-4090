#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace ninfer::targets::inkling2 {

// One layer visit of the looped decoder. The prelude and coda layers run once as pass 0; every
// core layer runs once per pass and owns separate KV and conv state per pass, while its weights
// are shared by all passes. Sliding and global visits are numbered densely in visit order: those
// are the per-lane ring and paged-KV layer indices. `conv_slot` is the visit index itself.
struct Visit {
    std::uint8_t layer        = 0;
    std::uint8_t pass         = 0;
    bool global               = false;
    std::uint8_t sliding_slot = 0;
    std::uint8_t global_slot  = 0;
    std::uint8_t conv_slot    = 0;
    // The layer opens an attention-residual block (`layer % block_layers == 0`).
    bool starts_block = false;
    // First core visit of passes 1..: the stack restarts from the prelude's state, and the
    // previous pass's blocks become the message bank.
    bool restarts_pass = false;
    // A core visit of passes 1..: its attention and MLP inputs blend in the bank's messages
    // through the layer's loop controllers.
    bool controlled = false;
};

// The structural facts the schedule is derived from. Every exact package supplies these as
// constexpr members of its text configuration.
template <class Text>
concept LoopedTopology = requires {
    { Text::layers } -> std::convertible_to<int>;
    { Text::block_layers } -> std::convertible_to<int>;
    { Text::core_begin } -> std::convertible_to<int>;
    { Text::core_end } -> std::convertible_to<int>;
    { Text::passes } -> std::convertible_to<int>;
    { Text::is_global(0) } -> std::convertible_to<bool>;
};

template <LoopedTopology Text>
inline constexpr int kVisits =
    Text::layers + (Text::passes - 1) * (Text::core_end - Text::core_begin);

template <LoopedTopology Text>
[[nodiscard]] consteval std::array<Visit, kVisits<Text>> make_schedule() {
    std::array<Visit, kVisits<Text>> visits{};
    std::size_t index    = 0;
    std::uint8_t sliding = 0;
    std::uint8_t global  = 0;
    const auto push      = [&](int layer, int pass) {
        Visit& visit        = visits[index];
        visit.layer         = static_cast<std::uint8_t>(layer);
        visit.pass          = static_cast<std::uint8_t>(pass);
        visit.global        = Text::is_global(layer);
        visit.conv_slot     = static_cast<std::uint8_t>(index);
        visit.starts_block  = layer % Text::block_layers == 0;
        visit.restarts_pass = pass > 0 && layer == Text::core_begin;
        visit.controlled    = pass > 0;
        if (visit.global) {
            visit.global_slot = global++;
        } else {
            visit.sliding_slot = sliding++;
        }
        ++index;
    };
    for (int layer = 0; layer < Text::core_begin; ++layer) { push(layer, 0); }
    for (int pass = 0; pass < Text::passes; ++pass) {
        for (int layer = Text::core_begin; layer < Text::core_end; ++layer) { push(layer, pass); }
    }
    for (int layer = Text::core_end; layer < Text::layers; ++layer) { push(layer, 0); }
    return visits;
}

template <LoopedTopology Text>
inline constexpr std::array<Visit, kVisits<Text>> kSchedule = make_schedule<Text>();

template <LoopedTopology Text>
[[nodiscard]] consteval int global_visits() {
    int count = 0;
    for (const Visit& visit : kSchedule<Text>) { count += visit.global ? 1 : 0; }
    return count;
}

template <LoopedTopology Text>
inline constexpr int kGlobalVisits = global_visits<Text>();

template <LoopedTopology Text>
inline constexpr int kSlidingVisits = kVisits<Text> - kGlobalVisits<Text>;

// Completed attention-residual blocks a forward holds at most. Each pass restarts from the
// prelude's blocks and the coda continues the last pass, so this is the block count along
// prelude, one core pass and coda.
template <LoopedTopology Text>
[[nodiscard]] consteval int maximum_blocks() {
    int blocks = 0;
    int peak   = 0;
    for (int layer = 0; layer < Text::layers; ++layer) {
        blocks += layer % Text::block_layers == 0 ? 1 : 0;
        peak = blocks > peak ? blocks : peak;
    }
    return peak;
}

} // namespace ninfer::targets::inkling2
