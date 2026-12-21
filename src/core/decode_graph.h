#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {

struct DeviceContext;

// After all executables have been destroyed, ask the driver to reclaim cached launch storage.
void trim_graph_launch_cache(const DeviceContext& device) noexcept;

// Device memory set aside, best effort, for CUDA Graph executables that are not instantiated yet:
// one unmapped physical allocation per executable, sized from what that executable took when an
// earlier Program instantiated and uploaded it. Nothing maps the memory, so nothing in this
// process or another one can use it until release(executable) hands it back to the driver right
// before that executable is instantiated. Between that release and the instantiation, another
// allocation can still take the memory; the instantiation then fails like any other.
class GraphMemoryReservation {
public:
    GraphMemoryReservation() = default;
    // Sets aside `bytes[i]` plus one eighth for executable i, rounded up to the allocation
    // granularity over the running total, so small executables do not each pay a granule. Stops
    // at the first allocation the device refuses and keeps what it holds; the executables after
    // it hold nothing.
    GraphMemoryReservation(int device, std::span<const std::size_t> bytes);
    ~GraphMemoryReservation();

    GraphMemoryReservation(const GraphMemoryReservation&)            = delete;
    GraphMemoryReservation& operator=(const GraphMemoryReservation&) = delete;
    GraphMemoryReservation(GraphMemoryReservation&& other) noexcept;
    GraphMemoryReservation& operator=(GraphMemoryReservation&& other) noexcept;

    // Returns executable `executable`'s memory to the driver and its size; 0 when it holds none,
    // has released it already or is out of range.
    std::size_t release(std::size_t executable) noexcept;

    [[nodiscard]] std::size_t held_bytes() const noexcept { return held_; }

private:
    void reset() noexcept;

    struct Share {
        unsigned long long handle = 0; // CUmemGenericAllocationHandle
        std::size_t bytes         = 0; // 0 when nothing is held
    };

    std::vector<Share> shares_;
    std::size_t held_ = 0;
};

// The nodes of a captured definition that follow one host switch: `on` nodes execute only while
// the executable's switch is on, `off` nodes only while it is off. A disabled node stays in the
// topology as a no-op, so flipping the switch enables and disables nodes of the instantiated
// executable; it never re-captures, re-instantiates or moves an address.
struct DecodeGraphSwitchNodes {
    std::vector<cudaGraphNode_t> on;
    std::vector<cudaGraphNode_t> off;

    [[nodiscard]] bool empty() const noexcept { return on.empty() && off.empty(); }
};

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    // Inside capture's body: runs `region` and assigns every node it adds to the switch side
    // `on`. A region may add only kernel, memcpy and memset nodes, the kinds an executable can
    // disable.
    void capture_switched(bool on, const std::function<void()>& region);
    [[nodiscard]] const DecodeGraphSwitchNodes& switch_nodes() const noexcept {
        return switch_nodes_;
    }
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t graph_          = nullptr;
    cudaStream_t capturing_     = nullptr;
    DecodeGraphSwitchNodes switch_nodes_;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    // Enables `nodes.on` and disables `nodes.off` (or the reverse when `on` is false). The nodes
    // are those of the definition this executable was instantiated from; they keep naming the
    // same nodes after an update installs another definition of the topology.
    void set_switch(const DecodeGraphSwitchNodes& nodes, bool on);
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    cudaGraphExec_t exec_ = nullptr;
};

// One planned decode execution profile: the inclusive execution-frontier range it serves and the
// node-topology class its captured definitions share.
struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
};

// A captured exact-batch definition of one profile.
struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    DecodeGraphDefinition definition;
};

// One executable per topology class; switching profiles inside a class is an executable update.
// `instantiated_profile` names the definition whose switch nodes address the executable, and
// `switch_on` the switch position its nodes are set to.
struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
    std::size_t instantiated_profile = 0;
    bool switch_on                   = false;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
};

// The profile of `batch_size` rows that covers `frontier`; throws when none does.
[[nodiscard]] DecodeGraphProfile& select_graph_profile(DecodeGraphFamily& family,
                                                       std::uint32_t batch_size,
                                                       std::uint32_t frontier, const char* label);

// Planned profiles must tile [0, max_frontier] in order.
void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

// Installs `profile` in its topology's executable (an update when another profile is installed)
// with the definition's switch at `switch_on`. A family captured without switched regions ignores
// the switch.
[[nodiscard]] DecodeGraphExecutable& install_graph_profile(DecodeGraphFamily& family,
                                                           DecodeGraphProfile& profile,
                                                           const char* label,
                                                           bool switch_on = false);

// Instantiates one executable per topology class from its first definition, validates and uploads
// every other definition of the class through an update, replays the first definition once as a
// startup smoke after `prepare(min_execution_frontier, batch_size)`, and leaves it installed. Every
// executable starts with its switch off. Returns the device memory each executable took, in the
// order of `family.topologies`: the order of each topology class's first definition.
std::vector<std::size_t>
instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                         const std::function<void(std::uint32_t, std::uint32_t)>& prepare);

} // namespace ninfer
