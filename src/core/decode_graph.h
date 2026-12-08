#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace ninfer {

struct DeviceContext;

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t graph_ = nullptr;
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
struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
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

// Installs `profile` in its topology's executable (an update when another profile is installed).
[[nodiscard]] DecodeGraphExecutable& install_graph_profile(DecodeGraphFamily& family,
                                                           DecodeGraphProfile& profile,
                                                           const char* label);

// Instantiates one executable per topology class from its first definition, validates and uploads
// every other definition of the class through an update, replays the first definition once as a
// startup smoke after `prepare(min_execution_frontier, batch_size)`, and leaves it installed.
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              const std::function<void(std::uint32_t, std::uint32_t)>& prepare);

} // namespace ninfer
