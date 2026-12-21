#include "core/decode_graph.h"

#include "core/device.h"

#include <cuda.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

void trim_graph_launch_cache(const DeviceContext& device) noexcept {
    // On driver 620, cudaGraphExecDestroy returns launch buffers to a context cache.
    // cudaDeviceGraphMemTrim only trims graph allocation nodes. The driver reclaims the
    // launch cache under allocation pressure. Request the whole device, which cannot fit
    // alongside the weights. Use the driver API so the expected OOM leaves cudart clean.
    CUdeviceptr probe = 0;
    if (cuMemAlloc(&probe, device.total_vram()) == CUDA_SUCCESS) { (void)cuMemFree(probe); }
}

GraphMemoryReservation::GraphMemoryReservation(int device, std::span<const std::size_t> bytes)
    : shares_(bytes.size()) {
    CUmemAllocationProp prop{};
    prop.type               = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type      = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id        = device;
    std::size_t granularity = 0;
    if (const CUresult status =
            cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        status != CUDA_SUCCESS || granularity == 0) {
        throw std::runtime_error("CUDA Graph reservation granularity is unavailable");
    }
    const auto granules = [granularity](std::size_t total) {
        return (total + granularity - 1) / granularity * granularity;
    };
    std::size_t wanted  = 0; // running total of the measured bytes plus one eighth
    std::size_t covered = 0; // what the shares so far set aside: `wanted` rounded up
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        wanted += bytes[i] + bytes[i] / 8;
        const std::size_t share = granules(wanted) - covered;
        if (share == 0) { continue; }
        CUmemGenericAllocationHandle handle = 0;
        if (cuMemCreate(&handle, share, &prop, 0) != CUDA_SUCCESS) { return; }
        shares_[i] = {.handle = handle, .bytes = share};
        covered += share;
        held_ += share;
    }
}

GraphMemoryReservation::~GraphMemoryReservation() { reset(); }

GraphMemoryReservation::GraphMemoryReservation(GraphMemoryReservation&& other) noexcept
    : shares_(std::move(other.shares_)), held_(std::exchange(other.held_, 0)) {
    other.shares_.clear();
}

GraphMemoryReservation& GraphMemoryReservation::operator=(GraphMemoryReservation&& other) noexcept {
    if (this == &other) { return *this; }
    reset();
    shares_ = std::move(other.shares_);
    held_   = std::exchange(other.held_, 0);
    other.shares_.clear();
    return *this;
}

std::size_t GraphMemoryReservation::release(std::size_t executable) noexcept {
    if (executable >= shares_.size() || shares_[executable].bytes == 0) { return 0; }
    Share& share = shares_[executable];
    (void)cuMemRelease(share.handle);
    const std::size_t released = std::exchange(share.bytes, 0);
    held_ -= released;
    return released;
}

void GraphMemoryReservation::reset() noexcept {
    for (std::size_t i = 0; i < shares_.size(); ++i) { (void)release(i); }
    shares_.clear();
}

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_), switch_nodes_(std::move(other.switch_nodes_)) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_        = other.graph_;
    switch_nodes_ = std::move(other.switch_nodes_);

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    reset();

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    capturing_ = stream;

    try {
        body();
    } catch (...) {
        capturing_ = nullptr;
        discard_capture(stream);
        switch_nodes_ = {};
        throw;
    }
    capturing_ = nullptr;

    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        switch_nodes_ = {};
        CUDA_CHECK(err);
    }

    graph_ = graph;
}

namespace {

// The nodes the capture on `stream` has recorded so far, sorted by handle.
std::vector<cudaGraphNode_t> captured_nodes(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph              = nullptr;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, nullptr, nullptr,
                                        nullptr));
    if (status != cudaStreamCaptureStatusActive || graph == nullptr) {
        throw std::logic_error("switched CUDA Graph region requires an active capture");
    }
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    nodes.resize(count);
    std::sort(nodes.begin(), nodes.end());
    return nodes;
}

} // namespace

void DecodeGraphDefinition::capture_switched(bool on, const std::function<void()>& region) {
    if (capturing_ == nullptr) {
        throw std::logic_error("switched CUDA Graph region outside a definition's capture");
    }
    const std::vector<cudaGraphNode_t> before = captured_nodes(capturing_);
    region();
    std::vector<cudaGraphNode_t>& side = on ? switch_nodes_.on : switch_nodes_.off;
    for (const cudaGraphNode_t node : captured_nodes(capturing_)) {
        if (std::binary_search(before.begin(), before.end(), node)) { continue; }
        cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeEmpty) { continue; }
        if (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeMemcpy &&
            type != cudaGraphNodeTypeMemset) {
            throw std::logic_error("switched CUDA Graph region added a node that cannot be "
                                   "disabled");
        }
        side.push_back(node);
    }
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    destroy_graph(graph_);
    switch_nodes_ = {};
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    cudaGraphExec_t exec  = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, definition.graph_, 0);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        CUDA_CHECK(err);
    }
    exec_ = exec;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = cudaGraphExecUpdate(exec_, definition.graph_, &result);
    if (err != cudaSuccess || result.result != cudaGraphExecUpdateSuccess) {
        throw std::runtime_error(
            "CUDA Graph executable update failed: " + std::string(cudaGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result.result)) + ")");
    }
}

void DecodeGraphExecutable::set_switch(const DecodeGraphSwitchNodes& nodes, bool on) {
    if (!ready()) { throw std::logic_error("cannot switch an empty CUDA Graph executable"); }
    for (const cudaGraphNode_t node : nodes.on) {
        CUDA_CHECK(cudaGraphNodeSetEnabled(exec_, node, on ? 1U : 0U));
    }
    for (const cudaGraphNode_t node : nodes.off) {
        CUDA_CHECK(cudaGraphNodeSetEnabled(exec_, node, on ? 0U : 1U));
    }
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphUpload(exec_, stream));
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { destroy_graph_exec(exec_); }

DecodeGraphProfile& select_graph_profile(DecodeGraphFamily& family, std::uint32_t batch_size,
                                         std::uint32_t frontier, const char* label) {
    const auto it = std::find_if(
        family.profiles.begin(), family.profiles.end(), [&](const DecodeGraphProfile& profile) {
            return profile.batch_size == batch_size && profile.min_execution_frontier <= frontier &&
                   frontier <= profile.max_execution_frontier;
        });
    if (it == family.profiles.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage is incomplete");
    }
    return *it;
}

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

namespace {

DecodeGraphTopology& select_graph_topology(DecodeGraphFamily& family, std::uint32_t topology_class,
                                           const char* label) {
    const auto it = std::find_if(family.topologies.begin(), family.topologies.end(),
                                 [topology_class](const DecodeGraphTopology& topology) {
                                     return topology.topology_class == topology_class;
                                 });
    if (it == family.topologies.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph topology is unavailable");
    }
    return *it;
}

} // namespace

DecodeGraphExecutable& install_graph_profile(DecodeGraphFamily& family, DecodeGraphProfile& profile,
                                             const char* label, bool switch_on) {
    DecodeGraphTopology& topology   = select_graph_topology(family, profile.topology_class, label);
    const std::size_t profile_index = static_cast<std::size_t>(&profile - family.profiles.data());
    bool updated                    = false;
    if (topology.installed_profile != profile_index) {
        topology.executable.update(profile.definition);
        topology.installed_profile = profile_index;
        updated                    = true;
    }
    const DecodeGraphSwitchNodes& nodes =
        family.profiles[topology.instantiated_profile].definition.switch_nodes();
    // An update keeps node enablement, but re-asserting it after one costs one call per switched
    // node at a profile change and keeps the switch independent of that driver behavior.
    if (!nodes.empty() && (updated || topology.switch_on != switch_on)) {
        topology.executable.set_switch(nodes, switch_on);
        topology.switch_on = switch_on;
    }
    return topology.executable;
}

std::vector<std::size_t>
instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                         const std::function<void(std::uint32_t, std::uint32_t)>& prepare) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }
    for (const DecodeGraphProfile& profile : family.profiles) {
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            topology.executable.update(profile.definition);
            topology.installed_profile = profile_index;
            const DecodeGraphSwitchNodes& nodes =
                family.profiles[topology.instantiated_profile].definition.switch_nodes();
            if (!nodes.empty()) { topology.executable.set_switch(nodes, topology.switch_on); }
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    const auto free_memory = [] {
        std::size_t available = 0;
        std::size_t total     = 0;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        return available;
    };

    // Topologies in the order of their first definition, each instantiated and uploaded before
    // the next, so the free memory around one is what that executable took.
    std::vector<std::size_t> bytes;
    for (std::size_t first = 0; first < family.profiles.size(); ++first) {
        const std::uint32_t topology_class = family.profiles[first].topology_class;
        if (std::any_of(family.topologies.begin(), family.topologies.end(),
                        [&](const DecodeGraphTopology& topology) {
                            return topology.topology_class == topology_class;
                        })) {
            continue;
        }
        device.synchronize();
        const std::size_t free_before = free_memory();

        DecodeGraphProfile& profile   = family.profiles[first];
        DecodeGraphTopology& topology = family.topologies.emplace_back();
        topology.topology_class       = topology_class;
        topology.executable.instantiate(profile.definition);
        topology.installed_profile    = first;
        topology.instantiated_profile = first;
        // Instantiation enables every node; the switch starts off.
        if (!profile.definition.switch_nodes().empty()) {
            topology.executable.set_switch(profile.definition.switch_nodes(), false);
        }
        topology.switch_on = false;

        install_and_upload(topology, first);
        prepare(profile.min_execution_frontier, profile.batch_size);
        device.synchronize();
        topology.executable.launch(device.stream);
        device.synchronize();
        for (std::size_t i = first + 1; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology_class) {
                install_and_upload(topology, i);
            }
        }
        if (topology.installed_profile != first) { install_and_upload(topology, first); }

        const std::size_t free_after = free_memory();
        bytes.push_back(free_before > free_after ? free_before - free_after : 0);
    }
    return bytes;
}

} // namespace ninfer
