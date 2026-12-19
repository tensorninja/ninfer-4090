#pragma once

#include "core/paged_kv_tail.h"
#include "core/device.h"

namespace ninfer::runtime {

// Family supplies its own encoder scratch/output envelopes. One image prefill at a time uses
// the alias; text prefills and graph replay continue to use their normal storage.
struct VisionLeaseLayout {
    LayoutRegion weights, scratch, output;
    std::size_t bytes = 0;

    VisionLeaseLayout(const PinnedHostBuffer* host, std::size_t workspace, std::size_t rows)
        : VisionLeaseLayout(host ? host->size() : 0, workspace, rows) {}

    // The layout a lease of `weight_bytes` pinned encoder weights would take; zero means none.
    VisionLeaseLayout(std::size_t weight_bytes, std::size_t workspace, std::size_t rows) {
        if (!weight_bytes) { return; }
        LayoutBuilder layout;
        weights = layout.add(weight_bytes, 256, "leased weights");
        scratch = layout.add(workspace, 256, "leased encoder scratch");
        output  = layout.add(rows, 256, "leased output");
        bytes   = layout.finish(256);
    }
};

class VisionLease {
public:
    VisionLease(PagedKVPool& pool, const PinnedHostBuffer& host, DeviceSpan dst,
                cudaStream_t stream)
        : pool_(pool), stream_(stream) {
        if (!pool_.acquire_tail()) {
            uploaded_ = true;
            try {
                CUDA_CHECK(cudaMemcpyAsync(dst.data, host.data(), host.size(),
                                           cudaMemcpyHostToDevice, stream));
            } catch (...) {
                pool_.release_tail(false);
                throw;
            }
        }
    }

    ~VisionLease() { pool_.release_tail(cudaStreamSynchronize(stream_) == cudaSuccess); }

    [[nodiscard]] bool uploaded() const noexcept { return uploaded_; }

    VisionLease(const VisionLease&)            = delete;
    VisionLease& operator=(const VisionLease&) = delete;
private:
    PagedKVPool& pool_;
    cudaStream_t stream_;
    bool uploaded_ = false;
};

} // namespace ninfer::runtime
