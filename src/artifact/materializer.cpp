#include "artifact/materializer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::artifact {
namespace {

constexpr std::size_t kSlotBytes        = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaximumSlotCount = 4;

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) { throw ArtifactError(label); }
    return a + b;
}

std::uint64_t align_down(std::uint64_t value, std::uint64_t alignment) {
    return value / alignment * alignment;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, const char* label) {
    return checked_add(value, alignment - 1, label) / alignment * alignment;
}

// O_DIRECT needs a page-aligned destination. cudaMallocHost suballocates small requests, so a
// slot allocated after another pinned buffer may start mid-page; align inside a padded buffer.
class Slot {
public:
    explicit Slot(std::size_t bytes) : buffer(bytes + Reader::direct_io_alignment) {
        const auto address = reinterpret_cast<std::uintptr_t>(buffer.data());
        data               = static_cast<std::byte*>(buffer.data()) +
               (align_up(address, Reader::direct_io_alignment, "slot address overflows") - address);
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }

    ~Slot() {
        if (pending) { (void)cudaEventSynchronize(event); }
        if (event != nullptr) { (void)cudaEventDestroy(event); }
    }

    void wait() {
        if (pending) {
            CUDA_CHECK(cudaEventSynchronize(event));
            pending = false;
        }
    }

    PinnedHostBuffer buffer;
    std::byte* data   = nullptr;
    cudaEvent_t event = nullptr;
    bool pending      = false;
};

// A device destination, or (without one) an offset into the releasable tensors' host copy.
struct CopyRange {
    std::uint64_t source_begin = 0;
    std::uint64_t source_end   = 0;
    std::byte* destination     = nullptr;
    std::uint64_t host_offset  = 0;
};

struct ReadSpan {
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

} // namespace

WeightObject describe_weight(const TensorDescriptor& tensor, WeightPlacement placement,
                             const std::byte* base, const std::byte* host_copy) {
    using D           = WeightDtype;
    const auto& shape = tensor.shape;
    WeightObject out{
        tensor.name, format_name(tensor.format), shape, placement, base, host_copy, tensor.bytes,
        {}};
    switch (tensor.layout) {
    case StorageLayout::ContiguousLeV1: {
        const auto pitch = shape.size() < 2 ? tensor.bytes : tensor.bytes / shape.front();
        const auto dtype = tensor.format == NumericFormat::BF16   ? D::BF16
                           : tensor.format == NumericFormat::FP32 ? D::FP32
                                                                  : D::I32;
        out.planes.push_back({"", dtype, shape, 0, pitch});
        break;
    }
    case StorageLayout::RowSplitK128V1: {
        const auto g   = row_split_geometry(tensor.format, shape);
        const auto low = g.low_plane_bytes / g.rows;
        const bool w8  = tensor.format == NumericFormat::W8G32_F16S;
        out.planes.push_back(
            {w8 ? "codes" : "codes_low", w8 ? D::I8 : D::U8, {g.rows, low}, 0, low});
        if (g.high_plane_bytes) {
            const auto high = g.high_plane_bytes / g.rows;
            out.planes.push_back({"codes_high", D::U8, {g.rows, high}, g.high_plane_offset, high});
        }
        out.planes.push_back({"scales",
                              D::F16,
                              {g.rows, g.groups_per_row},
                              g.scale_plane_offset,
                              g.scale_plane_bytes / g.rows});
        break;
    }
    case StorageLayout::SuperBlockK256V1: {
        const auto g     = superblock_geometry(tensor.format, shape);
        const auto pitch = g.code_plane_bytes / g.rows;
        out.planes.push_back({"codes", D::U8, {g.rows, pitch}, 0, pitch});
        out.planes.push_back({"records",
                              D::U8,
                              {g.rows, g.blocks_per_row, 8},
                              g.scale_plane_offset,
                              g.scale_plane_bytes / g.rows});
        break;
    }
    case StorageLayout::AffineN8K128V1:
    case StorageLayout::AffineRowV1: {
        const auto g = affine_geometry(tensor.layout, tensor.format, shape);
        const auto words =
            tensor.format == NumericFormat::Q4G32_F16SM ? "scale_min" : "scale_offset";
        if (tensor.layout == StorageLayout::AffineRowV1) {
            const auto pitch = g.code_plane_bytes / g.rows;
            out.planes.push_back({"codes", D::U8, {g.rows, pitch}, 0, pitch});
            out.planes.push_back({words,
                                  D::F16,
                                  {g.rows, g.groups_per_row, 2},
                                  g.param_plane_offset,
                                  g.param_plane_bytes / g.rows});
        } else {
            // One row tile of eight rows per axis-0 entry.
            const auto tiles = g.rows / 8;
            out.planes.push_back(
                {"codes", D::U8, {tiles, g.columns / 128, 8, 64}, 0, g.code_plane_bytes / tiles});
            out.planes.push_back({words,
                                  D::F16,
                                  {tiles, g.groups_per_row, 8, 2},
                                  g.param_plane_offset,
                                  g.param_plane_bytes / tiles});
        }
        break;
    }
    case StorageLayout::RowRecordK128V1: {
        const auto g = row_record_geometry(tensor.format, shape);
        out.planes.push_back({"records", D::U8, {g.rows, g.record_bytes}, 0, g.record_bytes});
        break;
    }
    default:
        throw ArtifactError("no weight plane layout for " + tensor.name);
    }
    return out;
}

void* MaterializedArtifact::device_data(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].device == nullptr) {
        throw ArtifactError("object handle does not name a materialized tensor");
    }
    return objects_[handle.index].device;
}

std::span<const std::byte> MaterializedArtifact::resource_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].resource.empty()) {
        throw ArtifactError("object handle does not name a materialized resource");
    }
    return objects_[handle.index].resource;
}

std::vector<std::byte> MaterializedArtifact::take_resource_bytes(ObjectHandle handle) {
    if (handle.index >= objects_.size() || objects_[handle.index].resource.empty()) {
        throw ArtifactError("object handle does not name a materialized resource");
    }
    auto& resource = objects_[handle.index].resource;
    stats_.retained_resource_bytes -= resource.size();
    return std::move(resource);
}

DeviceArena& MaterializedArtifact::device_arena() {
    if (!device_arena_) { throw ArtifactError("artifact has no device tensor backing"); }
    return *device_arena_;
}

MaterializedArtifact MaterializedArtifact::pinned_views(DeviceSpan destination) const {
    if (!pinned_ || destination.bytes < pinned_->size()) {
        throw ArtifactError("invalid tensor upload destination");
    }
    MaterializedArtifact views;
    views.objects_.resize(objects_.size());
    for (const auto& p : pinned_objects_) {
        views.objects_[p.object.index].device =
            static_cast<std::byte*>(destination.data) + p.offset;
    }
    return views;
}

std::uint64_t MaterializedArtifact::releasable_bytes() const noexcept {
    return releasable_device_ ? releasable_device_->size() : 0;
}

bool MaterializedArtifact::releasable_resident() const noexcept {
    return !releasable_device_ || releasable_device_->committed();
}

void MaterializedArtifact::release_releasable() noexcept {
    if (releasable_device_) { releasable_device_->release(); }
}

void MaterializedArtifact::restore_releasable(cudaStream_t stream) {
    if (releasable_resident()) { return; }
    releasable_device_->commit();
    try {
        CUDA_CHECK(cudaMemcpyAsync(releasable_device_->data(), releasable_host_->data(),
                                   releasable_device_->size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        releasable_device_->release();
        throw;
    }
}

MaterializedArtifact materialize(const Reader& reader, const MaterializationPlan& plan,
                                 DeviceContext& device, LoadProgress* progress) {
    MaterializedArtifact out;
    out.objects_.resize(plan.object_count);
    if (plan.expose_weights) {
        out.weights_.reserve(plan.device_objects.size() + plan.mapped_objects.size() +
                             plan.releasable_objects.size());
    }
    const std::uint64_t capacity = plan.device_capacity_bytes;
    if (capacity == 0 || capacity > static_cast<std::uint64_t>(SIZE_MAX) ||
        plan.releasable_capacity_bytes > static_cast<std::uint64_t>(SIZE_MAX)) {
        throw ArtifactError("artifact tensor backing size is invalid");
    }
    out.device_arena_ = std::make_unique<DeviceArena>(static_cast<std::size_t>(capacity));
    if (plan.releasable_capacity_bytes != 0) {
        out.releasable_device_ = std::make_unique<ReleasableDeviceBuffer>(
            device.device, static_cast<std::size_t>(plan.releasable_capacity_bytes));
    }
    out.stats_.device_capacity_bytes = capacity;
    out.stats_.releasable_bytes      = plan.releasable_capacity_bytes;
    out.stats_.tensor_count          = plan.device_objects.size() + plan.releasable_objects.size();
    out.stats_.resource_count        = plan.host_objects.size();

    // Mapped and pinned tensors are read into page-locked host RAM before the device upload. A
    // large mapped table takes seconds, mostly in first-touch page faults, so the copy reports
    // its own progress phase and runs before its pages are locked.
    std::uint64_t host_total = 0;
    for (const auto* objects : {&plan.mapped_objects, &plan.pinned_objects}) {
        for (const auto& p : *objects) {
            host_total = checked_add(host_total, p.bytes, "host tensor byte count overflows u64");
        }
    }
    std::uint64_t host_copied = 0;
    const auto publish_host   = [&] {
        if (progress != nullptr && progress->callback) {
            progress->callback("host-weights", host_copied, host_total);
        }
    };
    const auto copy_host = [&](std::byte* destination, std::span<const std::byte> source) {
        for (std::size_t offset = 0; offset < source.size(); offset += kSlotBytes) {
            const std::size_t amount = std::min(kSlotBytes, source.size() - offset);
            std::memcpy(destination + offset, source.data() + offset, amount);
            host_copied += amount;
            publish_host();
        }
        out.stats_.file_bytes =
            checked_add(out.stats_.file_bytes, source.size(), "artifact read bytes overflow u64");
    };
    if (host_total != 0) { publish_host(); }

    if (plan.mapped_capacity_bytes != 0) {
        if (plan.mapped_capacity_bytes > static_cast<std::uint64_t>(SIZE_MAX)) {
            throw ArtifactError("mapped-host tensor backing size is invalid");
        }
        out.mapped_ = std::make_unique<MappedPinnedHostBuffer>(
            static_cast<std::size_t>(plan.mapped_capacity_bytes),
            [&](std::span<std::byte> mapped) {
                for (const auto& p : plan.mapped_objects) {
                    const auto payload = reader.payload(reader.objects().at(p.object.index));
                    if (payload.data.size() != p.bytes || p.offset > mapped.size() ||
                        p.bytes > mapped.size() - p.offset) {
                        throw ArtifactError("invalid mapped-host tensor placement");
                    }
                    copy_host(mapped.data() + p.offset, payload.data);
                }
            });
        for (const auto& p : plan.mapped_objects) {
            out.objects_.at(p.object.index).device =
                static_cast<std::byte*>(out.mapped_->device_data()) + p.offset;
            if (plan.expose_weights) {
                out.weights_.push_back(describe_weight(
                    std::get<TensorDescriptor>(reader.objects().at(p.object.index)),
                    WeightPlacement::MappedHost,
                    static_cast<const std::byte*>(out.mapped_->data()) + p.offset));
            }
        }
        out.stats_.mapped_host_bytes = plan.mapped_capacity_bytes;
        out.stats_.tensor_count += plan.mapped_objects.size();
    } else if (!plan.mapped_objects.empty()) {
        throw ArtifactError("mapped-host tensors have no planned backing");
    }

    if (plan.pinned_capacity_bytes) {
        out.pinned_         = std::make_unique<PinnedHostBuffer>(plan.pinned_capacity_bytes);
        out.pinned_objects_ = plan.pinned_objects;
        for (const auto& p : plan.pinned_objects) {
            const auto payload = reader.payload(reader.objects().at(p.object.index));
            if (payload.data.size() != p.bytes || p.offset > out.pinned_->size() ||
                p.bytes > out.pinned_->size() - p.offset) {
                throw ArtifactError("invalid pinned tensor placement");
            }
            copy_host(static_cast<std::byte*>(out.pinned_->data()) + p.offset, payload.data);
        }
        out.stats_.tensor_count += plan.pinned_objects.size();
    }
    for (const HostMaterialization& placement : plan.host_objects) {
        auto& resource            = out.objects_.at(placement.object.index).resource;
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        resource.assign(payload.data.begin(), payload.data.end());
        out.stats_.retained_resource_bytes += resource.size();
        out.stats_.file_bytes =
            checked_add(out.stats_.file_bytes, resource.size(), "artifact read bytes overflow u64");
    }

    std::vector<CopyRange> ranges;
    ranges.reserve(plan.device_objects.size());
    std::uint64_t copied         = 0;
    std::uint64_t last_published = 0;
    std::uint64_t total          = 0;
    for (const DeviceMaterialization& placement : plan.device_objects) {
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        DeviceSpan storage =
            out.device_arena_->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                           static_cast<std::size_t>(placement.alignment));
        const auto actual_offset =
            static_cast<std::uint64_t>(static_cast<std::byte*>(storage.data) -
                                       static_cast<std::byte*>(out.device_arena_->base()));
        if (actual_offset != placement.offset || payload.data.size() != placement.bytes) {
            throw ArtifactError("materialization plan does not match artifact payload");
        }
        out.objects_.at(placement.object.index).device = storage.data;
        if (plan.expose_weights) {
            out.weights_.push_back(describe_weight(
                std::get<TensorDescriptor>(reader.objects().at(placement.object.index)),
                WeightPlacement::Device, static_cast<const std::byte*>(storage.data)));
        }
        ranges.push_back(CopyRange{
            .source_begin = payload.absolute_offset,
            .source_end   = checked_add(payload.absolute_offset, placement.bytes,
                                        "artifact tensor source range overflows u64"),
            .destination  = static_cast<std::byte*>(storage.data),
        });
        total = checked_add(total, placement.bytes, "artifact tensor byte count overflows u64");
    }
    // Releasable tensors are read into their host copy, which is then uploaded whole.
    for (const DeviceMaterialization& placement : plan.releasable_objects) {
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        if (payload.data.size() != placement.bytes ||
            placement.offset > plan.releasable_capacity_bytes ||
            placement.bytes > plan.releasable_capacity_bytes - placement.offset) {
            throw ArtifactError("invalid releasable tensor placement");
        }
        out.objects_.at(placement.object.index).device =
            static_cast<std::byte*>(out.releasable_device_->data()) + placement.offset;
        ranges.push_back(CopyRange{
            .source_begin = payload.absolute_offset,
            .source_end   = checked_add(payload.absolute_offset, placement.bytes,
                                        "artifact tensor source range overflows u64"),
            .host_offset  = placement.offset,
        });
        total = checked_add(total, placement.bytes, "artifact tensor byte count overflows u64");
    }
    if (ranges.empty()) { throw ArtifactError("materialization plan has no device tensors"); }
    std::sort(ranges.begin(), ranges.end(), [](const CopyRange& a, const CopyRange& b) {
        return a.source_begin < b.source_begin;
    });
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].source_begin < ranges[i - 1].source_end) {
            throw ArtifactError("materialization source ranges overlap");
        }
    }

    constexpr std::uint64_t alignment = Reader::direct_io_alignment;
    std::vector<ReadSpan> read_spans;
    read_spans.reserve(ranges.size());
    std::uint64_t aligned_read_bytes = 0;
    for (const CopyRange& range : ranges) {
        const std::uint64_t begin = align_down(range.source_begin, alignment);
        if (read_spans.empty() || begin > align_up(read_spans.back().end, alignment,
                                                   "artifact direct I/O span overflows u64")) {
            read_spans.push_back(ReadSpan{begin, range.source_end});
        } else {
            read_spans.back().end = std::max(read_spans.back().end, range.source_end);
        }
    }
    for (const ReadSpan& span : read_spans) {
        aligned_read_bytes = checked_add(
            aligned_read_bytes,
            align_up(span.end - span.begin, alignment, "artifact direct I/O span overflows u64"),
            "artifact direct I/O byte count overflows u64");
    }
    const std::size_t slot_bytes =
        static_cast<std::size_t>(std::min<std::uint64_t>(kSlotBytes, aligned_read_bytes));
    const std::size_t slot_count = static_cast<std::size_t>(
        std::min<std::uint64_t>(kMaximumSlotCount, 1 + (aligned_read_bytes - 1) / slot_bytes));
    std::vector<std::unique_ptr<Slot>> slots;
    slots.reserve(slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<Slot>(slot_bytes));
    }
    out.stats_.peak_staging_bytes = static_cast<std::uint64_t>(slot_bytes) * slot_count;

    std::size_t next_slot  = 0;
    std::size_t next_range = 0;
    std::uint64_t uploaded = 0;
    const auto start       = std::chrono::steady_clock::now();
    if (progress != nullptr && progress->callback) { progress->callback("weights", 0, total); }
    const auto read_ranges = [&](std::byte* host_copy) {
        for (const ReadSpan& span : read_spans) {
            for (std::uint64_t source = span.begin; source < span.end; source += slot_bytes) {
                Slot& slot = *slots[next_slot++ % slot_count];
                slot.wait();

                const std::uint64_t remaining = span.end - source;
                const std::size_t request     = static_cast<std::size_t>(std::min<std::uint64_t>(
                    slot_bytes,
                    align_up(remaining, alignment, "artifact direct I/O request overflows u64")));
                auto destination              = std::span<std::byte>(slot.data, request);
                const std::size_t bytes_read  = reader.read_direct(source, destination);
                const std::uint64_t required  = std::min<std::uint64_t>(request, remaining);
                if (bytes_read < required) {
                    throw ArtifactError(
                        "direct artifact read ended before the planned tensor range");
                }
                out.stats_.file_bytes = checked_add(out.stats_.file_bytes, bytes_read,
                                                    "artifact read bytes overflow u64");
                const std::uint64_t chunk_end =
                    checked_add(source, bytes_read, "artifact direct I/O result overflows u64");

                while (next_range < ranges.size() && ranges[next_range].source_end <= source) {
                    ++next_range;
                }
                std::size_t range_index = next_range;
                while (range_index < ranges.size() &&
                       ranges[range_index].source_begin < chunk_end) {
                    const CopyRange& range         = ranges[range_index];
                    const std::uint64_t copy_begin = std::max(source, range.source_begin);
                    const std::uint64_t copy_end   = std::min(chunk_end, range.source_end);
                    if (copy_begin < copy_end) {
                        const auto amount = static_cast<std::size_t>(copy_end - copy_begin);
                        const auto into = static_cast<std::size_t>(copy_begin - range.source_begin);
                        const std::byte* from = slot.data + (copy_begin - source);
                        if (range.destination != nullptr) {
                            CUDA_CHECK(cudaMemcpyAsync(range.destination + into, from, amount,
                                                       cudaMemcpyHostToDevice, device.load_stream));
                            uploaded += amount;
                        } else {
                            std::memcpy(host_copy + range.host_offset + into, from, amount);
                        }
                        copied =
                            checked_add(copied, amount, "artifact copied byte count overflows u64");
                    }
                    if (range.source_end <= chunk_end) {
                        ++range_index;
                    } else {
                        break;
                    }
                }
                next_range = range_index;
                CUDA_CHECK(cudaEventRecord(slot.event, device.load_stream));
                slot.pending = true;

                if (progress != nullptr && progress->callback && copied != last_published &&
                    copied < total) {
                    last_published = copied;
                    progress->callback("weights", copied, total);
                }
            }
        }
        for (const auto& slot : slots) { slot->wait(); }
    };
    if (out.releasable_device_) {
        // The host copy is filled while pageable, then locked, then uploaded in one copy.
        out.releasable_host_ = std::make_unique<MappedPinnedHostBuffer>(
            out.releasable_device_->size(),
            [&](std::span<std::byte> host) { read_ranges(host.data()); });
        const auto* host = static_cast<const std::byte*>(out.releasable_host_->data());
        const auto* base = static_cast<const std::byte*>(out.releasable_device_->data());
        if (plan.expose_weights) {
            for (const DeviceMaterialization& placement : plan.releasable_objects) {
                out.weights_.push_back(describe_weight(
                    std::get<TensorDescriptor>(reader.objects().at(placement.object.index)),
                    WeightPlacement::Device, base + placement.offset, host + placement.offset));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(out.releasable_device_->data(), host,
                                   out.releasable_device_->size(), cudaMemcpyHostToDevice,
                                   device.load_stream));
        uploaded += out.releasable_device_->size();
    } else {
        read_ranges(nullptr);
    }
    CUDA_CHECK(cudaStreamSynchronize(device.load_stream));
    if (copied != total || next_range != ranges.size()) {
        throw ArtifactError("direct materialization did not cover every tensor byte");
    }
    out.stats_.h2d_bytes = uploaded;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (progress != nullptr && progress->callback) { progress->callback("weights", copied, total); }
    return out;
}

} // namespace ninfer::artifact
