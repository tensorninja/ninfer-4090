#include "artifact/typed_binding.h"

#include "artifact/materializer.h"

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace ninfer::artifact {
namespace {

StorageLayout storage_layout_for(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
    case NumericFormat::FP32:
    case NumericFormat::I32:
        return StorageLayout::ContiguousLeV1;
    case NumericFormat::Q4G64_F16S:
    case NumericFormat::Q5G64_F16S:
    case NumericFormat::Q6G64_F16S:
    case NumericFormat::W8G32_F16S:
        return StorageLayout::RowSplitK128V1;
    case NumericFormat::NL4B256_F16S:
        return StorageLayout::SuperBlockK256V1;
    // A projection matrix; a Q4G256_F16SO lookup table names affine-row-v1 explicitly.
    case NumericFormat::Q4G256_F16SO:
    case NumericFormat::Q4G32_F16SM:
        return StorageLayout::AffineN8K128V1;
    case NumericFormat::NVFP4:
        return StorageLayout::BlockScaleK16M128x4V1;
    case NumericFormat::E2M1:
    case NumericFormat::E4M3FN:
    case NumericFormat::UE8M0:
        return StorageLayout::ExpertPlaneRowMajorV1;
    }
    throw std::logic_error("unhandled numeric format");
}

QType qtype_for(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return QType::BF16_CTRL;
    case NumericFormat::FP32:
        return QType::FP32_CTRL;
    case NumericFormat::I32:
        return QType::I32_CTRL;
    case NumericFormat::Q4G64_F16S:
        return QType::Q4G64_F16S;
    case NumericFormat::Q5G64_F16S:
        return QType::Q5G64_F16S;
    case NumericFormat::Q6G64_F16S:
        return QType::Q6G64_F16S;
    case NumericFormat::W8G32_F16S:
        return QType::W8G32_F16S;
    case NumericFormat::NL4B256_F16S:
        return QType::NL4B256_F16S;
    case NumericFormat::Q4G256_F16SO:
        return QType::Q4G256_F16SO;
    case NumericFormat::Q4G32_F16SM:
        return QType::Q4G32_F16SM;
    case NumericFormat::NVFP4:
        return QType::NVFP4;
    case NumericFormat::E2M1:
    case NumericFormat::E4M3FN:
    case NumericFormat::UE8M0:
        throw std::invalid_argument("a single expert plane is not a scaled weight");
    }
    throw std::logic_error("unhandled numeric format");
}

DType dtype_for(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return DType::BF16;
    case NumericFormat::FP32:
        return DType::FP32;
    case NumericFormat::I32:
        return DType::I32;
    default:
        throw std::logic_error("quantized format has no direct dtype");
    }
}

Weight contiguous_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                         NumericFormat format, std::int32_t rows, std::int32_t columns) {
    Weight out{};
    out.payload       = materialized.device_data(handle);
    out.qdata         = out.payload;
    out.payload_bytes = static_cast<std::uint64_t>(rows) * columns * dtype_size(dtype_for(format));
    out.qtype         = qtype_for(format);
    out.layout        = QuantLayout::Contiguous;
    out.n             = rows;
    out.k             = columns;
    out.ndim          = 2;
    out.shape[0]      = rows;
    out.shape[1]      = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    return out;
}

Weight superblock_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                         NumericFormat format, std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const SuperBlockGeometry geometry        = superblock_geometry(format, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));

    Weight out{};
    out.payload         = bytes;
    out.payload_bytes   = geometry.encoded_bytes;
    out.qtype           = qtype_for(format);
    out.layout          = QuantLayout::SuperBlockK256;
    out.group_size      = static_cast<std::uint32_t>(kSuperBlockSize);
    out.qdata           = bytes;
    out.scales          = bytes + geometry.scale_plane_offset;
    out.n               = rows;
    out.k               = columns;
    out.group           = static_cast<std::int32_t>(kSuperBlockSize);
    out.scale_dtype     = DType::FP16;
    out.ndim            = 2;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    return out;
}

Weight affine_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                     NumericFormat format, StorageLayout layout, std::int32_t rows,
                     std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const AffineGeometry geometry            = affine_geometry(layout, format, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));

    Weight out{};
    out.payload       = bytes;
    out.payload_bytes = geometry.encoded_bytes;
    out.qtype         = qtype_for(format);
    out.layout =
        layout == StorageLayout::AffineRowV1 ? QuantLayout::AffineRow : QuantLayout::AffineN8K128;
    out.group_size      = static_cast<std::uint32_t>(geometry.group_size);
    out.qdata           = bytes;
    out.scales          = bytes + geometry.param_plane_offset;
    out.n               = rows;
    out.k               = columns;
    out.group           = static_cast<std::int32_t>(geometry.group_size);
    out.scale_dtype     = DType::FP16;
    out.ndim            = 2;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    return out;
}

Weight row_split_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                        NumericFormat format, std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const RowSplitGeometry geometry          = row_split_geometry(format, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));

    Weight out{};
    out.payload          = bytes;
    out.payload_bytes    = geometry.encoded_bytes;
    out.high_plane_bytes = geometry.high_plane_bytes;
    out.qtype            = qtype_for(format);
    out.layout           = QuantLayout::RowSplit;
    out.group_size       = static_cast<std::uint32_t>(geometry.group_size);
    out.qdata            = bytes;
    out.qhigh       = geometry.high_plane_bytes == 0 ? nullptr : bytes + geometry.high_plane_offset;
    out.scales      = bytes + geometry.scale_plane_offset;
    out.n           = rows;
    out.k           = columns;
    out.group       = static_cast<std::int32_t>(geometry.group_size);
    out.scale_dtype = DType::FP16;
    out.ndim        = 2;
    out.shape[0]    = rows;
    out.shape[1]    = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = static_cast<std::int32_t>(geometry.padded_columns);
    return out;
}

} // namespace

ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                         std::initializer_list<std::uint64_t> shape, TensorPlacement placement) {
    return bind_tensor(binder, name, format, storage_layout_for(format), shape, placement);
}

ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                         StorageLayout layout, std::initializer_list<std::uint64_t> shape,
                         TensorPlacement placement) {
    const ObjectHandle handle = binder.require_tensor(
        name, format, layout, std::span<const std::uint64_t>(shape.begin(), shape.size()));
    binder.materialize_tensor(handle, placement);
    return handle;
}

ObjectHandle bind_device_tensor(Binder& binder, std::string_view name, NumericFormat format,
                                std::initializer_list<std::uint64_t> shape) {
    return bind_tensor(binder, name, format, shape, TensorPlacement::Device);
}

ObjectHandle bind_row_record_table(Binder& binder, std::string_view name, NumericFormat format,
                                   std::uint64_t rows, TensorPlacement placement) {
    const std::array<std::uint64_t, 2> shape = {rows, 128};
    const ObjectHandle handle =
        binder.require_tensor(name, format, StorageLayout::RowRecordK128V1, shape);
    binder.materialize_tensor(handle, placement);
    return handle;
}

ObjectHandle bind_raw_resource(Binder& binder, std::string_view name) {
    const ObjectHandle handle = binder.require_resource(name, ResourceEncoding::RawBytesV1);
    binder.retain_on_host(handle);
    return handle;
}

Tensor materialized_tensor(const MaterializedArtifact& materialized, ObjectHandle handle,
                           NumericFormat format,
                           std::initializer_list<std::int32_t> internal_shape) {
    return Tensor(materialized.device_data(handle), dtype_for(format), internal_shape);
}

Weight materialized_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                           NumericFormat format, std::int32_t rows, std::int32_t columns) {
    return materialized_weight(materialized, handle, format, storage_layout_for(format), rows,
                               columns);
}

Weight materialized_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                           NumericFormat format, StorageLayout layout, std::int32_t rows,
                           std::int32_t columns) {
    if (layout == StorageLayout::AffineN8K128V1 || layout == StorageLayout::AffineRowV1) {
        return affine_weight(materialized, handle, format, layout, rows, columns);
    }
    if (layout != storage_layout_for(format)) {
        throw std::invalid_argument("materialized_weight: format is not stored in this layout");
    }
    if (format == NumericFormat::NVFP4) {
        throw std::invalid_argument(
            "materialized_weight: NVFP4 requires target-validated weight and input divisors");
    }
    if (storage_layout_for(format) == StorageLayout::ContiguousLeV1) {
        return contiguous_weight(materialized, handle, format, rows, columns);
    }
    if (storage_layout_for(format) == StorageLayout::SuperBlockK256V1) {
        return superblock_weight(materialized, handle, format, rows, columns);
    }
    return row_split_weight(materialized, handle, format, rows, columns);
}

Weight weight_row_view(const Weight& parent, std::int32_t row_begin, std::int32_t row_count) {
    if (row_begin < 0 || row_count <= 0 || row_begin + row_count > parent.n ||
        parent.layout != QuantLayout::RowSplit || parent.group <= 0) {
        throw std::logic_error("invalid row-split weight row view");
    }
    const auto groups = static_cast<std::uint64_t>(parent.padded_shape[1] / parent.group);
    std::uint64_t high_group = 0;
    switch (parent.qtype) {
    case QType::Q4G64_F16S:
    case QType::W8G32_F16S: break;
    case QType::Q5G64_F16S: high_group = 8; break;
    case QType::Q6G64_F16S: high_group = 16; break;
    default: throw std::logic_error("row view requires a row-split-k128-v1 format");
    }
    const auto begin = static_cast<std::uint64_t>(row_begin);
    Weight out       = parent;
    out.qdata        = static_cast<const std::byte*>(parent.qdata) + begin * groups * 32U;
    out.qhigh        = high_group == 0 ? nullptr
                                       : static_cast<const std::byte*>(parent.qhigh) +
                                      begin * groups * high_group;
    out.scales = static_cast<const std::byte*>(parent.scales) + begin * groups * 2U;
    out.n               = row_count;
    out.shape[0]        = row_count;
    out.padded_shape[0] = row_count;
    return out;
}

} // namespace ninfer::artifact
