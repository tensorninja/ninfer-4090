#include "artifact/reader.h"

#include <limits>
#include <string>

namespace ninfer::artifact {
namespace {

constexpr std::uint64_t kTensorAlignment = 256;
constexpr std::uint64_t kKAlignment      = 128;

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a * b;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, std::string_view label) {
    const auto biased = checked_add(value, alignment - 1, label);
    return biased / alignment * alignment;
}

struct QuantGeometry {
    std::uint64_t group_size;
    std::uint64_t base_bytes_per_group;
    std::uint64_t high_bytes_per_group;
};

QuantGeometry quant_geometry(NumericFormat format) {
    switch (format) {
    case NumericFormat::Q4G64_F16S:
        return {64, 32, 0};
    case NumericFormat::Q5G64_F16S:
        return {64, 32, 8};
    case NumericFormat::Q6G64_F16S:
        return {64, 32, 16};
    case NumericFormat::W8G32_F16S:
        return {32, 32, 0};
    default:
        throw ArtifactError("row-split-k128-v1 requires a grouped quantized format");
    }
}

std::uint64_t direct_word_bytes(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return 2;
    case NumericFormat::FP32:
    case NumericFormat::I32:
        return 4;
    default:
        throw ArtifactError("contiguous-le-v1 requires BF16, FP32, or I32");
    }
}

} // namespace

std::string_view format_name(NumericFormat format) noexcept {
    switch (format) {
    case NumericFormat::BF16:
        return "BF16";
    case NumericFormat::FP32:
        return "FP32";
    case NumericFormat::I32:
        return "I32";
    case NumericFormat::Q4G64_F16S:
        return "Q4G64_F16S";
    case NumericFormat::Q5G64_F16S:
        return "Q5G64_F16S";
    case NumericFormat::Q6G64_F16S:
        return "Q6G64_F16S";
    case NumericFormat::W8G32_F16S:
        return "W8G32_F16S";
    case NumericFormat::NL4B256_F16S:
        return "NL4B256_F16S";
    case NumericFormat::Q4G256_F16SO:
        return "Q4G256_F16SO";
    case NumericFormat::Q4G32_F16SM:
        return "Q4G32_F16SM";
    case NumericFormat::NVFP4:
        return "NVFP4";
    case NumericFormat::E2M1:
        return "E2M1";
    case NumericFormat::E4M3FN:
        return "E4M3FN";
    case NumericFormat::UE8M0:
        return "UE8M0";
    }
    return {};
}

std::string_view layout_name(StorageLayout layout) noexcept {
    switch (layout) {
    case StorageLayout::ContiguousLeV1:
        return "contiguous-le-v1";
    case StorageLayout::RowSplitK128V1:
        return "row-split-k128-v1";
    case StorageLayout::RowRecordK128V1:
        return "row-record-k128-v1";
    case StorageLayout::SuperBlockK256V1:
        return "superblock-k256-v1";
    case StorageLayout::AffineN8K128V1:
        return "affine-n8-k128-v1";
    case StorageLayout::AffineRowV1:
        return "affine-row-v1";
    case StorageLayout::BlockScaleK16M128x4V1:
        return "blockscale-k16-m128x4-v1";
    case StorageLayout::ExpertPlaneRowMajorV1:
        return "expert-plane-row-major-v1";
    }
    return {};
}

std::string_view encoding_name(ResourceEncoding encoding) noexcept {
    switch (encoding) {
    case ResourceEncoding::RawBytesV1:
        return "raw-bytes-v1";
    }
    return {};
}

std::uint64_t tensor_alignment(StorageLayout) noexcept { return kTensorAlignment; }

std::uint64_t resource_alignment(ResourceEncoding) noexcept { return 1; }

std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape) {
    if (layout == StorageLayout::ContiguousLeV1) {
        if (shape.size() > 16) {
            throw ArtifactError("contiguous-le-v1 supports rank 0 through 16");
        }
        std::uint64_t elements = 1;
        for (const auto dim : shape) {
            if (dim == 0) { throw ArtifactError("tensor shape dimensions must be positive"); }
            elements = checked_mul(elements, dim, "tensor element count");
        }
        return checked_mul(elements, direct_word_bytes(format), "tensor encoded size");
    }

    if (layout == StorageLayout::ExpertPlaneRowMajorV1) {
        if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0) {
            throw ArtifactError("expert plane requires a positive rank-three shape");
        }
        auto columns = shape[2];
        if (format == NumericFormat::E2M1) {
            if (columns % 2 != 0) { throw ArtifactError("packed E2M1 requires even row width"); }
            columns /= 2;
        } else if (format != NumericFormat::E4M3FN && format != NumericFormat::UE8M0) {
            throw ArtifactError("expert plane requires E2M1, E4M3FN or UE8M0");
        }
        return checked_mul(checked_mul(shape[0], shape[1], "expert rows"), columns,
                           "expert plane bytes");
    }
    if (layout == StorageLayout::RowSplitK128V1) {
        if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
            throw ArtifactError("row-split-k128-v1 requires a positive rank-two shape");
        }
        return row_split_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::RowRecordK128V1) {
        return row_record_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::SuperBlockK256V1) {
        return superblock_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::AffineN8K128V1 || layout == StorageLayout::AffineRowV1) {
        return affine_geometry(layout, format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::BlockScaleK16M128x4V1) {
        return block_scale_geometry(format, shape).encoded_bytes;
    }
    throw ArtifactError("unknown tensor layout");
}

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("row-split-k128-v1 requires a positive rank-two shape");
    }
    const auto format_geometry = quant_geometry(format);
    RowSplitGeometry out;
    out.rows                 = shape[0];
    out.columns              = shape[1];
    out.padded_columns       = align_up(shape[1], kKAlignment, "padded K");
    out.group_size           = format_geometry.group_size;
    out.groups_per_row       = out.padded_columns / out.group_size;
    out.low_bytes_per_group  = format_geometry.base_bytes_per_group;
    out.high_bytes_per_group = format_geometry.high_bytes_per_group;
    const auto groups        = checked_mul(out.rows, out.groups_per_row, "physical group count");
    out.low_plane_bytes      = checked_mul(groups, out.low_bytes_per_group, "base plane bytes");
    out.high_plane_bytes     = checked_mul(groups, out.high_bytes_per_group, "high plane bytes");
    out.scale_plane_bytes    = checked_mul(groups, 2, "scale plane bytes");
    out.high_plane_offset    = align_up(out.low_plane_bytes, kTensorAlignment, "high plane offset");
    const auto aligned_high =
        align_up(out.high_plane_bytes, kTensorAlignment, "scale plane alignment");
    out.scale_plane_offset = checked_add(out.high_plane_offset, aligned_high, "scale plane offset");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "tensor encoded size");
    return out;
}

RowRecordGeometry row_record_geometry(NumericFormat format,
                                      std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] != kKAlignment) {
        throw ArtifactError("row-record-k128-v1 requires shape [N,128] with positive N");
    }
    RowRecordGeometry out;
    out.rows = shape[0];
    switch (format) {
    case NumericFormat::Q4G64_F16S:
        out.code_bytes   = 64;
        out.record_bytes = 64 + 2 * 2;
        break;
    case NumericFormat::W8G32_F16S:
        out.code_bytes   = 128;
        out.record_bytes = 128 + 4 * 2;
        break;
    default:
        throw ArtifactError("row-record-k128-v1 requires Q4G64_F16S or W8G32_F16S");
    }
    out.encoded_bytes = checked_mul(out.rows, out.record_bytes, "row-record encoded size");
    return out;
}

SuperBlockGeometry superblock_geometry(NumericFormat format,
                                      std::span<const std::uint64_t> shape) {
    if (format != NumericFormat::NL4B256_F16S) {
        throw ArtifactError("superblock-k256-v1 requires NL4B256_F16S");
    }
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] % kSuperBlockSize != 0) {
        throw ArtifactError(
            "superblock-k256-v1 requires a positive rank-two shape with K divisible by 256");
    }
    SuperBlockGeometry out;
    out.rows             = shape[0];
    out.columns          = shape[1];
    out.blocks_per_row   = shape[1] / kSuperBlockSize;
    out.code_plane_bytes = checked_mul(out.rows, out.columns / 2, "super-block code plane bytes");
    out.scale_plane_offset =
        align_up(out.code_plane_bytes, kTensorAlignment, "super-block scale plane offset");
    out.scale_plane_bytes =
        checked_mul(checked_mul(out.rows, out.blocks_per_row, "super-block count"),
                    kSuperBlockRecordBytes, "super-block scale plane bytes");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "super-block encoded size");
    return out;
}

AffineGeometry affine_geometry(StorageLayout layout, NumericFormat format,
                               std::span<const std::uint64_t> shape) {
    std::uint64_t group = 0;
    if (format == NumericFormat::Q4G256_F16SO) {
        group = 256;
    } else if (format == NumericFormat::Q4G32_F16SM && layout == StorageLayout::AffineN8K128V1) {
        group = 32;
    } else {
        throw ArtifactError(layout == StorageLayout::AffineRowV1
                                ? "affine-row-v1 requires Q4G256_F16SO"
                                : "affine-n8-k128-v1 requires Q4G256_F16SO or Q4G32_F16SM");
    }
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] % group != 0) {
        throw ArtifactError(
            "affine layouts require a positive rank-two shape with K divisible by " +
            std::to_string(group));
    }
    if (layout == StorageLayout::AffineN8K128V1 &&
        (shape[0] % 8 != 0 || shape[1] % kKAlignment != 0)) {
        throw ArtifactError("affine-n8-k128-v1 requires N divisible by 8 and K divisible by 128");
    }
    AffineGeometry out;
    out.rows               = shape[0];
    out.columns            = shape[1];
    out.group_size         = group;
    out.groups_per_row     = shape[1] / group;
    out.code_plane_bytes   = checked_mul(out.rows, out.columns / 2, "affine code plane bytes");
    out.param_plane_offset = out.code_plane_bytes;
    out.param_plane_bytes =
        checked_mul(checked_mul(out.rows, out.groups_per_row, "affine group count"), 4,
                    "affine parameter plane bytes");
    out.encoded_bytes =
        checked_add(out.code_plane_bytes, out.param_plane_bytes, "affine encoded size");
    return out;
}

BlockScaleGeometry block_scale_geometry(NumericFormat format,
                                        std::span<const std::uint64_t> shape) {
    if (format != NumericFormat::NVFP4) {
        throw ArtifactError("blockscale-k16-m128x4-v1 requires NVFP4");
    }
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("blockscale-k16-m128x4-v1 requires a positive rank-two shape");
    }
    if (shape[0] % 128 != 0 || shape[1] % 64 != 0) {
        throw ArtifactError(
            "blockscale-k16-m128x4-v1 requires N divisible by 128 and K divisible by 64");
    }

    BlockScaleGeometry out;
    out.rows             = shape[0];
    out.columns          = shape[1];
    out.groups_per_row   = shape[1] / 16;
    out.k_tiles          = shape[1] / 64;
    const auto elements  = checked_mul(out.rows, out.columns, "NVFP4 element count");
    out.code_plane_bytes = elements / 2;
    out.scale_plane_offset =
        align_up(out.code_plane_bytes, kTensorAlignment, "NVFP4 scale plane offset");
    out.scale_plane_bytes = elements / 16;
    out.weight_divisor_offset =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "NVFP4 weight divisor offset");
    out.encoded_bytes = checked_add(out.weight_divisor_offset, 4, "NVFP4 tensor encoded size");
    return out;
}

} // namespace ninfer::artifact
