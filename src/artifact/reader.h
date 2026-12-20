#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "artifact/sha256.h"

namespace ninfer::artifact {

class ArtifactError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class NumericFormat {
    BF16,
    FP32,
    I32,
    Q4G64_F16S,
    Q5G64_F16S,
    Q6G64_F16S,
    W8G32_F16S,
    NL4B256_F16S,
    Q4G256_F16SO,
    Q4G32_F16SM,
    NVFP4,
    E2M1,
    E4M3FN,
    UE8M0,
};

enum class StorageLayout {
    ContiguousLeV1,
    RowSplitK128V1,
    RowRecordK128V1,
    SuperBlockK256V1,
    AffineN8K128V1,
    AffineRowV1,
    BlockScaleK16M128x4V1,
    ExpertPlaneRowMajorV1,
};

enum class ResourceEncoding {
    RawBytesV1,
};

std::string_view format_name(NumericFormat format) noexcept;
std::string_view layout_name(StorageLayout layout) noexcept;
std::string_view encoding_name(ResourceEncoding encoding) noexcept;

std::uint64_t tensor_alignment(StorageLayout layout) noexcept;
std::uint64_t resource_alignment(ResourceEncoding encoding) noexcept;
std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape);

struct RowSplitGeometry {
    std::uint64_t rows                 = 0;
    std::uint64_t columns              = 0;
    std::uint64_t padded_columns       = 0;
    std::uint64_t group_size           = 0;
    std::uint64_t groups_per_row       = 0;
    std::uint64_t low_bytes_per_group  = 0;
    std::uint64_t high_bytes_per_group = 0;
    std::uint64_t low_plane_bytes      = 0;
    std::uint64_t high_plane_offset    = 0;
    std::uint64_t high_plane_bytes     = 0;
    std::uint64_t scale_plane_offset   = 0;
    std::uint64_t scale_plane_bytes    = 0;
    std::uint64_t encoded_bytes        = 0;
};

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

// row-record-k128-v1: N adjacent [128 codes | binary16 scales] records of a Q4G64_F16S or
// W8G32_F16S [N,128] table (storage-layouts.md section 3.8). Row r starts at r * record_bytes.
struct RowRecordGeometry {
    std::uint64_t rows          = 0;
    std::uint64_t code_bytes    = 0;
    std::uint64_t record_bytes  = 0;
    std::uint64_t encoded_bytes = 0;
};

RowRecordGeometry row_record_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

// superblock-k256-v1: a [N,K] super-block format, K a multiple of 256 (storage-layouts.md
// section 4): the packed 4-bit code plane, then at the next 256-byte boundary one 8-byte
// record per super-block (binary16 super-scale, eight 6-bit sub-scale words).
struct SuperBlockGeometry {
    std::uint64_t rows                = 0;
    std::uint64_t columns             = 0;
    std::uint64_t blocks_per_row      = 0;
    std::uint64_t code_plane_bytes    = 0;
    std::uint64_t scale_plane_offset  = 0;
    std::uint64_t scale_plane_bytes   = 0;
    std::uint64_t encoded_bytes       = 0;
};

inline constexpr std::uint64_t kSuperBlockSize        = 256;
inline constexpr std::uint64_t kSuperBlockRecordBytes = 8;

SuperBlockGeometry superblock_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

// affine-n8-k128-v1 and affine-row-v1 (storage-layouts.md section 7): a Q4G256_F16SO or
// Q4G32_F16SM [N,K] matrix stored as its N*K/2 code bytes, then immediately its binary16
// (scale, offset or minimum) pairs, one pair per row group. The N8K128 layout tiles codes as
// [N/8,K/128,8,4,4,4] and pairs as [N/8,K/G,8,2]; the row layout keeps codes [N,K/2] and pairs
// [N,K/G,2] so one row is two contiguous spans.
struct AffineGeometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t group_size         = 0;
    std::uint64_t groups_per_row     = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t param_plane_offset = 0;
    std::uint64_t param_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};

AffineGeometry affine_geometry(StorageLayout layout, NumericFormat format,
                               std::span<const std::uint64_t> shape);

struct BlockScaleGeometry {
    std::uint64_t rows                  = 0;
    std::uint64_t columns               = 0;
    std::uint64_t groups_per_row        = 0;
    std::uint64_t k_tiles               = 0;
    std::uint64_t code_plane_bytes      = 0;
    std::uint64_t scale_plane_offset    = 0;
    std::uint64_t scale_plane_bytes     = 0;
    std::uint64_t weight_divisor_offset = 0;
    std::uint64_t encoded_bytes         = 0;
};

BlockScaleGeometry block_scale_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

struct TensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> shape;
    NumericFormat format;
    StorageLayout layout;
    std::uint64_t offset;
    std::uint64_t bytes;
};

struct ResourceDescriptor {
    std::string name;
    ResourceEncoding encoding;
    std::uint64_t offset;
    std::uint64_t bytes;
};

using ObjectDescriptor = std::variant<TensorDescriptor, ResourceDescriptor>;

std::string_view object_name(const ObjectDescriptor& object) noexcept;
std::uint64_t object_offset(const ObjectDescriptor& object) noexcept;
std::uint64_t object_bytes(const ObjectDescriptor& object) noexcept;

struct PayloadSpan {
    std::uint64_t absolute_offset;
    std::span<const std::byte> data;
};

struct ArtifactIdentity {
    std::string model_id;
    std::string weights_id;

    bool operator==(const ArtifactIdentity&) const = default;
};

enum class FingerprintProgressPhase {
    Scan,
    CacheHit,
};

using FingerprintProgress = std::function<void(FingerprintProgressPhase phase,
                                               std::uint64_t completed_bytes,
                                               std::uint64_t total_bytes)>;

struct FingerprintCacheOptions {
    std::filesystem::path directory;
    std::string cache_namespace;
};

class Reader {
public:
    static constexpr std::size_t direct_io_alignment = 4096;

    explicit Reader(const std::filesystem::path& path,
                    FingerprintCacheOptions fingerprint_cache = {},
                    FingerprintProgress fingerprint_progress = {});
    ~Reader();

    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    const ArtifactIdentity& identity() const noexcept;
    const std::vector<ObjectDescriptor>& objects() const noexcept;
    const ObjectDescriptor* find(std::string_view name) const noexcept;

    std::uint64_t file_bytes() const noexcept;
    std::uint64_t payload_offset() const noexcept;
    const Sha256Digest& content_fingerprint() const noexcept;
    PayloadSpan payload(const ObjectDescriptor& object) const;
    PayloadSpan payload(std::string_view name) const;
    std::size_t read_direct(std::uint64_t absolute_offset, std::span<std::byte> destination) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
