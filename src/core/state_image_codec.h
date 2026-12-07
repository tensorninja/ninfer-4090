#pragma once

// Host images of device state: the little-endian field codec continuation images are written in,
// and the segment codecs of the generic state containers (paged KV pools, linear-attention state
// pools, cyclic KV rings, and raw tensors). Every segment opens with its kind and the image format
// version of the family that writes it; a family owns that version and the meaning of its images,
// this codec owns only the byte layout.

#include "core/cyclic_kv_cache.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"

#include <cuda_runtime_api.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
class PinnedTransferBuffer;
} // namespace ninfer

namespace ninfer::state_image {

using Bytes    = std::vector<std::uint8_t>;
using Segments = std::map<std::string, Bytes>;

class Writer {
public:
    void u8(std::uint8_t value) { bytes_.push_back(value); }

    void u32(std::uint32_t value) {
        for (unsigned shift = 0; shift != 32; shift += 8) {
            u8(static_cast<std::uint8_t>(value >> shift));
        }
    }

    void u64(std::uint64_t value) {
        for (unsigned shift = 0; shift != 64; shift += 8) {
            u8(static_cast<std::uint8_t>(value >> shift));
        }
    }

    void i32(std::int32_t value) { u32(std::bit_cast<std::uint32_t>(value)); }

    void f64(double value) { u64(std::bit_cast<std::uint64_t>(value)); }

    void raw(std::span<const std::uint8_t> bytes) {
        bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
    }

    void blob(std::span<const std::uint8_t> bytes) {
        u64(bytes.size());
        raw(bytes);
    }

    void string(std::string_view value) {
        blob(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(value.data()),
                                           value.size()));
    }

    [[nodiscard]] Bytes finish() && { return std::move(bytes_); }

private:
    Bytes bytes_;
};

class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::uint8_t u8();
    [[nodiscard]] std::uint32_t u32();
    [[nodiscard]] std::uint64_t u64();

    [[nodiscard]] std::int32_t i32() { return std::bit_cast<std::int32_t>(u32()); }

    [[nodiscard]] double f64() { return std::bit_cast<double>(u64()); }

    // A u64 element count at most `maximum` whose `element_bytes`-sized elements fit in the rest
    // of the segment.
    [[nodiscard]] std::size_t count(std::size_t maximum, std::uint64_t element_bytes = 1);
    [[nodiscard]] Bytes blob(std::size_t maximum);
    [[nodiscard]] Bytes blob_exact(std::size_t expected);
    void finish() const;

private:
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - cursor_; }

    void require(std::size_t size) const;

    std::span<const std::uint8_t> bytes_;
    std::size_t cursor_ = 0;
};

template <class T>
void write_i32_vector(Writer& out, const std::vector<T>& values) {
    static_assert(sizeof(T) == sizeof(std::int32_t));
    out.u64(values.size());
    for (const T value : values) { out.i32(static_cast<std::int32_t>(value)); }
}

template <class T>
std::vector<T> read_i32_vector(Reader& in,
                               std::size_t maximum = std::numeric_limits<std::size_t>::max()) {
    static_assert(sizeof(T) == sizeof(std::int32_t));
    const std::size_t count = in.count(maximum, sizeof(std::int32_t));
    std::vector<T> out(count);
    for (T& value : out) { value = static_cast<T>(in.i32()); }
    return out;
}

void write_plane_spec(Writer& out, const PagedKVPlaneSpec& spec);
[[nodiscard]] PagedKVPlaneSpec read_plane_spec(Reader& in);

// Whether an image holds a published prompt boundary below its frontier, and where.
struct BoundaryMetadata {
    bool valid             = false;
    std::uint32_t frontier = 0;
};

// Paged KV is emitted as one small descriptor segment plus one segment per plane, rather than as a
// single blob. Keeping a plane in its own segment is what lets the cache's content-addressed
// chunking share bytes with the image published one turn earlier: concatenated into one blob,
// every plane after the first is displaced as soon as an earlier plane grows, and nothing below
// the frontier is ever recognised again.
//
// For a PageMajor pool a plane payload is dense in logical page order, so pages [0, P) are a byte
// prefix of pages [0, P+k) and the whole unchanged prefix is recognised. A HeadMajor payload
// interleaves heads at a stride that grows with the page count, so only its first head keeps its
// offsets; those planes dedup when they are unchanged and otherwise fall back to a private copy.
[[nodiscard]] std::string paged_plane_segment(std::string_view base, std::size_t plane);
[[nodiscard]] std::string paged_descriptor_segment(std::string_view base);
void paged_segment_names(std::string_view base, std::size_t plane_count,
                         std::set<std::string>& out);

// The segment codecs of one image format version.
class Codec {
public:
    explicit constexpr Codec(std::uint32_t version) noexcept : version_(version) {}

    [[nodiscard]] constexpr std::uint32_t version() const noexcept { return version_; }

    void write_header(Writer& out, std::string_view kind) const;
    void read_header(Reader& in, std::string_view kind) const;

    [[nodiscard]] Bytes encode_boundary(std::string_view kind, BoundaryMetadata metadata) const;
    [[nodiscard]] BoundaryMetadata decode_boundary(std::string_view kind,
                                                   std::span<const std::uint8_t> bytes) const;

    void emit_paged(Segments& segments, std::string_view base, PagedKVLogicalImage&& image) const;
    [[nodiscard]] PagedKVLogicalImage decode_paged(const Segments& segments, std::string_view base,
                                                   const PagedKVPool& pool,
                                                   std::uint32_t expected_valid_tokens) const;

    [[nodiscard]] Bytes encode_linear(const LinearAttentionStateImage& image) const;
    // The "linear-state" segment of one pool slot, byte-identical to
    // encode_linear(export_linear_attention_state(pool, slot, ...)). The wire layout is laid out
    // first and every layer's device copy lands directly at its blob offset, so the segment costs
    // one host allocation and one device-to-host pass instead of a per-layer image that is then
    // serialized again.
    [[nodiscard]] Bytes export_linear_segment(const LinearAttentionStatePool& pool,
                                              std::int32_t slot, PinnedTransferBuffer& transfer,
                                              cudaStream_t stream) const;
    [[nodiscard]] LinearAttentionStateImage
    decode_linear(std::span<const std::uint8_t> bytes, const LinearAttentionStatePool& pool) const;

    [[nodiscard]] Bytes encode_cyclic(const CyclicKVCacheImage& image) const;
    [[nodiscard]] CyclicKVCacheImage decode_cyclic(std::span<const std::uint8_t> bytes,
                                                   const CyclicKVCache& cache) const;

    [[nodiscard]] Bytes encode_tensor(std::span<const std::uint8_t> payload) const;
    [[nodiscard]] Bytes decode_tensor(std::span<const std::uint8_t> bytes,
                                      std::size_t expected) const;

private:
    void write_linear_header(Writer& out, const LinearAttentionStatePoolSpec& spec) const;

    std::uint32_t version_;
};

} // namespace ninfer::state_image
