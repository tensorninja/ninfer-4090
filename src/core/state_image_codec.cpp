#include "core/state_image_codec.h"

#include "core/pinned_transfer.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace ninfer::state_image {

std::uint8_t Reader::u8() {
    require(1);
    return bytes_[cursor_++];
}

std::uint32_t Reader::u32() {
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift != 32; shift += 8) {
        value |= static_cast<std::uint32_t>(u8()) << shift;
    }
    return value;
}

std::uint64_t Reader::u64() {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift != 64; shift += 8) {
        value |= static_cast<std::uint64_t>(u8()) << shift;
    }
    return value;
}

std::size_t Reader::count(std::size_t maximum, std::uint64_t element_bytes) {
    const std::uint64_t value = u64();
    if (value > maximum || (element_bytes != 0 && value > remaining() / element_bytes) ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("continuation image container is out of bounds");
    }
    return static_cast<std::size_t>(value);
}

Bytes Reader::blob(std::size_t maximum) {
    const std::size_t size = count(maximum);
    require(size);
    Bytes out(bytes_.begin() + static_cast<std::ptrdiff_t>(cursor_),
              bytes_.begin() + static_cast<std::ptrdiff_t>(cursor_ + size));
    cursor_ += size;
    return out;
}

Bytes Reader::blob_exact(std::size_t expected) {
    const std::size_t size = count(expected);
    if (size != expected) {
        throw std::invalid_argument("continuation image blob has an incompatible extent");
    }
    require(size);
    Bytes out(bytes_.begin() + static_cast<std::ptrdiff_t>(cursor_),
              bytes_.begin() + static_cast<std::ptrdiff_t>(cursor_ + size));
    cursor_ += size;
    return out;
}

void Reader::finish() const {
    if (cursor_ != bytes_.size()) {
        throw std::invalid_argument("continuation image segment has trailing bytes");
    }
}

void Reader::require(std::size_t size) const {
    if (size > remaining()) {
        throw std::invalid_argument("continuation image segment is truncated");
    }
}

std::string paged_plane_segment(std::string_view base, std::size_t plane) {
    char suffix[16];
    std::snprintf(suffix, sizeof(suffix), ".p%03zu", plane);
    return std::string(base) + suffix;
}

std::string paged_descriptor_segment(std::string_view base) { return std::string(base) + ".kv"; }

void paged_segment_names(std::string_view base, std::size_t plane_count,
                         std::set<std::string>& out) {
    out.emplace(paged_descriptor_segment(base));
    for (std::size_t index = 0; index < plane_count; ++index) {
        out.emplace(paged_plane_segment(base, index));
    }
}

void write_plane_spec(Writer& out, const PagedKVPlaneSpec& spec) {
    out.u8(static_cast<std::uint8_t>(spec.dtype));
    out.i32(spec.leading_extent);
    out.i32(spec.head_extent);
    out.u64(spec.alignment);
    out.u32(spec.record_tokens);
}

PagedKVPlaneSpec read_plane_spec(Reader& in) {
    PagedKVPlaneSpec spec{.dtype          = static_cast<DType>(in.u8()),
                          .leading_extent = in.i32(),
                          .head_extent    = in.i32(),
                          .alignment      = static_cast<std::size_t>(in.u64())};
    spec.record_tokens = in.u32();
    return spec;
}

void Codec::write_header(Writer& out, std::string_view kind) const {
    out.string(kind);
    out.u32(version_);
}

void Codec::read_header(Reader& in, std::string_view kind) const {
    const Bytes encoded = in.blob_exact(kind.size());
    if (encoded.size() != kind.size() ||
        !std::equal(encoded.begin(), encoded.end(), kind.begin()) || in.u32() != version_) {
        throw std::invalid_argument("continuation image segment has an incompatible header");
    }
}

Bytes Codec::encode_boundary(std::string_view kind, BoundaryMetadata metadata) const {
    Writer out;
    write_header(out, kind);
    out.u8(metadata.valid ? 1 : 0);
    out.u32(metadata.frontier);
    return std::move(out).finish();
}

BoundaryMetadata Codec::decode_boundary(std::string_view kind,
                                        std::span<const std::uint8_t> bytes) const {
    Reader in(bytes);
    read_header(in, kind);
    const std::uint8_t valid = in.u8();
    if (valid > 1) { throw std::invalid_argument("continuation boundary validity is invalid"); }
    BoundaryMetadata out{.valid = valid != 0, .frontier = in.u32()};
    in.finish();
    if (!out.valid && out.frontier != 0) {
        throw std::invalid_argument("invalid continuation boundary has a nonzero frontier");
    }
    return out;
}

void Codec::emit_paged(Segments& segments, std::string_view base,
                       PagedKVLogicalImage&& image) const {
    Writer out;
    write_header(out, "paged-kv");
    out.u32(image.valid_tokens);
    out.u8(static_cast<std::uint8_t>(image.plane_order));
    out.u64(image.planes.size());
    for (const auto& spec : image.planes) { write_plane_spec(out, spec); }
    out.u64(image.payloads.size());
    for (const auto& payload : image.payloads) { out.u64(payload.size()); }
    segments.emplace(paged_descriptor_segment(base), std::move(out).finish());
    for (std::size_t index = 0; index < image.payloads.size(); ++index) {
        segments.emplace(paged_plane_segment(base, index), std::move(image.payloads[index]));
    }
}

PagedKVLogicalImage Codec::decode_paged(const Segments& segments, std::string_view base,
                                        const PagedKVPool& pool,
                                        std::uint32_t expected_valid_tokens) const {
    const auto descriptor = segments.find(paged_descriptor_segment(base));
    if (descriptor == segments.end()) {
        throw std::invalid_argument("paged KV image is missing its descriptor");
    }
    Reader in(descriptor->second);
    read_header(in, "paged-kv");
    PagedKVLogicalImage out;
    out.valid_tokens = in.u32();
    if (out.valid_tokens != expected_valid_tokens) {
        throw std::invalid_argument("paged KV image has an incompatible token extent");
    }
    const std::uint8_t order = in.u8();
    if (order > static_cast<std::uint8_t>(PagedKVPlaneOrder::HeadMajor)) {
        throw std::invalid_argument("paged KV image has an invalid plane order");
    }
    out.plane_order = static_cast<PagedKVPlaneOrder>(order);
    if (out.plane_order != pool.plane_order()) {
        throw std::invalid_argument("paged KV image plane order differs from pool");
    }
    out.planes.resize(in.count(pool.plane_count()));
    if (out.planes.size() != pool.plane_count()) {
        throw std::invalid_argument("paged KV image has an incompatible plane inventory");
    }
    for (std::size_t index = 0; index < out.planes.size(); ++index) {
        out.planes[index]                = read_plane_spec(in);
        const Tensor& plane              = pool.plane(index);
        const PagedKVPlaneSpec& expected = pool.plane_spec(index);
        const std::int32_t heads =
            out.plane_order == PagedKVPlaneOrder::PageMajor ? plane.ne[2] : plane.ne[3];
        if (out.planes[index].dtype != plane.dtype ||
            out.planes[index].leading_extent != plane.ne[0] ||
            out.planes[index].head_extent != heads ||
            out.planes[index].alignment != expected.alignment ||
            out.planes[index].record_tokens != expected.record_tokens) {
            throw std::invalid_argument("paged KV image plane geometry differs from pool");
        }
    }
    const std::size_t payload_count = in.count(pool.plane_count());
    if (payload_count != pool.plane_count()) {
        throw std::invalid_argument("paged KV image has an incompatible payload inventory");
    }
    std::vector<std::uint64_t> declared(payload_count);
    for (auto& size : declared) { size = in.u64(); }
    in.finish();

    const std::size_t pages =
        expected_valid_tokens == 0 ? 0 : 1U + (expected_valid_tokens - 1U) / kPagedKVPageSize;
    out.payloads.resize(payload_count);
    for (std::size_t index = 0; index < payload_count; ++index) {
        const Tensor& plane = pool.plane(index);
        const std::size_t page_bytes =
            out.plane_order == PagedKVPlaneOrder::PageMajor
                ? static_cast<std::size_t>(plane.nb[3])
                : static_cast<std::size_t>(plane.nb[2]) * static_cast<std::size_t>(plane.ne[3]);
        if (pages != 0 && page_bytes > std::numeric_limits<std::size_t>::max() / pages) {
            throw std::invalid_argument("paged KV image payload extent overflows size_t");
        }
        const std::size_t expected_bytes = page_bytes * pages;
        const auto payload               = segments.find(paged_plane_segment(base, index));
        if (payload == segments.end() || payload->second.size() != expected_bytes ||
            declared[index] != expected_bytes) {
            throw std::invalid_argument("paged KV plane payload is missing or missized");
        }
        out.payloads[index] = payload->second;
    }
    if (out.planes.size() != out.payloads.size()) {
        throw std::invalid_argument("paged KV image has inconsistent planes");
    }
    return out;
}

void Codec::write_linear_header(Writer& out, const LinearAttentionStatePoolSpec& spec) const {
    write_header(out, "linear-state");
    out.u32(spec.layers);
    out.i32(spec.conv_channels);
    out.i32(spec.conv_width);
    out.i32(spec.value_heads);
    out.i32(spec.value_head_dim);
    out.i32(spec.key_head_dim);
    out.u8(static_cast<std::uint8_t>(spec.conv_dtype));
}

Bytes Codec::encode_linear(const LinearAttentionStateImage& image) const {
    Writer out;
    write_linear_header(out, LinearAttentionStatePoolSpec{
                                 .layers         = image.layers,
                                 .conv_channels  = image.conv_channels,
                                 .conv_width     = image.conv_width,
                                 .value_heads    = image.value_heads,
                                 .value_head_dim = image.value_head_dim,
                                 .key_head_dim   = image.key_head_dim,
                                 .conv_dtype     = image.conv_dtype,
                             });
    out.u64(image.conv.size());
    for (const auto& payload : image.conv) { out.blob(payload); }
    out.u64(image.recurrent.size());
    for (const auto& payload : image.recurrent) { out.blob(payload); }
    return std::move(out).finish();
}

Bytes Codec::export_linear_segment(const LinearAttentionStatePool& pool, std::int32_t slot,
                                   PinnedTransferBuffer& transfer, cudaStream_t stream) const {
    const std::uint32_t layers = pool.layer_count();
    Writer header;
    write_linear_header(header, pool.spec);
    Bytes out                      = std::move(header).finish();
    const std::size_t header_bytes = out.size();
    std::size_t total              = header_bytes + 2 * sizeof(std::uint64_t);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        total += sizeof(std::uint64_t) + pool.conv_slot(layer, slot).bytes();
        total += sizeof(std::uint64_t) + pool.recurrent_slot(layer, slot).bytes();
    }
    out.resize(total);
    std::size_t cursor = header_bytes;
    const auto put_u64 = [&](std::uint64_t value) {
        for (unsigned shift = 0; shift != 64; shift += 8) {
            out[cursor++] = static_cast<std::uint8_t>(value >> shift);
        }
    };
    std::vector<DeviceToHostTransfer> copies;
    copies.reserve(2 * static_cast<std::size_t>(layers));
    const auto emit_slots = [&](auto&& slot_tensor) {
        put_u64(layers);
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            const Tensor source = slot_tensor(layer);
            if (!source.is_contiguous()) {
                throw std::logic_error("linear attention state slot is not contiguous");
            }
            put_u64(source.bytes());
            copies.push_back({&out, cursor, source.data, source.bytes()});
            cursor += source.bytes();
        }
    };
    emit_slots([&](std::uint32_t layer) { return pool.conv_slot(layer, slot); });
    emit_slots([&](std::uint32_t layer) { return pool.recurrent_slot(layer, slot); });
    if (cursor != out.size()) { throw std::logic_error("linear-state segment layout mismatch"); }
    transfer.copy_device_to_host(copies, stream);
    return out;
}

LinearAttentionStateImage Codec::decode_linear(std::span<const std::uint8_t> bytes,
                                               const LinearAttentionStatePool& pool) const {
    Reader in(bytes);
    read_header(in, "linear-state");
    LinearAttentionStateImage out;
    out.layers         = in.u32();
    out.conv_channels  = in.i32();
    out.conv_width     = in.i32();
    out.value_heads    = in.i32();
    out.value_head_dim = in.i32();
    out.key_head_dim   = in.i32();
    out.conv_dtype     = static_cast<DType>(in.u8());
    if (out.layers != pool.layer_count() || out.conv_channels != pool.spec.conv_channels ||
        out.conv_width != pool.spec.conv_width || out.value_heads != pool.spec.value_heads ||
        out.value_head_dim != pool.spec.value_head_dim ||
        out.key_head_dim != pool.spec.key_head_dim || out.conv_dtype != pool.spec.conv_dtype) {
        throw std::invalid_argument("linear state image geometry differs from pool");
    }
    out.conv.resize(in.count(out.layers));
    if (out.conv.size() != out.layers) {
        throw std::invalid_argument("linear state image has an incompatible layer inventory");
    }
    for (std::uint32_t layer = 0; layer < out.layers; ++layer) {
        out.conv[layer] = in.blob_exact(pool.conv_slot(layer, 0).bytes());
    }
    out.recurrent.resize(in.count(out.layers));
    if (out.recurrent.size() != out.layers) {
        throw std::invalid_argument("linear state image has an incompatible layer inventory");
    }
    for (std::uint32_t layer = 0; layer < out.layers; ++layer) {
        out.recurrent[layer] = in.blob_exact(pool.recurrent_slot(layer, 0).bytes());
    }
    in.finish();
    if (out.layers != out.conv.size() || out.layers != out.recurrent.size()) {
        throw std::invalid_argument("linear state image has inconsistent layers");
    }
    return out;
}

Bytes Codec::encode_cyclic(const CyclicKVCacheImage& image) const {
    Writer out;
    write_header(out, "cyclic-kv");
    out.u32(image.layers);
    out.u32(image.capacity);
    out.u32(image.padded_capacity);
    out.i32(image.num_kv_heads);
    out.i32(image.head_dim);
    out.u64(image.k.size());
    for (const auto& payload : image.k) { out.blob(payload); }
    out.u64(image.v.size());
    for (const auto& payload : image.v) { out.blob(payload); }
    return std::move(out).finish();
}

CyclicKVCacheImage Codec::decode_cyclic(std::span<const std::uint8_t> bytes,
                                        const CyclicKVCache& cache) const {
    Reader in(bytes);
    read_header(in, "cyclic-kv");
    CyclicKVCacheImage out;
    out.layers          = in.u32();
    out.capacity        = in.u32();
    out.padded_capacity = in.u32();
    out.num_kv_heads    = in.i32();
    out.head_dim        = in.i32();
    if (out.layers != cache.layer_count() || out.capacity != cache.capacity() ||
        out.padded_capacity != cache.padded_capacity() ||
        out.num_kv_heads != cache.num_kv_heads() || out.head_dim != cache.head_dim()) {
        throw std::invalid_argument("cyclic KV image geometry differs from cache");
    }
    out.k.resize(in.count(out.layers));
    if (out.k.size() != out.layers) {
        throw std::invalid_argument("cyclic KV image has an incompatible layer inventory");
    }
    for (std::uint32_t layer = 0; layer < out.layers; ++layer) {
        out.k[layer] = in.blob_exact(cache.layer_view(layer).k.slice(3, 0, 1).bytes());
    }
    out.v.resize(in.count(out.layers));
    if (out.v.size() != out.layers) {
        throw std::invalid_argument("cyclic KV image has an incompatible layer inventory");
    }
    for (std::uint32_t layer = 0; layer < out.layers; ++layer) {
        out.v[layer] = in.blob_exact(cache.layer_view(layer).v.slice(3, 0, 1).bytes());
    }
    in.finish();
    if (out.layers != out.k.size() || out.layers != out.v.size()) {
        throw std::invalid_argument("cyclic KV image has inconsistent layers");
    }
    return out;
}

Bytes Codec::encode_tensor(std::span<const std::uint8_t> payload) const {
    Writer out;
    write_header(out, "tensor");
    out.blob(payload);
    return std::move(out).finish();
}

Bytes Codec::decode_tensor(std::span<const std::uint8_t> bytes, std::size_t expected) const {
    Reader in(bytes);
    read_header(in, "tensor");
    Bytes out = in.blob_exact(expected);
    in.finish();
    if (out.size() != expected) {
        throw std::invalid_argument("continuation tensor has an incompatible extent");
    }
    return out;
}

} // namespace ninfer::state_image
