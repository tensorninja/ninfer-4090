#pragma once

// A dense host image of fixed per-lane device state that lives in strided runs: each piece is
// `height` rows of `width` bytes, `device_pitch` apart on the device and `host_pitch` apart in the
// image from `offset`. A family lists its lane's pieces once; these copy the whole list between
// the device and a host byte vector (through a pinned staging buffer) or a buffer the device can
// address directly (pinned host or device memory, one 2D copy per piece).

#include "core/device.h"
#include "core/pinned_transfer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer {

struct StatePiece {
    std::uint8_t* device     = nullptr;
    std::size_t device_pitch = 0;
    std::size_t offset       = 0;
    std::size_t host_pitch   = 0;
    std::size_t width        = 0;
    std::size_t height       = 0;
    // A family-defined class, so a buffer copy can move one class of pieces at a time.
    std::uint8_t group = 0;
};

// The image extent the pieces cover, checked to tile [0, bytes) without gaps in row order.
[[nodiscard]] inline std::size_t state_pieces_end(std::span<const StatePiece> pieces) noexcept {
    std::size_t end = 0;
    for (const StatePiece& piece : pieces) {
        if (piece.height != 0) {
            end = std::max(end, piece.offset + (piece.height - 1) * piece.host_pitch + piece.width);
        }
    }
    return end;
}

inline void pieces_to_bytes(std::span<const StatePiece> pieces, std::vector<std::uint8_t>& out,
                            PinnedTransferBuffer& transfer, cudaStream_t stream) {
    if (state_pieces_end(pieces) > out.size()) {
        throw std::invalid_argument("state pieces exceed their host image");
    }
    std::vector<DeviceToHostTransfer> copies;
    for (const StatePiece& piece : pieces) {
        for (std::size_t row = 0; row < piece.height; ++row) {
            copies.push_back({&out, piece.offset + row * piece.host_pitch,
                              piece.device + row * piece.device_pitch, piece.width});
        }
    }
    transfer.copy_device_to_host(copies, stream);
}

inline void bytes_to_pieces(std::span<const StatePiece> pieces, const std::vector<std::uint8_t>& in,
                            PinnedTransferBuffer& transfer, cudaStream_t stream) {
    if (state_pieces_end(pieces) > in.size()) {
        throw std::invalid_argument("state pieces exceed their host image");
    }
    std::vector<HostToDeviceTransfer> copies;
    for (const StatePiece& piece : pieces) {
        for (std::size_t row = 0; row < piece.height; ++row) {
            copies.push_back({piece.device + row * piece.device_pitch, &in,
                              piece.offset + row * piece.host_pitch, piece.width});
        }
    }
    transfer.copy_host_to_device(copies, stream);
}

// Asynchronous copies between the device runs and a directly addressable image buffer; `group`
// selects one class of pieces.
inline void pieces_to_buffer(std::span<const StatePiece> pieces, void* buffer, cudaStream_t stream,
                             std::optional<std::uint8_t> group = std::nullopt) {
    auto* base = static_cast<std::uint8_t*>(buffer);
    for (const StatePiece& piece : pieces) {
        if (group && piece.group != *group) { continue; }
        CUDA_CHECK(cudaMemcpy2DAsync(base + piece.offset, piece.host_pitch, piece.device,
                                     piece.device_pitch, piece.width, piece.height,
                                     cudaMemcpyDefault, stream));
    }
}

inline void buffer_to_pieces(std::span<const StatePiece> pieces, const void* buffer,
                             cudaStream_t stream) {
    const auto* base = static_cast<const std::uint8_t*>(buffer);
    for (const StatePiece& piece : pieces) {
        CUDA_CHECK(cudaMemcpy2DAsync(piece.device, piece.device_pitch, base + piece.offset,
                                     piece.host_pitch, piece.width, piece.height,
                                     cudaMemcpyDefault, stream));
    }
}

} // namespace ninfer
