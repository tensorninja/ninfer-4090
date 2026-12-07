#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer {

class PinnedTransferBuffer;

struct LinearAttentionStatePoolSpec {
    std::uint32_t layers        = 0;
    std::int32_t conv_channels  = 0;
    std::int32_t conv_width     = 0;
    std::int32_t value_heads    = 0;
    std::int32_t value_head_dim = 0;
    std::int32_t key_head_dim   = 0;
    std::int32_t slot_count     = 1;
    DType conv_dtype            = DType::BF16;
};

struct LinearAttentionStatePoolLayout {
    LinearAttentionStatePoolSpec spec;
    std::vector<LayoutRegion> conv;
    std::vector<LayoutRegion> recurrent;

    [[nodiscard]] std::size_t payload_bytes() const noexcept {
        std::size_t sum = 0;
        for (const auto& r : conv) { sum += r.bytes; }
        for (const auto& r : recurrent) { sum += r.bytes; }
        return sum;
    }
};

struct LinearAttentionStateAllLayersView {
    Tensor conv_layer0;
    Tensor recurrent_layer0;
    std::int64_t conv_layer_stride_bytes      = 0;
    std::int64_t recurrent_layer_stride_bytes = 0;
    LinearAttentionStatePoolSpec spec;
};

// Canonical single-slot image. slot_count is intentionally absent because lane numbering and pool
// capacity are allocation details, not continuation compatibility.
struct LinearAttentionStateImage {
    std::uint32_t layers        = 0;
    std::int32_t conv_channels  = 0;
    std::int32_t conv_width     = 0;
    std::int32_t value_heads    = 0;
    std::int32_t value_head_dim = 0;
    std::int32_t key_head_dim   = 0;
    DType conv_dtype            = DType::BF16;
    std::vector<std::vector<std::uint8_t>> conv;
    std::vector<std::vector<std::uint8_t>> recurrent;
};

[[nodiscard]] LinearAttentionStatePoolLayout
plan_linear_attention_state_pool(LayoutBuilder& builder, const LinearAttentionStatePoolSpec& spec);

/**
 * Fixed-capacity physical storage for model-level Linear Attention state images.
 *
 * One logical slot selects the same frontier across every layer's convolution and recurrent
 * component. The pool owns no slot roles, validity, request metadata, allocation policy, or CUDA
 * stream. Construction binds caller-owned backing without mutating it.
 */
struct LinearAttentionStatePool {
    std::vector<Tensor> conv;
    std::vector<Tensor> recurrent;
    LinearAttentionStatePoolSpec spec;

    LinearAttentionStatePool() = default;
    LinearAttentionStatePool(DeviceSpan backing, const LinearAttentionStatePoolLayout& layout);

    [[nodiscard]] std::uint32_t layer_count() const noexcept;
    [[nodiscard]] std::int32_t slot_count() const noexcept;
    [[nodiscard]] std::int64_t conv_slot_stride_elements() const noexcept;
    [[nodiscard]] std::int64_t recurrent_slot_stride_elements() const noexcept;
    [[nodiscard]] LinearAttentionStateAllLayersView all_layers_view() const;
    [[nodiscard]] Tensor conv_slot(std::uint32_t layer, std::int32_t slot) const;
    [[nodiscard]] Tensor recurrent_slot(std::uint32_t layer, std::int32_t slot) const;

    void copy_slot(std::int32_t src, std::int32_t dst, cudaStream_t stream = nullptr);
    void zero_slot(std::int32_t slot, cudaStream_t stream = nullptr);
};

[[nodiscard]] LinearAttentionStateImage
export_linear_attention_state(const LinearAttentionStatePool& pool, std::int32_t slot,
                               cudaStream_t stream = nullptr);
[[nodiscard]] LinearAttentionStateImage
export_linear_attention_state(const LinearAttentionStatePool& pool, std::int32_t slot,
                              PinnedTransferBuffer& transfer, cudaStream_t stream = nullptr);
void import_linear_attention_state(LinearAttentionStatePool& pool, std::int32_t slot,
                                    const LinearAttentionStateImage& image,
                                    cudaStream_t stream = nullptr);
void import_linear_attention_state(LinearAttentionStatePool& pool, std::int32_t slot,
                                   const LinearAttentionStateImage& image,
                                   PinnedTransferBuffer& transfer, cudaStream_t stream = nullptr);

/**
 * Maps a stable request lane to its two state slots in a pool of `2 * max_concurrency`: the
 * current state and the turn checkpoint that a later turn restores.
 */
struct LaneStateSlots {
    [[nodiscard]] static std::int32_t state_slot_count(std::uint32_t max_concurrency) {
        if (max_concurrency == 0 ||
            max_concurrency >
                static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max() / 2)) {
            throw std::invalid_argument("Linear Attention lane concurrency is invalid");
        }
        return static_cast<std::int32_t>(2U * max_concurrency);
    }

    [[nodiscard]] static std::int32_t current_state_slot(std::uint32_t lane,
                                                         std::uint32_t max_concurrency) {
        if (lane >= max_concurrency) {
            throw std::out_of_range("Linear Attention lane is out of range");
        }
        return static_cast<std::int32_t>(lane);
    }

    [[nodiscard]] static std::int32_t turn_checkpoint_state_slot(std::uint32_t lane,
                                                                 std::uint32_t max_concurrency) {
        return static_cast<std::int32_t>(max_concurrency) +
               current_state_slot(lane, max_concurrency);
    }
};

} // namespace ninfer
