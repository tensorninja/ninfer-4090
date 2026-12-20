// ninfer::ops - causal_swa validation and dispatch.
#include "ninfer/ops/causal_swa.h"

#include "core/layout.h"
#include "ops/gqa_attention_d128/launch.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeadDim        = 128;
constexpr std::int32_t kQHeads         = 32;
constexpr std::int32_t kKVHeads        = 2;
constexpr std::int32_t kMaxBatch       = 8;
constexpr std::int32_t kMaxVerifyWidth = 16;
constexpr float kScale                 = 0.08838834764831845f;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("causal_swa: ") + message); }
}

void require_tensor(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1,
                    std::int32_t n2, std::int32_t n3, const char* name) {
    if (tensor.dtype != dtype || tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 ||
        tensor.ne[3] != n3 || !tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string("causal_swa: invalid ") + name);
    }
}

std::uint32_t max_keys(std::int32_t width) {
    return static_cast<std::uint32_t>(kCausalSwaWindow - 1 + width);
}

void require_domain(std::int32_t batch, std::int32_t width) {
    require(batch >= 1 && batch <= kMaxBatch && width >= 1 &&
                (batch == 1 || width <= kMaxVerifyWidth),
            "unsupported B/W domain");
}

} // namespace

std::size_t causal_swa_workspace_capacity_bytes(std::int32_t batch_size, std::int32_t min_width,
                                                std::int32_t max_width) {
    require(min_width >= 1 && max_width >= min_width, "invalid width interval");
    require_domain(batch_size, max_width);
    std::size_t maximum = 0;
    for (std::int32_t width = min_width; width <= max_width; ++width) {
        const std::int32_t capacity =
            detail::d128::split_capacity(detail::d128::KeySource::Ring, width, max_keys(width));
        if (capacity == 1 && width > kMaxVerifyWidth) { break; }
        WorkspaceLayoutBuilder layout;
        (void)detail::d128::allocate_split_workspace(layout, batch_size, width, capacity);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

namespace {

void require_ring(const CyclicKVCacheLayerView& ring) {
    require(ring.capacity == static_cast<std::uint32_t>(kCausalSwaWindow) &&
                ring.padded_capacity == ring.capacity && ring.num_kv_heads == kKVHeads &&
                ring.head_dim == kHeadDim && ring.lane_capacity >= 1,
            "ring must be capacity 2048, 2 KV heads, head 128");
    require_tensor(ring.k, DType::BF16, kHeadDim, kCausalSwaWindow, kKVHeads, ring.lane_capacity,
                   "ring k");
    require_tensor(ring.v, DType::BF16, kHeadDim, kCausalSwaWindow, kKVHeads, ring.lane_capacity,
                   "ring v");
}

} // namespace

void causal_swa(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                const Tensor& valid_columns, const Tensor& lanes, float scale,
                const CyclicKVCacheLayerView& ring, WorkspaceArena& workspace, Tensor& out,
                cudaStream_t stream) {
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    require_domain(batch, width);
    require(std::isfinite(scale) && std::abs(scale - kScale) <= 1.0e-6f,
            "scale must be 1/sqrt(128)");
    require_tensor(q, DType::BF16, kHeadDim, kQHeads, width, batch, "q");
    require_tensor(out, DType::BF16, kHeadDim, kQHeads, width, batch, "out");
    require_tensor(k, DType::BF16, kHeadDim, kKVHeads, width, batch, "k");
    require_tensor(v, DType::BF16, kHeadDim, kKVHeads, width, batch, "v");
    require_tensor(positions, DType::I32, width, batch, 1, 1, "positions");
    require_tensor(lanes, DType::I32, batch, 1, 1, 1, "lanes");
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, batch, 1, 1, 1, "valid columns");
    }
    require_ring(ring);

    auto scope                = workspace.scope();
    const std::int32_t capacity =
        detail::d128::split_capacity(detail::d128::KeySource::Ring, width, max_keys(width));
    const auto split_workspace =
        detail::d128::allocate_split_workspace(workspace, batch, width, capacity);
    detail::d128::ring_attention(q, k, v, positions, valid_columns, lanes, ring, scale, capacity,
                                 split_workspace, out, stream);
}

std::size_t causal_swa_segmented_workspace_capacity_bytes(std::int32_t max_columns) {
    require(max_columns >= 1, "invalid column interval");
    // The segmented split policy is that of a B=1 call of width N.
    return causal_swa_workspace_capacity_bytes(1, 1, max_columns);
}

void causal_swa_segmented(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& segments,
                          const Tensor& lane, std::int32_t prefix, float scale,
                          const CyclicKVCacheLayerView& ring, WorkspaceArena& workspace,
                          Tensor& out, cudaStream_t stream) {
    const std::int32_t columns = q.ne[2];
    const std::int32_t count   = segments.ne[1];
    require(columns >= 1 && count >= 1 && count <= columns, "invalid N or segment count");
    require(prefix >= 0 && static_cast<std::int64_t>(prefix) + columns <=
                               std::numeric_limits<std::int32_t>::max(),
            "invalid prefix");
    require(std::isfinite(scale) && std::abs(scale - kScale) <= 1.0e-6f,
            "scale must be 1/sqrt(128)");
    require_tensor(q, DType::BF16, kHeadDim, kQHeads, columns, 1, "q");
    require_tensor(out, DType::BF16, kHeadDim, kQHeads, columns, 1, "out");
    require_tensor(k, DType::BF16, kHeadDim, kKVHeads, columns, 1, "k");
    require_tensor(v, DType::BF16, kHeadDim, kKVHeads, columns, 1, "v");
    require_tensor(segments, DType::I32, 2, count, 1, 1, "segments");
    require_tensor(lane, DType::I32, 1, 1, 1, 1, "lane");
    require_ring(ring);

    auto scope = workspace.scope();
    // A column group spans at most the window below its first position plus the call's columns.
    const std::int32_t capacity =
        detail::d128::split_capacity(detail::d128::KeySource::Ring, columns, max_keys(columns));
    const auto split_workspace =
        detail::d128::allocate_split_workspace(workspace, 1, columns, capacity);
    detail::d128::segmented_ring_attention(
        q, k, v, {static_cast<const std::int32_t*>(segments.data), count, prefix}, lane, ring,
        scale, capacity, split_workspace, out, stream);
}

} // namespace ninfer::ops
