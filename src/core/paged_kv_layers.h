#pragma once

// A stack of attention layers whose K/V share one paged pool: per layer a K and a V plane, plus
// their FP16 scale planes when the storage is quantized. Every layer view of one lane reads the
// same block table.

#include "core/layout.h"
#include "core/paged_kv_cache.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer {

// The quantization group of INT8 and the packed lattice codecs, along the head dimension.
inline constexpr std::int32_t kPagedKVQuantGroup = 64;
// The group of the fractional Q4 codec (fq4g32), along the head dimension.
inline constexpr std::int32_t kPagedKVFractionalQ4Group = 32;

struct LayeredPagedKVCacheSpec {
    std::uint32_t layers               = 0;
    std::uint32_t capacity             = 0;
    std::int32_t kv_heads              = 0;
    std::int32_t head_dim              = 0;
    DType dtype                        = DType::BF16;
    std::int32_t quant_group           = 0;
    std::int32_t table_rows            = 1;
    std::uint32_t physical_page_groups = 0;
    bool packed_v                      = false;
    bool rotate_k                      = false;
    bool rotate_v                      = false;
    bool packed_k                      = false;
    bool e8_root                       = false;
    bool fractional_q4                 = false;
    // Per-layer auxiliary planes that share the K/V block table (Qwen4's QSA index keys). Each
    // layer owns one plane per entry; they follow every K/V plane in the pool.
    std::vector<PagedKVPlaneSpec> aux_planes;
};

struct LayeredPagedKVCacheLayout {
    PagedKVPoolLayout pool;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    std::int32_t kv_heads     = 0;
    std::int32_t head_dim     = 0;
    DType dtype               = DType::BF16;
    std::int32_t quant_group  = 0;
    bool packed_v             = false;
    bool rotate_k             = false;
    bool rotate_v             = false;
    bool packed_k             = false;
    bool e8_root              = false;
    bool fractional_q4        = false;
    std::uint32_t aux_planes  = 0;

    [[nodiscard]] std::size_t payload_bytes() const noexcept { return pool.payload_bytes(); }
};

[[nodiscard]] LayeredPagedKVCacheLayout
plan_layered_paged_kv_cache(LayoutBuilder& builder, const LayeredPagedKVCacheSpec& spec);

class LayeredPagedKVCache;

class LayeredPagedKVCacheView {
public:
    LayeredPagedKVCacheView() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] std::uint32_t max_context() const noexcept;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer) const;

private:
    friend class LayeredPagedKVCache;
    LayeredPagedKVCacheView(const LayeredPagedKVCache& cache, Tensor block_table) noexcept;

    const LayeredPagedKVCache* cache_ = nullptr;
    Tensor block_table_;
};

class LayeredPagedKVCache {
public:
    LayeredPagedKVCache(DeviceSpan backing, const LayeredPagedKVCacheLayout& layout);

    LayeredPagedKVCache(const LayeredPagedKVCache&)            = delete;
    LayeredPagedKVCache& operator=(const LayeredPagedKVCache&) = delete;
    LayeredPagedKVCache(LayeredPagedKVCache&&)                 = delete;
    LayeredPagedKVCache& operator=(LayeredPagedKVCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] PagedKVPool& pool() noexcept { return pool_; }

    [[nodiscard]] const PagedKVPool& pool() const noexcept { return pool_; }

    [[nodiscard]] LayeredPagedKVCacheView execution_view(const PagedKVAllocation& allocation) const;

    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer) const;
    // Auxiliary plane `index` of `layer`, addressed through the same block tables.
    [[nodiscard]] const Tensor& aux_plane(std::uint32_t layer, std::uint32_t index) const;

private:
    friend class LayeredPagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer, Tensor block_table) const;

    PagedKVPool pool_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    std::int32_t head_dim_     = 0;
    DType dtype_               = DType::BF16;
    std::int32_t quant_group_  = 0;
    bool packed_v_             = false;
    bool rotate_k_             = false;
    bool rotate_v_             = false;
    bool packed_k_             = false;
    bool e8_root_              = false;
    bool fractional_q4_        = false;
    std::uint32_t aux_planes_  = 0;
};

} // namespace ninfer
