#include "core/paged_kv_layers.h"

#include <stdexcept>

namespace ninfer {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

} // namespace

LayeredPagedKVCacheLayout plan_layered_paged_kv_cache(LayoutBuilder& builder,
                                                      const LayeredPagedKVCacheSpec& spec) {
    const std::int32_t head_dim    = spec.head_dim;
    const std::int32_t quant_group = spec.quant_group;
    if (spec.layers == 0 || spec.capacity == 0 || spec.kv_heads <= 0 || head_dim <= 0 ||
        spec.table_rows <= 0) {
        throw std::invalid_argument("Paged KV cache dimensions must be positive");
    }
    const bool quantized = spec.dtype == DType::I8;
    const std::int32_t expected_group =
        spec.fractional_q4 ? kPagedKVFractionalQ4Group : kPagedKVQuantGroup;
    if ((!quantized && (spec.dtype != DType::BF16 || quant_group != 0)) ||
        (quantized && (quant_group != expected_group || head_dim % quant_group != 0))) {
        throw std::invalid_argument("Paged KV cache dtype or quantization is invalid");
    }
    if (spec.fractional_q4 && (!quantized || spec.packed_v || spec.rotate_k || spec.rotate_v ||
                               spec.packed_k || spec.e8_root)) {
        throw std::invalid_argument("Fractional Q4 KV excludes the other packed codecs");
    }
    if ((spec.packed_v || spec.rotate_k || spec.rotate_v || spec.packed_k || spec.e8_root) &&
        !quantized) {
        throw std::invalid_argument("Packed or rotated KV requires quantized storage");
    }
    if (spec.rotate_v && !spec.packed_v) {
        throw std::invalid_argument("Rotated V requires packed V4 storage");
    }

    const std::uint32_t logical_pages = page_count(spec.capacity);
    if (spec.physical_page_groups < logical_pages) {
        throw std::invalid_argument("Paged KV physical pages are below logical capacity");
    }

    PagedKVPoolSpec pool_spec;
    pool_spec.page_group_count      = spec.physical_page_groups;
    pool_spec.logical_page_capacity = logical_pages;
    pool_spec.table_rows            = spec.table_rows;
    pool_spec.planes.reserve(static_cast<std::size_t>(spec.layers) * (quantized ? 4ULL : 2ULL));
    for (std::uint32_t layer = 0; layer < spec.layers; ++layer) {
        const bool fq4 = spec.fractional_q4;
        const std::int32_t k_head_extent =
            spec.e8_root ? head_dim / 4 : ((spec.packed_k || fq4) ? head_dim / 2 : head_dim);
        const std::int32_t v_head_extent = (spec.packed_v || fq4) ? head_dim / 2 : head_dim;
        const DType k_plane_dtype = (spec.packed_k || spec.e8_root || fq4) ? DType::U8 : spec.dtype;
        const DType v_plane_dtype = (spec.packed_v || fq4) ? DType::U8 : spec.dtype;
        pool_spec.planes.push_back({k_plane_dtype, k_head_extent, spec.kv_heads, 256});
        pool_spec.planes.push_back({v_plane_dtype, v_head_extent, spec.kv_heads, 256});
        if (quantized) {
            // fq4g32 stores a (scale, offset) FP16 pair per group.
            const std::int32_t scale_extent = (fq4 ? 2 : 1) * (head_dim / quant_group);
            pool_spec.planes.push_back({DType::FP16, scale_extent, spec.kv_heads, 256});
            pool_spec.planes.push_back({DType::FP16, scale_extent, spec.kv_heads, 256});
        }
    }
    for (std::uint32_t layer = 0; layer < spec.layers; ++layer) {
        for (const PagedKVPlaneSpec& aux : spec.aux_planes) {
            if (aux.leading_extent <= 0 || aux.head_extent <= 0) {
                throw std::invalid_argument("Paged KV auxiliary plane extents must be positive");
            }
            pool_spec.planes.push_back(aux);
        }
    }
    return LayeredPagedKVCacheLayout{
        .pool          = plan_paged_kv_pool(builder, pool_spec),
        .layers        = spec.layers,
        .max_context   = spec.capacity,
        .kv_heads      = spec.kv_heads,
        .head_dim      = head_dim,
        .dtype         = spec.dtype,
        .quant_group   = quant_group,
        .packed_v      = spec.packed_v,
        .rotate_k      = spec.rotate_k,
        .rotate_v      = spec.rotate_v,
        .packed_k      = spec.packed_k,
        .e8_root       = spec.e8_root,
        .fractional_q4 = spec.fractional_q4,
        .aux_planes    = static_cast<std::uint32_t>(spec.aux_planes.size()),
    };
}

LayeredPagedKVCache::LayeredPagedKVCache(DeviceSpan backing,
                                         const LayeredPagedKVCacheLayout& layout)
    : pool_(backing, layout.pool), layers_(layout.layers), max_context_(layout.max_context),
      kv_heads_(layout.kv_heads), head_dim_(layout.head_dim), dtype_(layout.dtype),
      quant_group_(layout.quant_group), packed_v_(layout.packed_v), rotate_k_(layout.rotate_k),
      rotate_v_(layout.rotate_v), packed_k_(layout.packed_k), e8_root_(layout.e8_root),
      fractional_q4_(layout.fractional_q4), aux_planes_(layout.aux_planes) {}

const Tensor& LayeredPagedKVCache::aux_plane(std::uint32_t layer, std::uint32_t index) const {
    if (layer >= layers_ || index >= aux_planes_) {
        throw std::out_of_range("Paged KV auxiliary plane is out of range");
    }
    const std::size_t stride = dtype_ == DType::I8 ? 4ULL : 2ULL;
    return pool_.plane(static_cast<std::size_t>(layers_) * stride +
                       static_cast<std::size_t>(layer) * aux_planes_ + index);
}

LayeredPagedKVCacheView::LayeredPagedKVCacheView(const LayeredPagedKVCache& cache,
                                                 Tensor block_table) noexcept
    : cache_(&cache), block_table_(block_table) {}

std::uint32_t LayeredPagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView LayeredPagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    return cache_->layer_view(layer, block_table_);
}

LayeredPagedKVCacheView
LayeredPagedKVCache::execution_view(const PagedKVAllocation& allocation) const {
    if (!allocation.belongs_to(pool_)) {
        throw std::invalid_argument("Paged KV allocation belongs to another cache pool");
    }
    return LayeredPagedKVCacheView(*this, allocation.block_table());
}

PagedKVLayerView LayeredPagedKVCache::layer_view(std::uint32_t layer, Tensor block_table) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    const bool quantized     = dtype_ == DType::I8;
    const std::size_t stride = quantized ? 4ULL : 2ULL;
    const std::size_t base   = static_cast<std::size_t>(layer) * stride;
    return PagedKVLayerView{
        .k_pages       = pool_.plane(base),
        .v_pages       = pool_.plane(base + 1),
        .k_scale_pages = quantized ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages = quantized ? pool_.plane(base + 3) : Tensor(),
        .block_table   = block_table,
        .head_dim      = head_dim_,
        .num_kv_heads  = kv_heads_,
        .dtype         = dtype_,
        .quant_group   = quant_group_,
        .packed_v      = packed_v_,
        .rotate_k      = rotate_k_,
        .rotate_v      = rotate_v_,
        .packed_k      = packed_k_,
        .e8_root       = e8_root_,
        .fractional_q4 = fractional_q4_,
    };
}

PagedKVBatchLayerView LayeredPagedKVCache::batch_layer_view(std::uint32_t layer) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    const bool quantized     = dtype_ == DType::I8;
    const std::size_t stride = quantized ? 4ULL : 2ULL;
    const std::size_t base   = static_cast<std::size_t>(layer) * stride;
    return PagedKVBatchLayerView{
        .k_pages       = pool_.plane(base),
        .v_pages       = pool_.plane(base + 1),
        .k_scale_pages = quantized ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages = quantized ? pool_.plane(base + 3) : Tensor(),
        .block_tables  = pool_.block_tables(),
        .head_dim      = head_dim_,
        .num_kv_heads  = kv_heads_,
        .dtype         = dtype_,
        .quant_group   = quant_group_,
        .packed_v      = packed_v_,
        .rotate_k      = rotate_k_,
        .rotate_v      = rotate_v_,
        .packed_k      = packed_k_,
        .e8_root       = e8_root_,
        .fractional_q4 = fractional_q4_,
    };
}

} // namespace ninfer
