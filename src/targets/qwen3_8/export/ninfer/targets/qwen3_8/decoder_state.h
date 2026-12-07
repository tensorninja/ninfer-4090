#pragma once

#include "core/linear_attention_state.h"
#include "core/layout.h"
#include "core/paged_kv_layers.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::targets::qwen3_8 {

struct DecoderStateSpec {
    std::uint32_t full_attention_layers     = 0;
    std::uint32_t mtp_layers                = 0;
    std::uint32_t capacity                  = 0;
    std::int32_t kv_heads                   = 0;
    std::int32_t attention_head_dim         = 0;
    DType kv_dtype                          = DType::BF16;
    std::int32_t kv_quant_group             = 0;
    bool kv_packed_v                        = false;
    bool kv_rotate_k                        = false;
    bool kv_rotate_v                        = false;
    bool kv_packed_k                        = false;
    bool kv_e8_root                         = false;
    bool enable_mtp                         = false;
    std::int32_t kv_table_rows              = 1;
    std::uint32_t text_physical_page_groups = 0;
    std::uint32_t mtp_physical_page_groups  = 0;
    LinearAttentionStatePoolSpec linear_attention;
};

struct DecoderStateLayout {
    LayeredPagedKVCacheLayout text_kv;
    std::optional<LayeredPagedKVCacheLayout> mtp_kv;
    LinearAttentionStatePoolLayout linear_attention;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
};

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);

struct DecoderState {
    LayeredPagedKVCache text_kv;
    std::optional<LayeredPagedKVCache> mtp_kv;
    LinearAttentionStatePool linear_attention;

    DecoderState(DeviceSpan backing, const DecoderStateLayout& layout);

    [[nodiscard]] LayeredPagedKVCache* mtp_cache() noexcept;
    [[nodiscard]] const LayeredPagedKVCache* mtp_cache() const noexcept;
};

} // namespace ninfer::targets::qwen3_8
