#include <ninfer/targets/qwen3_8/decoder_state.h>

namespace ninfer::targets::qwen3_8 {

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    const auto cache_spec = [&](std::uint32_t layers, std::uint32_t physical_page_groups) {
        return LayeredPagedKVCacheSpec{
            .layers               = layers,
            .capacity             = spec.capacity,
            .kv_heads             = spec.kv_heads,
            .head_dim             = spec.attention_head_dim,
            .dtype                = spec.kv_dtype,
            .quant_group          = spec.kv_quant_group,
            .table_rows           = spec.kv_table_rows,
            .physical_page_groups = physical_page_groups,
            .packed_v             = spec.kv_packed_v,
            .rotate_k             = spec.kv_rotate_k,
            .rotate_v             = spec.kv_rotate_v,
            .packed_k             = spec.kv_packed_k,
            .e8_root              = spec.kv_e8_root,
        };
    };
    layout.text_kv = plan_layered_paged_kv_cache(
        builder, cache_spec(spec.full_attention_layers, spec.text_physical_page_groups));
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_layered_paged_kv_cache(
            builder, cache_spec(spec.mtp_layers, spec.mtp_physical_page_groups));
    }
    layout.linear_attention = plan_linear_attention_state_pool(builder, spec.linear_attention);
    return layout;
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout)
    : text_kv(backing, layout.text_kv), linear_attention(backing, layout.linear_attention) {
    if (layout.mtp_kv) { mtp_kv.emplace(backing, *layout.mtp_kv); }
}

LayeredPagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const LayeredPagedKVCache* DecoderState::mtp_cache() const noexcept {
    return mtp_kv ? &*mtp_kv : nullptr;
}

} // namespace ninfer::targets::qwen3_8
