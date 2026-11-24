#include "targets/qwen3_8/impl/runtime/dflash_context.h"

#include <stdexcept>

namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS {

DFlashPersistentState::DFlashPersistentState(DeviceSpan backing,
                                             const DFlashPersistentLayout& layout)
    : local(backing, layout.local), turn_checkpoint_local(backing, layout.turn_checkpoint_local),
      prefill_features(layout.prefill_features.bind(backing)),
      prefill_positions(layout.prefill_positions.bind(backing)),
      pending_features(layout.pending_features.bind(backing)) {
    if (layout.full.has_value() != kDFlashFullContext) {
        throw std::invalid_argument("DFlash full-context cache does not match the drafter");
    }
    if (layout.full) {
        full.emplace(backing, *layout.full);
        if (full->layers() != DFlashConfig::full_layers ||
            full->max_context() != layout.full->max_context || full->pool().plane_count() != 2 ||
            local.lane_capacity() != full->pool().table_row_count() ||
            full->pool().plane(0).dtype != DType::BF16 ||
            full->pool().plane(0).ne[0] != DFlashConfig::head_dim ||
            full->pool().plane(0).ne[1] != kPagedKVPageSize ||
            full->pool().plane(0).ne[3] != DFlashConfig::kv_heads) {
            throw std::invalid_argument("DFlash full-context cache layout is invalid");
        }
    }
    if (local.layer_count() != DFlashConfig::local_layers ||
        turn_checkpoint_local.layer_count() != DFlashConfig::local_layers ||
        local.capacity() != DFlashConfig::local_capacity ||
        turn_checkpoint_local.capacity() != DFlashConfig::local_capacity ||
        local.num_kv_heads() != DFlashConfig::kv_heads ||
        turn_checkpoint_local.num_kv_heads() != DFlashConfig::kv_heads ||
        local.head_dim() != DFlashConfig::head_dim ||
        turn_checkpoint_local.head_dim() != DFlashConfig::head_dim ||
        local.lane_capacity() != turn_checkpoint_local.lane_capacity()) {
        throw std::invalid_argument("DFlash persistent cache layout is invalid");
    }
}

CyclicKVCacheLayerView DFlashPersistentState::local_layer(std::uint32_t layer) const {
    return local.layer_view(layer);
}

PagedKVBatchLayerView DFlashPersistentState::full_batch_layer(std::uint32_t layer) const {
    if (!full) { throw std::logic_error("DFlash drafter has no full-context layer"); }
    return full->batch_layer_view(layer);
}

void DFlashPersistentState::save_turn_checkpoint(std::int32_t lane, cudaStream_t stream) {
    turn_checkpoint_local.copy_lane_from(local, lane, stream);
}

void DFlashPersistentState::restore_turn_checkpoint(std::int32_t lane, cudaStream_t stream) {
    local.copy_lane_from(turn_checkpoint_local, lane, stream);
}

} // namespace ninfer::targets::qwen3_8::detail::NINFER_QWEN38_RUNTIME_NS
