#pragma once

// The startup KV storage selection as the flags a layered paged KV cache and its attention
// consumers take. Shared by every family whose attention layers store K/V in one paged pool.

#include "core/paged_kv_layers.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer::runtime {

struct KvCodec {
    KvCacheStorage storage   = KvCacheStorage::BFloat16;
    DType dtype              = DType::BF16;
    std::int32_t quant_group = 0;
    bool packed_v = false, rotate_k = false, rotate_v = false, packed_k = false, e8_root = false;
    bool fractional_q4 = false;

    [[nodiscard]] bool quantized() const noexcept { return dtype == DType::I8; }
};

[[nodiscard]] inline KvCodec kv_codec(KvCacheStorage storage) {
    KvCodec codec{.storage = storage};
    if (storage == KvCacheStorage::BFloat16) { return codec; }
    if (storage == KvCacheStorage::FractionalQ4Group32) {
        codec.dtype         = DType::I8;
        codec.quant_group   = kPagedKVFractionalQ4Group;
        codec.fractional_q4 = true;
        return codec;
    }
    codec.dtype        = DType::I8;
    codec.quant_group  = kPagedKVQuantGroup;
    const bool rotated = storage != KvCacheStorage::Int8Group64;
    codec.packed_v     = rotated;
    codec.rotate_k     = rotated;
    codec.rotate_v     = rotated;
    codec.packed_k     = storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    codec.e8_root      = storage == KvCacheStorage::RK2V4E8;
    return codec;
}

} // namespace ninfer::runtime
