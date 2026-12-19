#pragma once

#include "ninfer/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

inline KvCacheStorage parse_kv_cache_storage(std::string_view value) {
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    if (value == "rk8v4") { return KvCacheStorage::RotatedInt8KeyInt4ValueGroup64; }
    if (value == "rk4v4") { return KvCacheStorage::RotatedInt4KeyInt4ValueGroup64; }
    if (value == "rk2v4-e8") { return KvCacheStorage::RK2V4E8; }
    if (value == "fq4g32") { return KvCacheStorage::FractionalQ4Group32; }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(value));
}

inline ContinuationCacheTiers parse_continuation_cache_tiers(std::string_view value) {
    if (value == "off") { return ContinuationCacheTiers::Off; }
    if (value == "l1") { return ContinuationCacheTiers::L1; }
    if (value == "l1-l2") { return ContinuationCacheTiers::L1L2; }
    if (value == "l1-l2-l3") { return ContinuationCacheTiers::L1L2L3; }
    throw std::invalid_argument("invalid continuation-cache: " + std::string(value));
}

} // namespace ninfer::product
