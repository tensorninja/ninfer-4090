#pragma once

#include "ops/common/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// NL4B256_F16S in superblock-k256-v1 (tensor-formats.md section 3.4, storage-layouts.md
// section 4). Row r's code plane holds K/2 bytes, element 2j in the low nibble of byte j.
// Super-block b of row r owns one 8-byte record at (r * K/256 + b) * 8: binary16 d in bytes
// 0..1, then sub-block s's unsigned word u_s in bits 16+6s..21+6s of the little-endian u64.
// The weight of element i of sub-block s is d * (u_s - 32) * codebook[code].
struct Nl4SuperBlock {
    static constexpr int kBlock          = 256;
    static constexpr int kSubBlock       = 32;
    static constexpr int kRecordBytes    = 8;
    static constexpr int kCodeBytesBlock = kBlock / 2;

    // Codebook entries plus 128 as bytes, entries 4w..4w+3 in word w. XOR 0x80 gives the
    // two's-complement entry.
    static constexpr std::uint32_t kBiased0 = 0x3f2d1801u;
    static constexpr std::uint32_t kBiased1 = 0x766a5d4fu;
    static constexpr std::uint32_t kBiased2 = 0xa6998d81u;
    static constexpr std::uint32_t kBiased3 = 0xf1d9c5b5u;

    // BF16 bit patterns of the codebook entries, all exact: high bytes and low bytes, entries
    // 4w..4w+3 in word w.
    static constexpr std::uint32_t kBf16High0 = 0xc2c2c2c2u;
    static constexpr std::uint32_t kBf16High1 = 0xc1c1c2c2u;
    static constexpr std::uint32_t kBf16High2 = 0x4241413fu;
    static constexpr std::uint32_t kBf16High3 = 0x42424242u;
    static constexpr std::uint32_t kBf16Low0  = 0x82a6d0feu;
    static constexpr std::uint32_t kBf16Low1  = 0x20b00c44u;
    static constexpr std::uint32_t kBf16Low2  = 0x18c85080u;
    static constexpr std::uint32_t kBf16Low3  = 0xe2b28a54u;

    /// Bytes of a 16-entry byte table (entries 4w..4w+3 in word w) for the four 4-bit indices
    /// in selector bits 0..15, byte i for nibble i.
    __device__ static __forceinline__ std::uint32_t lookup16(std::uint32_t selector,
                                                             std::uint32_t t0, std::uint32_t t1,
                                                             std::uint32_t t2, std::uint32_t t3) {
        // __byte_perm reads only bits 0..2 of each selector nibble, so both halves yield entry
        // (index & 7); the final permute takes the high-half byte where bit 3 is set.
        const std::uint32_t low  = __byte_perm(t0, t1, selector);
        const std::uint32_t high = __byte_perm(t2, t3, selector);
        return __byte_perm(low, high, 0x3210u | ((selector & 0x8888u) >> 1));
    }

    /// Biased codebook bytes of the four 4-bit indices in selector bits 0..15.
    __device__ static __forceinline__ std::uint32_t lookup4(std::uint32_t selector) {
        return lookup16(selector, kBiased0, kBiased1, kBiased2, kBiased3);
    }

    /// The four unscaled codebook entries of the 16-bit code word `packed` (element i in nibble
    /// i) as two BF16 pairs, exact.
    __device__ static __forceinline__ uint2 entries_bf16(std::uint32_t packed) {
        const std::uint32_t high = lookup16(packed, kBf16High0, kBf16High1, kBf16High2, kBf16High3);
        const std::uint32_t low  = lookup16(packed, kBf16Low0, kBf16Low1, kBf16Low2, kBf16Low3);
        return make_uint2(__byte_perm(low, high, 0x5140u), __byte_perm(low, high, 0x7362u));
    }

    /// Signed sub-scale of sub-block `sub` times d, exact in binary32.
    __device__ static __forceinline__ float multiplier(std::uint64_t record, int sub) {
        const float d    = __half2float(__ushort_as_half(static_cast<std::uint16_t>(record)));
        const int level  = static_cast<int>((record >> (16 + 6 * sub)) & 63u) - 32;
        return d * static_cast<float>(level);
    }

    /// The eight unscaled codebook values of a packed word (element i in nibble i).
    __device__ static __forceinline__ void decode_eight(std::uint32_t packed, float (&values)[8]) {
        const std::uint32_t biased[2] = {lookup4(packed), lookup4(packed >> 16)};
        const __half2 bias            = __half2half2(__ushort_as_half(0x6480)); // 1152
#pragma unroll
        for (int word = 0; word < 2; ++word) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                // [byte, 0x64] halves are 1024 + byte exactly; minus 1152 is the entry.
                const std::uint32_t bits =
                    __byte_perm(biased[word], 0x64646464u, pair == 0 ? 0x4140u : 0x4342u);
                const float2 value = __half22float2(__hsub2(half2_from_bits(bits), bias));
                values[word * 4 + pair * 2]     = value.x;
                values[word * 4 + pair * 2 + 1] = value.y;
            }
        }
    }
};

} // namespace ninfer::ops::detail
