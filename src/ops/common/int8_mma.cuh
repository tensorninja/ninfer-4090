#pragma once

// INT8 Tensor Core primitives for large-token (prefill) groupwise-int GEMM on sm_89.
//
// Ada runs mma.sync.m16n8k32.s32.s8.s8.s32 at 686 TOPS, four times the BF16-with-FP32-accumulate
// rate. Q4G64 codes live in [-8, 7] and Q5G64 codes in [-16, 15], so a code scaled by an exact
// power of two (16q for Q4, 8q for Q5) is still an exact INT8 value and the weight side of the
// route carries no additional quantization error.
//
// Both operand sides use a fixed **lane order** inside every 64-channel quant group. Because a
// group's INT32 dot product is exact, any permutation of K applied identically to both operands
// leaves it bit-identical; the order below is the one that makes both sides cheap.
//
// MMA lane (gr, gc) owns 16-channel block gc of the group for every k-slot it holds. On the weight
// side one 8-byte load of a row-split code row yields that block as two words whose low nibbles
// are the even channels and high nibbles the odd ones, so its four B registers are
//
//   k32 step 0: b0 = channels {0 2 4 6},    b1 = {1 3 5 7}
//   k32 step 1: b0 = channels {8 10 12 14}, b1 = {9 11 13 15}     (relative to 16 * gc)
//
// each a single mask (and shift) away. act_quant_g64 stores the activation so that 16-byte chunk c
// of the group holds those registers for all four blocks: chunk c, bytes 4 * gc .. 4 * gc + 3 are
// register c (in the order above) of block gc. One ldmatrix.x4 per k32 step then yields the four A
// registers of a 16-token tile directly.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Activation quantization group. Matches Q4G64/Q5G64 so one activation scale spans exactly the K
// extent of one weight group.
inline constexpr int kInt8ActGroupK = 64;

// Symmetric INT8 range. -128 is excluded so negation is exact and the decode stays symmetric with
// the weight codes.
inline constexpr float kInt8ActMax = 127.0f;

// Stored byte of channel `j` (0 <= j < 64) within its quant group (see the file comment).
__host__ __device__ constexpr int int8_lane_order_position(int j) {
    const int q        = j & 15;
    const int reg      = 2 * (q >> 3) + (q & 1); // B register of the block
    const int byte     = (q & 7) >> 1;           // byte lane within the register
    const int block_gc = j >> 4;
    return 16 * reg + 4 * block_gc + byte;
}

// int32 -> float without I2F. An MMA whose addend is kInt8MagicSeed leaves 1.5 * 2^23 + d in the
// accumulator, which reinterpreted as FP32 is exact for |d| < 2^22 (every lifted Q4/Q5 group dot
// is below 2^20.0). Then fma(f, w, -1.5 * 2^23 * w) == round(d * w): the bias product is exact
// because w has at most 11 significant bits, and the FMA rounds d * w once, exactly as
// (float)d * w does. I2F issues at 16 lanes/clk/SM on sm_89, a quarter of the FFMA rate.
inline constexpr std::uint32_t kInt8MagicSeed = 0x4B400000u;
inline constexpr float kInt8MagicBias         = 12582912.0f; // 1.5 * 2^23

// Q4 code lift. `w` holds channels 2i (low nibble) and 2i + 1 (high nibble) of byte i. The results
// are 16 * code in each byte lane: the even channels, then the odd channels.
__device__ __forceinline__ std::uint32_t q4_lift_even(std::uint32_t w) {
    return (w << 4) & 0xF0F0F0F0u;
}

__device__ __forceinline__ std::uint32_t q4_lift_odd(std::uint32_t w) { return w & 0xF0F0F0F0u; }

// Place bits 0, 2, 4, 6 of `h` at bit 7 of byte lanes 0..3. Bit 2a lands at 2a + 6b + 7 for each
// multiplier term b; wanted terms (a == b) never share a position with another term, and at most
// two unwanted terms meet at any (odd) position, so their carries stop in an even bit the mask
// drops. Verified exhaustively over all 256 inputs.
__device__ __forceinline__ std::uint32_t q5_sign_bits(std::uint32_t h) {
    return ((h & 0x55u) * 0x02082080u) & 0x80808080u;
}

// Q5 code lift: 8 * code in each byte lane. The four low code bits come from the nibble; the high
// plane bit is the two's-complement sign of the 5-bit code and lands at bit 7. `h` holds the high
// bits of the same eight channels as `w`, channel c at bit c.
__device__ __forceinline__ std::uint32_t q5_lift_even(std::uint32_t w, std::uint32_t h) {
    return ((w << 3) & 0x78787878u) | q5_sign_bits(h);
}

__device__ __forceinline__ std::uint32_t q5_lift_odd(std::uint32_t w, std::uint32_t h) {
    return ((w >> 1) & 0x78787878u) | q5_sign_bits(h >> 1);
}

// d = a * b + {seed, seed, seed, seed}
__device__ __forceinline__ void mma_s8_seeded(int (&d)[4], const unsigned (&a)[4], unsigned b0,
                                              unsigned b1, std::uint32_t seed) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(seed));
}

// d += a * b
__device__ __forceinline__ void mma_s8_accumulate(int (&d)[4], const unsigned (&a)[4], unsigned b0,
                                                  unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Round-to-nearest-even float -> int8 with saturation, matching the quantizer oracle.
// cvt.rni.s8.f32 saturates, so no explicit clamp is needed.
__device__ __forceinline__ int int8_quantize_rn(float v) {
    int r;
    asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

} // namespace ninfer::ops::detail
