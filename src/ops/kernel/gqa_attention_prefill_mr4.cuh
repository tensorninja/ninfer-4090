#pragma once

// rk4v4 GQA prompt kernel for the registered Qwen3.8 head geometries. Keys and values stay in
// their packed midrise nibbles from global memory to the Tensor Core operands:
//
//   * one cp.async stage per 64-key page copies both packed planes and both scale rows, three
//     stages deep, so the next tile's copy is always in flight behind two tiles of compute;
//   * QK runs on m16n8k32 s8 x u8 Tensor Cores straight from the packed keys. A register
//     LDSM word holds eight nibbles; masking out the even and odd nibbles gives the biased
//     codes b = c + 8 as two u8 operands, and the reduction order of Q is permuted to match
//     when Q is quantized. The odd code 2c + 1 is restored exactly as 2 sum(q b) - 15 sum(q);
//   * PV reads the packed values with LDSM.trans: one register is four dimensions of two
//     consecutive keys, decoded to the FP16 operand (2c + 1) h with one LOP3, one HSUB2 and
//     one HFMA2, which is the single rounding of the FP16 value the staging kernels produced;
//   * the CTA's sixteen warps split into two roles with their own loops: eight score warps
//     (a pair per 16-row tile, one key half each) compute the probabilities of block i + 1
//     while eight value warps (each all 64 rows x 32 dimensions) accumulate PV of block i from
//     the other P buffer, so one CTA barrier per block separates the phases and the Tensor
//     Cores see both at once.
//
// Scores, probabilities, the running softmax state and the PV accumulation are the same
// operations, in the same order, on the same values as gqa_attention_prefill_i8.cuh's sm_89
// schedule evaluated on unpacked rk4v4 codes (the route this kernel replaced), and its outputs
// were bitwise identical to that route's.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"

#include <cstdint>
#include <type_traits>

namespace ninfer::ops {

inline constexpr int kGqaPrefillMr4Warps     = 16;
inline constexpr int kGqaPrefillMr4Threads   = kGqaPrefillMr4Warps * 32;
inline constexpr int kGqaPrefillMr4Br        = 64;
inline constexpr int kGqaPrefillMr4Bc        = kPagedKVPageSize;
inline constexpr int kGqaPrefillMr4Groups    = kGqaPrefillHeadDim / kGqaKvQuantGroup;
inline constexpr int kGqaPrefillMr4Stages    = 3;
inline constexpr int kGqaPrefillMr4RowBytes  = kGqaPrefillHeadDim / 2;
inline constexpr int kGqaPrefillMr4CodeBytes = kGqaPrefillMr4Bc * kGqaPrefillMr4RowBytes;
inline constexpr int kGqaPrefillMr4ScaleRowBytes =
    kGqaPrefillMr4Bc * kGqaPrefillMr4Groups * static_cast<int>(sizeof(__half));
inline constexpr int kGqaPrefillMr4StageBytes =
    2 * kGqaPrefillMr4CodeBytes + 2 * kGqaPrefillMr4ScaleRowBytes;
inline constexpr int kGqaPrefillMr4QBytes = kGqaPrefillMr4Br * kGqaPrefillHeadDim;
inline constexpr int kGqaPrefillMr4QStatBytes =
    2 * kGqaPrefillMr4Br * kGqaPrefillMr4Groups * static_cast<int>(sizeof(float));
inline constexpr int kGqaPrefillMr4PBytes =
    kGqaPrefillMr4Br * kGqaPrefillMr4Bc * static_cast<int>(sizeof(__half));
// alpha (two tiles), pair block max, pair row sum.
inline constexpr int kGqaPrefillMr4StatsBytes =
    3 * 2 * kGqaPrefillMr4Br * static_cast<int>(sizeof(float));
inline constexpr int kGqaPrefillMr4SmemBytes = kGqaPrefillMr4QBytes + kGqaPrefillMr4QStatBytes +
                                               kGqaPrefillMr4Stages * kGqaPrefillMr4StageBytes +
                                               2 * kGqaPrefillMr4PBytes + kGqaPrefillMr4StatsBytes;

static_assert(kGqaPrefillMr4Bc == 64 && kGqaPrefillMr4Groups == 4);
static_assert(kGqaPrefillMr4SmemBytes == 88576);

// Byte of Q code (row, d) in the fragment-native Q tile. Each lane's m16n8k32 A fragment for one
// 32-dimension step is 16 contiguous bytes. Reduction slot 4t + j of a step holds dimension
// 8t + 2j and slot 16 + 4t + j holds 8t + 2j + 1, the order in which one packed key word
// splits into its even and odd nibbles.
__device__ __forceinline__ int gqa_prefill_mr4_q_offset(int row, int d) {
    const int row_tile = row >> 4;
    const int high     = (row >> 3) & 1;
    const int g        = row & 7;
    const int step     = d >> 5;
    const int t        = (d >> 3) & 3;
    const int e        = d & 7;
    const int reg      = ((e & 1) << 1) | high;
    return ((((row_tile * 8 + step) * 32 + g * 4 + t) * 4 + reg) << 2) | (e >> 1);
}

__device__ __forceinline__ void gqa_prefill_mr4_mma_s8u8(int (&c)[4], const uint4& a, unsigned b0,
                                                         unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gqa_prefill_mr4_mma_f16(unsigned (&c)[2], const unsigned (&a)[4],
                                                        unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Nibble J (dimension 4g + J) of both keys in one LDSM.trans word to the FP16 pair
// ((2c + 1) h_lo, (2c + 1) h_hi). `biased` is the word with every nibble XOR 8 and `shifted` is
// biased >> 8, so nibbles 2 and 3 sit where 0 and 1 do. The biased nibble b = c + 8 is spliced
// under an FP16 exponent whose mantissa unit there is 2, so subtracting the magic leaves 2c
// exactly and one HFMA2 forms 2c * h + h with a single rounding.
template <int J>
__device__ __forceinline__ unsigned gqa_prefill_mr4_value_pair(unsigned biased, unsigned shifted,
                                                               __half2 h) {
    const unsigned src   = J < 2 ? biased : shifted;
    const unsigned mask  = (J & 1) ? 0x00f000f0u : 0x000f000fu;
    const unsigned magic = (J & 1) ? 0x58005800u : 0x68006800u;
    const __half2 bias   = (J & 1)
                               ? __halves2half2(__ushort_as_half(0x5880), __ushort_as_half(0x5880))
                               : __halves2half2(__ushort_as_half(0x6808), __ushort_as_half(0x6808));
    const __half2 twice  = __hsub2(half2_from_bits((src & mask) | magic), bias);
    const __half2 value  = __hfma2(twice, h, h);
    return *reinterpret_cast<const unsigned*>(&value);
}

template <typename Geometry, typename Metadata>
__global__ __launch_bounds__(kGqaPrefillMr4Threads, 1) void gqa_attention_prefill_mr4_kernel(
    const __nv_bfloat16* __restrict__ q, const std::uint8_t* __restrict__ cache_k,
    const std::uint8_t* __restrict__ cache_v, const __half* __restrict__ cache_k_scale,
    const __half* __restrict__ cache_v_scale, Metadata metadata,
    const std::int32_t* __restrict__ positions, float scale, __nv_bfloat16* __restrict__ out,
    std::int32_t width) {
    constexpr int D             = kGqaPrefillHeadDim;
    constexpr int Br            = kGqaPrefillMr4Br;
    constexpr int Bc            = kGqaPrefillMr4Bc;
    constexpr int Groups        = kGqaPrefillMr4Groups;
    constexpr int RowBytes      = kGqaPrefillMr4RowBytes;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int MagicBits     = 0x4b400000;
    constexpr float MagicValue  = 12582912.0f;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char* q_frag = smem_raw;
    float* q_scale        = reinterpret_cast<float*>(q_frag + kGqaPrefillMr4QBytes);
    int* q_corr           = reinterpret_cast<int*>(q_scale + Br * Groups);
    unsigned char* stages = reinterpret_cast<unsigned char*>(q_corr + Br * Groups);
    __half* p_buf =
        reinterpret_cast<__half*>(stages + kGqaPrefillMr4Stages * kGqaPrefillMr4StageBytes);
    float* alpha_s  = reinterpret_cast<float*>(p_buf + 2 * Br * Bc);
    float* pair_m_s = alpha_s + 2 * Br;
    float* pair_l_s = pair_m_s + 2 * Br;

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    if (q_head >= Geometry::QHeads || q0 >= width) { return; }
    if (q0 >= tokens) {
        gqa_prefill_zero_output_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid,
                                               kGqaPrefillMr4Threads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int key_blocks    = max_query_abs / Bc + 1;
    // Leading key blocks whose every key is visible to every row of this CTA tile score
    // without causal guards; the boundary blocks after them keep the masked path.
    const int n_full_blocks = (q0 + Br <= tokens) ? min(key_blocks, (base_pos + q0 + 1) / Bc) : 0;

    // Copies one plane (0 keys, 1 values) of a key block, codes and scale rows, into the
    // block's stage. Keys after max_query_abs in the last page are zero-filled: their codes and
    // scales decode to zero and are masked out of the scores.
    auto issue_plane = [&](int plane, int tile, int page) {
        if (tile >= key_blocks) { return; }
        unsigned char* stage = stages + (tile % kGqaPrefillMr4Stages) * kGqaPrefillMr4StageBytes;
        const int valid_keys = min(Bc, max_query_abs - tile * Bc + 1);
        const std::int64_t code_base =
            paged_kv_page_head_offset<RowBytes, Geometry::KVHeads>(page, kv_head);
        const int key = tid >> 3;
        const int c16 = tid & 7;
        cp_async_zfill<16, Cache::cg>(
            stage + plane * kGqaPrefillMr4CodeBytes + key * RowBytes + ((c16 ^ (key & 7)) << 4),
            (plane == 0 ? cache_k : cache_v) + code_base + key * RowBytes + c16 * 16,
            key < valid_keys ? 16 : 0);
        if (tid < kGqaPrefillMr4ScaleRowBytes / 16) {
            const int pair = tid;
            const std::int64_t scale_base =
                paged_kv_page_head_offset<Groups, Geometry::KVHeads>(page, kv_head);
            const int bytes = 2 * pair + 1 < valid_keys ? 16 : (2 * pair < valid_keys ? 8 : 0);
            cp_async_zfill<16, Cache::cg>(stage + 2 * kGqaPrefillMr4CodeBytes +
                                              plane * kGqaPrefillMr4ScaleRowBytes + pair * 16,
                                          (plane == 0 ? cache_k_scale : cache_v_scale) +
                                              scale_base + pair * 2 * Groups,
                                          bytes);
        }
    };
    auto page_of = [&](int tile) { return tile < key_blocks ? block_table[tile] : 0; };

    // Keys are needed one block before values (scores of block i + 1 run beside the PV of block
    // i), so each commit group carries the keys of block i + 3 and the values of block i + 2:
    // both land two blocks before use. The prologue groups are {K0, V0} and {K1, V1, K2}.
    {
        const int page0 = page_of(0);
        const int page1 = page_of(1);
        const int page2 = page_of(2);
        issue_plane(0, 0, page0);
        issue_plane(1, 0, page0);
        cp_commit();
        issue_plane(0, 1, page1);
        issue_plane(1, 1, page1);
        issue_plane(0, 2, page2);
        cp_commit();
    }
    // Block-table entries are read two blocks ahead so no copy waits on the table load.
    int page_v    = page_of(2);
    int page_k    = page_of(3);
    int page_next = page_of(4);

    // Quantize Q once, exactly as the staging kernel does: one warp owns one (row, group).
    for (int unit = warp; unit < Br * Groups; unit += kGqaPrefillMr4Warps) {
        const int row = unit / Groups;
        const int grp = unit - row * Groups;
        const int d0  = grp * kGqaKvQuantGroup + lane;
        const int d1  = d0 + 32;
        float x0      = 0.0f;
        float x1      = 0.0f;
        if (row < tile_rows) {
            x0 = __bfloat162float(q[gqa_prefill_q_index<Geometry>(q_head, d0, q0 + row)]);
            x1 = __bfloat162float(q[gqa_prefill_q_index<Geometry>(q_head, d1, q0 + row)]);
            gqa_kv_hadamard64(x0, x1, FullMask);
        }
        float absmax         = fmaxf(fabsf(x0), fabsf(x1));
        absmax               = warp_max(absmax, FullMask);
        const float qs       = absmax > 0.0f ? absmax / 127.0f : 0.0f;
        const float inv      = qs > 0.0f ? 1.0f / qs : 0.0f;
        const std::int8_t c0 = gqa_kv_quant_code(x0, inv);
        const std::int8_t c1 = gqa_kv_quant_code(x1, inv);
        const int code_sum   = __reduce_add_sync(FullMask, static_cast<int>(c0) + c1);
        q_frag[gqa_prefill_mr4_q_offset(row, d0)] = static_cast<unsigned char>(c0);
        q_frag[gqa_prefill_mr4_q_offset(row, d1)] = static_cast<unsigned char>(c1);
        if (lane == 0) {
            q_scale[row * Groups + grp] = qs;
            q_corr[row * Groups + grp]  = MagicBits - 15 * code_sum;
        }
    }

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_rowoff = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_coloff = (lane >> 4) << 3;

    // Score role: warps 0-7, pair (row tile, key half) scores 16 rows x 32 keys.
    constexpr int ScoreWarps = 8;
    const bool scorer        = warp < ScoreWarps;
    const int score_row_base = (warp >> 1) * 16;
    const int score_half     = warp & 1;
    const int score_row0     = score_row_base + gid;
    const int score_row1     = score_row0 + 8;
    float running_m0         = -CUDART_INF_F;
    float running_m1         = -CUDART_INF_F;
    float running_l0         = 0.0f;
    float running_l1         = 0.0f;
    const float scale_l2     = scale * Log2E;

    // The score rows' Q scales and corrections are loop invariants, held in registers.
    float qs_row0[Groups], qs_row1[Groups];
    int corr_row0[Groups], corr_row1[Groups];

    auto produce = [&](int tile, auto full_tag) {
        constexpr bool FullTile = decltype(full_tag)::value;
        const int k0            = tile * Bc;
        const unsigned char* stage =
            stages + (tile % kGqaPrefillMr4Stages) * kGqaPrefillMr4StageBytes;
        const __half* k_scale_s =
            reinterpret_cast<const __half*>(stage + 2 * kGqaPrefillMr4CodeBytes);
        // LDSM row address for this lane: matrix (lane >> 3) is n-tile 4 * half + (lane >> 3).
        const int ldsm_key = (score_half * 4 + (lane >> 3)) * 8 + (lane & 7);
        const unsigned k_row_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(stage + ldsm_key * RowBytes));
        const int row0 = score_row0;
        const int row1 = score_row1;

        // One 16-byte load per lane and n-tile holds both keys' four group scales.
        float score[4][4];
        __half k_scales[4][2][Groups];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            const int keya = (score_half * 4 + nt) * 8 + 2 * lid;
            *reinterpret_cast<uint4*>(k_scales[nt]) =
                *reinterpret_cast<const uint4*>(&k_scale_s[keya * Groups]);
        }
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            int c[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) { c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0; }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int step = grp * 2 + kk;
                const uint4 a  = *reinterpret_cast<const uint4*>(
                    q_frag + ((((score_row_base >> 4) * 8 + step) * 32 + lane) << 4));
                unsigned w[4];
                ldmatrix_x4(w[0], w[1], w[2], w[3],
                            k_row_addr + static_cast<unsigned>((step ^ (ldsm_key & 7)) << 4));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const unsigned even = (w[nt] & 0x0f0f0f0fu) ^ 0x08080808u;
                    const unsigned odd  = ((w[nt] >> 4) & 0x0f0f0f0fu) ^ 0x08080808u;
                    gqa_prefill_mr4_mma_s8u8(c[nt], a, even, odd);
                }
            }
            const float qs0 = qs_row0[grp];
            const float qs1 = qs_row1[grp];
            const int cr0   = corr_row0[grp];
            const int cr1   = corr_row1[grp];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float ks0 = __half2float(k_scales[nt][0][grp]);
                const float ks1 = __half2float(k_scales[nt][1][grp]);
                const float x0  = __int_as_float(2 * c[nt][0] + cr0) - MagicValue;
                const float x1  = __int_as_float(2 * c[nt][1] + cr0) - MagicValue;
                const float x2  = __int_as_float(2 * c[nt][2] + cr1) - MagicValue;
                const float x3  = __int_as_float(2 * c[nt][3] + cr1) - MagicValue;
                score[nt][0]    = __fmaf_rn(qs0 * ks0, x0, score[nt][0]);
                score[nt][1]    = __fmaf_rn(qs0 * ks1, x1, score[nt][1]);
                score[nt][2]    = __fmaf_rn(qs1 * ks0, x2, score[nt][2]);
                score[nt][3]    = __fmaf_rn(qs1 * ks1, x3, score[nt][3]);
            }
        }

        if constexpr (!FullTile) {
            const int qabs0 = row0 < tile_rows ? base_pos + q0 + row0 : -1;
            const int qabs1 = row1 < tile_rows ? base_pos + q0 + row1 : -1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int key0 = k0 + (score_half * 4 + nt) * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0]   = key0 <= qabs0 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = key1 <= qabs0 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = key0 <= qabs1 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = key1 <= qabs1 ? score[nt][3] : -CUDART_INF_F;
            }
        }
        float bm0 = -CUDART_INF_F;
        float bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);
        if (lid == 0) {
            pair_m_s[score_half * Br + row0] = bm0;
            pair_m_s[score_half * Br + row1] = bm1;
        }
        asm volatile("bar.sync %0, 64;" ::"r"(1 + (warp >> 1)) : "memory");
        bm0 = fmaxf(pair_m_s[row0], pair_m_s[Br + row0]);
        bm1 = fmaxf(pair_m_s[row1], pair_m_s[Br + row1]);

        const float nm0        = fmaxf(running_m0, bm0);
        const float nm1        = fmaxf(running_m1, bm1);
        const float nm0_scaled = nm0 * scale_l2;
        const float nm1_scaled = nm1 * scale_l2;
        const float alpha0     = running_m0 == -CUDART_INF_F
                                     ? 0.0f
                                     : exp2_approx(__fmaf_rn(running_m0, scale_l2, -nm0_scaled));
        const float alpha1     = running_m1 == -CUDART_INF_F
                                     ? 0.0f
                                     : exp2_approx(__fmaf_rn(running_m1, scale_l2, -nm1_scaled));
        __half* p_s            = p_buf + (tile & 1) * Br * Bc;
        float bl0              = 0.0f;
        float bl1              = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = (score_half * 4 + nt) * 8 + 2 * lid;
            float p00, p01, p10, p11;
            if constexpr (FullTile) {
                p00 = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
                p01 = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
                p10 = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
                p11 = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
            } else {
                p00 = score[nt][0] > -CUDART_INF_F
                          ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled))
                          : 0.0f;
                p01 = score[nt][1] > -CUDART_INF_F
                          ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled))
                          : 0.0f;
                p10 = score[nt][2] > -CUDART_INF_F
                          ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled))
                          : 0.0f;
                p11 = score[nt][3] > -CUDART_INF_F
                          ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled))
                          : 0.0f;
            }
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            *reinterpret_cast<__half2*>(&p_s[row0 * Bc + gqa_prefill_swz(row0, col0)]) =
                __floats2half2_rn(p00, p01);
            *reinterpret_cast<__half2*>(&p_s[row1 * Bc + gqa_prefill_swz(row1, col0)]) =
                __floats2half2_rn(p10, p11);
        }
        bl0 = warp_sum<4>(bl0, FullMask);
        bl1 = warp_sum<4>(bl1, FullMask);
        // Each column half keeps its own partial row sum; the shared block max makes the alpha
        // sequences identical, so the halves add once after the key loop.
        running_l0 = __fmaf_rn(running_l0, alpha0, bl0);
        running_l1 = __fmaf_rn(running_l1, alpha1, bl1);
        running_m0 = nm0;
        running_m1 = nm1;
        if (score_half == 0 && lid == 0) {
            alpha_s[(tile & 1) * Br + row0] = alpha0;
            alpha_s[(tile & 1) * Br + row1] = alpha1;
        }
    };

    // Value role: warps 8-15, warp c owns all 64 rows x dimensions [32c, 32c + 32), which lie in
    // one 64-dimension value scale group, so no value word is decoded twice.
    constexpr int PvRowTiles = Br / 16;
    const int pv_slice       = warp - ScoreWarps;
    const int pv_group       = pv_slice >> 1;
    // LDSM.trans row address: lanes 0-7 key rows 0-7 of a 16-key step, lanes 8-15 rows 8-15.
    const int v_ldsm_key = lane & 15;

    auto consume = [&](int tile, float(&acc)[PvRowTiles][4][4]) {
        const unsigned char* stage =
            stages + (tile % kGqaPrefillMr4Stages) * kGqaPrefillMr4StageBytes;
        const unsigned char* v_codes = stage + kGqaPrefillMr4CodeBytes;
        const __half* v_scale_s      = reinterpret_cast<const __half*>(
            stage + 2 * kGqaPrefillMr4CodeBytes + kGqaPrefillMr4ScaleRowBytes);
        const __half* p_s = p_buf + (tile & 1) * Br * Bc;
#pragma unroll
        for (int r = 0; r < PvRowTiles; ++r) {
            const float alpha0 = alpha_s[(tile & 1) * Br + r * 16 + gid];
            const float alpha1 = alpha_s[(tile & 1) * Br + r * 16 + gid + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[r][j][0] *= alpha0;
                acc[r][j][1] *= alpha0;
                acc[r][j][2] *= alpha1;
                acc[r][j][3] *= alpha1;
            }
        }
        // Consumer Ada runs f32-acc HMMA at half rate: accumulate the tile in packed fp16 at
        // full rate and fold it into the fp32 running accumulator once per tile.
        unsigned tacc[PvRowTiles][4][2];
#pragma unroll
        for (int r = 0; r < PvRowTiles; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { tacc[r][j][0] = tacc[r][j][1] = 0u; }
        }
#pragma unroll
        for (int step = 0; step < Bc / 16; ++step) {
            const int vkey = step * 16 + v_ldsm_key;
            unsigned v0, v1;
            ldmatrix_x2_t(v0, v1,
                          smem_addr(v_codes + vkey * RowBytes + ((pv_slice ^ (vkey & 7)) << 4)));
            const int key_lo        = step * 16 + 2 * lid;
            const __half2 h_lo      = __halves2half2(v_scale_s[key_lo * Groups + pv_group],
                                                     v_scale_s[(key_lo + 1) * Groups + pv_group]);
            const __half2 h_hi      = __halves2half2(v_scale_s[(key_lo + 8) * Groups + pv_group],
                                                     v_scale_s[(key_lo + 9) * Groups + pv_group]);
            const unsigned biased0  = v0 ^ 0x88888888u;
            const unsigned biased1  = v1 ^ 0x88888888u;
            const unsigned shifted0 = biased0 >> 8;
            const unsigned shifted1 = biased1 >> 8;
            unsigned b[4][2];
            b[0][0] = gqa_prefill_mr4_value_pair<0>(biased0, shifted0, h_lo);
            b[0][1] = gqa_prefill_mr4_value_pair<0>(biased1, shifted1, h_hi);
            b[1][0] = gqa_prefill_mr4_value_pair<1>(biased0, shifted0, h_lo);
            b[1][1] = gqa_prefill_mr4_value_pair<1>(biased1, shifted1, h_hi);
            b[2][0] = gqa_prefill_mr4_value_pair<2>(biased0, shifted0, h_lo);
            b[2][1] = gqa_prefill_mr4_value_pair<2>(biased1, shifted1, h_hi);
            b[3][0] = gqa_prefill_mr4_value_pair<3>(biased0, shifted0, h_lo);
            b[3][1] = gqa_prefill_mr4_value_pair<3>(biased1, shifted1, h_hi);
#pragma unroll
            for (int r = 0; r < PvRowTiles; ++r) {
                unsigned pf[4];
                const int prow = r * 16 + a_rowoff;
                const int pcol = step * 16 + a_coloff;
                ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                            smem_addr(&p_s[prow * Bc + gqa_prefill_swz(prow, pcol)]));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gqa_prefill_mr4_mma_f16(tacc[r][j], pf, b[j][0], b[j][1]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < PvRowTiles; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 lo = half2_from_bits(tacc[r][j][0]);
                const __half2 hi = half2_from_bits(tacc[r][j][1]);
                acc[r][j][0] += __half2float(lo.x);
                acc[r][j][1] += __half2float(lo.y);
                acc[r][j][2] += __half2float(hi.x);
                acc[r][j][3] += __half2float(hi.y);
            }
        }
    };

    // One CTA barrier per key block: the score warps compute block i + 1 while the value warps
    // accumulate block i from the other P buffer. The two roles run separate loops with the
    // same barrier sequence, so neither carries the other's registers.
    auto advance = [&](int tile) {
        if (tile == 0) {
            cp_wait<0>();
        } else {
            cp_wait<1>();
        }
        __syncthreads();
        issue_plane(0, tile + 3, page_k);
        issue_plane(1, tile + 2, page_v);
        cp_commit();
        page_v    = page_k;
        page_k    = page_next;
        page_next = page_of(tile + 5);
    };

    cp_wait<1>();
    __syncthreads();
    if (scorer) {
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            qs_row0[g]   = q_scale[score_row0 * Groups + g];
            qs_row1[g]   = q_scale[score_row1 * Groups + g];
            corr_row0[g] = q_corr[score_row0 * Groups + g];
            corr_row1[g] = q_corr[score_row1 * Groups + g];
        }
        if (n_full_blocks > 0) {
            produce(0, std::true_type{});
        } else {
            produce(0, std::false_type{});
        }
#pragma unroll 1
        for (int tile = 0; tile < key_blocks; ++tile) {
            advance(tile);
            if (tile + 1 < key_blocks) {
                if (tile + 1 < n_full_blocks) {
                    produce(tile + 1, std::true_type{});
                } else {
                    produce(tile + 1, std::false_type{});
                }
            }
        }
        if (lid == 0) {
            pair_l_s[score_half * Br + score_row0] = running_l0;
            pair_l_s[score_half * Br + score_row1] = running_l1;
        }
        __syncthreads();
    } else {
        float acc[PvRowTiles][4][4];
#pragma unroll
        for (int r = 0; r < PvRowTiles; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.0f;
            }
        }
#pragma unroll 1
        for (int tile = 0; tile < key_blocks; ++tile) {
            advance(tile);
            consume(tile, acc);
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < PvRowTiles; ++r) {
            const int row0     = r * 16 + gid;
            const int row1     = row0 + 8;
            const float l0     = pair_l_s[row0] + pair_l_s[Br + row0];
            const float l1     = pair_l_s[row1] + pair_l_s[Br + row1];
            const float inv_l0 = l0 > 0.0f ? __frcp_rn(l0) : 0.0f;
            const float inv_l1 = l1 > 0.0f ? __frcp_rn(l1) : 0.0f;
            // Lane (gid, lid) holds dimensions 32 * slice + 8 * lid + {j, 4 + j} of both rows.
            const int d0 = pv_slice * 32 + 8 * lid;
            if (row0 < tile_rows) {
                const uint4 packed =
                    make_uint4(pack_bf16x2(acc[r][0][0] * inv_l0, acc[r][1][0] * inv_l0),
                               pack_bf16x2(acc[r][2][0] * inv_l0, acc[r][3][0] * inv_l0),
                               pack_bf16x2(acc[r][0][1] * inv_l0, acc[r][1][1] * inv_l0),
                               pack_bf16x2(acc[r][2][1] * inv_l0, acc[r][3][1] * inv_l0));
                store_vec(out + gqa_prefill_q_row_offset<Geometry>(q_head, q0 + row0) + d0, packed);
            }
            if (row1 < tile_rows) {
                const uint4 packed =
                    make_uint4(pack_bf16x2(acc[r][0][2] * inv_l1, acc[r][1][2] * inv_l1),
                               pack_bf16x2(acc[r][2][2] * inv_l1, acc[r][3][2] * inv_l1),
                               pack_bf16x2(acc[r][0][3] * inv_l1, acc[r][1][3] * inv_l1),
                               pack_bf16x2(acc[r][2][3] * inv_l1, acc[r][3][3] * inv_l1));
                store_vec(out + gqa_prefill_q_row_offset<Geometry>(q_head, q0 + row1) + d0, packed);
            }
        }
    }
    gqa_prefill_zero_output_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid,
                                           kGqaPrefillMr4Threads);
    (void)D;
}

} // namespace ninfer::ops
