#pragma once

// Row-split groupwise-int x INT8-activation Tensor Core GEMM for prefill token counts, over the
// Q4G64 and Q5G64 codecs, reading the artifact's row-split-k128-v1 planes as stored.
//
//   Store:       out[t, n]  = sum_g round(dot_g(W[n], x[t]) * ws[n, g]) * xs[g, t]
//   AddResidual: out[t, n] += (same sum, rounded once to BF16 after the add)
//   SwiGlu:      out[t, i]  = SiLU(gate[t, i]) * up[t, i], gate row i, up row I + i
//   SwiGluLora:  SwiGlu with gate and up seeded by the args' LoraExpand correction
//   StoreLora, AddResidualLora: Store and AddResidual with the accumulators seeded by the
//                job's LoRA site of the args' LoraExpand correction
//
// where dot_g is the exact INT32 dot product of the weight codes and the INT8 activation codes over
// quant group g, and the FP32 accumulation runs over g in K order with one FMA per group:
// acc = fma(round(dot * ws), xs, acc). Every route that reaches this kernel produces this value
// bit for bit; the reduction order inside a group is free because the group dot is exact.
//
// MMA roles. Tokens are the M axis (A operand) and weight rows the N axis (B operand), so one
// m16n8k32 accumulator holds two adjacent output channels of two tokens and the epilogue writes
// BF16 pairs. A warp tile is (16 * MT tokens) x (8 * NT weight rows); a CTA is WarpsM x WarpsN
// warps.
//
// Inner loop per quant group, per warp:
//   - activations: one ldmatrix.x4 per 16-token tile and k32 step gives its four A registers (the
//     quantizer stores K in the lane order of int8_mma.cuh);
//   - weights: one 8-byte shared load per 8-row tile gives 16 codes per lane, lifted to INT8 in
//     registers (Q4: 16q, Q5: 8q plus a 16-bit high-plane load);
//   - two IMMAs per (token tile, row tile), the first seeded with kInt8MagicSeed, then per
//     accumulator r = fma(f, w', -1.5 * 2^23 * w') and acc = fma(r, xs, acc), where
//     w' = ws / 16 (Q4) or ws / 8 (Q5) undoes the exact code lift.
//
// Pipeline. Each stage is one quant group: the activation tile, the weight code tile and the
// activation scales, all cp.async. The FP16 weight scales and the Q5 high plane are staged per
// pair of groups (4 and 16 bytes per row), because a pair is the smallest aligned cp.async unit of
// both planes; row-split-k128-v1 pads K to 128, so every row has an even group count. A stage-S
// pipeline keeps S - 1 groups in flight and needs one barrier per group: the prefetch issued after
// iteration g's barrier targets the slot iteration g - 1 read.
//
// Weight streaming. A stage reads 32 code bytes per row (plus 8 high-plane and 2 scale bytes), and
// rows lie a whole K apart, so at small T, where the contraction streams weights, those short runs
// reach DRAM at a fraction of its bandwidth. A schedule's WeightPrefetch puts the L2::256B prefetch
// hint on every weight copy, which pulls the next groups of the row into L2 with it: at T = 1 the
// Q5 [5120, 17408] residual contraction takes 96 instead of 564 us on RTX 4090. On the 128-token
// schedules, toggling only the hint at T = 1024 to 4096 measured it never slower and up to 4%
// faster (docs/maintainer/linear-benchmark.md section 10.4), so every schedule sets it.
//
// Schedules. Since every schedule produces the value above bit for bit, a launcher picks the tile
// per token slice from its width alone and a token's output still does not depend on the call
// width.
//
// Shared-memory layouts per stage:
//   X[BM][64]     INT8 activation codes, lane order; 16-byte chunk c of token row r is stored at
//                 chunk c ^ ((r >> 1) & 3), so each 8-row ldmatrix phase hits 8 bank groups
//   W[BN][32]     packed weight codes of the group; the 8-byte loads of a half warp read one
//                 contiguous 128-byte span
//   Xs[BM]        FP32 activation group scales, permuted per warp by xs_slot
// per group pair:
//   Ws[BN][2]     FP16 weight scales
//   Wh[BN][16]    Q5 high-plane bytes

#include "core/device.h"
#include "ops/common/int8_mma.cuh"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/lora_expand.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

enum class Int8GemmCodec { Q4, Q5 };
enum class Int8GemmEpilogue { Store, AddResidual, SwiGlu, SwiGluLora, StoreLora, AddResidualLora };
// How a lane reads the FP16 weight scales of its two channels: two 2-byte loads, or one 8-byte load
// of both channels' group pairs. Bitwise identical; the choice only moves register allocation, and
// is measured per schedule (the paired load removes the 10-row-tile spill and spills 4-row tiles).
enum class Int8ScaleLoad { Single, Paired };

struct Int8RowSplitStorage {
    static constexpr int kGroupK             = 64;
    static constexpr int kCodeBytesPerGroup  = 32;
    static constexpr int kHighBytesPerGroup  = 8;
    static constexpr int kScaleBytesPerGroup = 2;
};

template <Int8GemmCodec Codec_, int WarpsM_, int WarpsN_, int MmaM_, int MmaN_, int Stages_,
          int MinBlocks_, Int8ScaleLoad ScaleLoad_, L2Prefetch WeightPrefetch_>
struct Int8RowSplitGemmSchedule {
    static constexpr Int8GemmCodec kCodec = Codec_;
    static constexpr bool kQ5             = Codec_ == Int8GemmCodec::Q5;

    static constexpr int kWarpsM    = WarpsM_;
    static constexpr int kWarpsN    = WarpsN_;
    static constexpr int kMmaM      = MmaM_; // 16-token tiles per warp
    static constexpr int kMmaN      = MmaN_; // 8-row tiles per warp
    static constexpr int kStages    = Stages_;
    static constexpr int kMinBlocks = MinBlocks_;
    static constexpr bool kPairedScaleLoad = ScaleLoad_ == Int8ScaleLoad::Paired;
    static constexpr L2Prefetch kWeightPrefetch = WeightPrefetch_;

    static constexpr int kWarps     = kWarpsM * kWarpsN;
    static constexpr int kThreads   = kWarps * 32;
    static constexpr int kBlockCols = kWarpsM * kMmaM * 16; // tokens
    static constexpr int kBlockRows = kWarpsN * kMmaN * 8;  // weight rows
    // Group pairs whose scales/high bytes may be resident at once; see the pipeline note.
    static constexpr int kPairSlots = (kStages + 2) / 2;

    static constexpr int kXBytes     = kBlockCols * 64;
    static constexpr int kWBytes     = kBlockRows * Int8RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kXsBytes    = kBlockCols * 4;
    static constexpr int kStageBytes = kXBytes + kWBytes + kXsBytes;
    static constexpr int kWsBytes    = kBlockRows * 4;
    static constexpr int kWhBytes    = kQ5 ? kBlockRows * 16 : 0;
    static constexpr int kPairBytes  = kWsBytes + kWhBytes;

    static constexpr int kPairOffset  = kStages * kStageBytes;
    static constexpr int kSharedBytes = kPairOffset + kPairSlots * kPairBytes;

    // Undoes the exact 16q (Q4) / 8q (Q5) code lift inside the weight scale.
    static constexpr float kScaleLift = kQ5 ? 0.125f : 0.0625f;

    // Xs slot of CTA token r. Inside a warp's 16 * MT tokens, token mi * 16 + h * 8 + j sits at
    // j * 2 * MT + 2 * mi + h, so a lane's 2 * MT scales are contiguous and load as float4s.
    __host__ __device__ static constexpr int xs_slot(int r) {
        const int span = kMmaM * 16;
        const int rr   = r % span;
        return (r - rr) + (rr & 7) * 2 * kMmaM + (rr >> 4) * 2 + ((rr >> 3) & 1);
    }

    static_assert(kMmaM % 2 == 0, "the activation scales of two token tiles load as one float4");
    static_assert(kMmaN % 2 == 0, "the SwiGLU fold splits a warp's row tiles into gate and up");
    static_assert(kStages >= 3, "the single-barrier pipeline needs at least three stages");
    static_assert(kStageBytes % 16 == 0 && kPairBytes % 16 == 0);
    // Ada allows 100 KiB of dynamic shared memory per block; the driver reserves 1 KiB.
    static_assert(kSharedBytes <= 99 * 1024, "INT8 GEMM exceeds the dynamic shared budget");
};

// One contiguous weight-row range with its destination. The pointers are already advanced to the
// range's first weight row and first output channel. `tile_end` is the exclusive end of the range's
// row tiles in the launch's blockIdx.y space.
struct Int8GemmJob {
    const std::uint8_t* codes   = nullptr;
    const std::uint8_t* high    = nullptr; // Q5 only
    const std::uint8_t* scales  = nullptr;
    __nv_bfloat16* out          = nullptr;
    std::int32_t rows           = 0; // SwiGlu: the intermediate width (gate rows)
    std::int32_t out_row_stride = 0;
    std::int32_t tile_end       = 0;
    // StoreLora/AddResidualLora: the LoRA site that corrects the range, negative for none, and
    // the site row of its first row.
    std::int32_t lora_site = -1;
    std::int32_t lora_row  = 0;
};

inline constexpr int kInt8GemmMaxJobs = 4;

struct Int8GemmArgs {
    const std::int8_t* xq  = nullptr; // [cols][padded_k], lane order
    const float* xs        = nullptr; // [padded_k / 64][cols]
    std::int32_t cols      = 0;       // tokens
    std::int32_t padded_k  = 0;       // the weight's K_pad
    std::int32_t job_count = 0;
    Int8GemmJob jobs[kInt8GemmMaxJobs];
    // Read by the LoRA epilogues only, which seed the accumulators with it before the K loop. The
    // SwiGluLora sites' rows are the job's intermediate rows.
    LoraExpand lora;
};

// clang-format off
template <class Schedule_, Int8GemmEpilogue Epilogue, bool Full>
__global__ __launch_bounds__(Schedule_::kThreads, Schedule_::kMinBlocks)
void int8_rowsplit_gemm_kernel(const __grid_constant__ Int8GemmArgs args) {
    // clang-format on
    using S             = Schedule_;
    constexpr int BM    = S::kBlockCols;
    constexpr int BN    = S::kBlockRows;
    constexpr int MT    = S::kMmaM;
    constexpr int NT    = S::kMmaN;
    constexpr int ST    = S::kStages;
    constexpr int PS    = S::kPairSlots;
    constexpr int NTH   = S::kThreads;
    constexpr bool kQ5  = S::kQ5;
    constexpr bool kGlu =
        Epilogue == Int8GemmEpilogue::SwiGlu || Epilogue == Int8GemmEpilogue::SwiGluLora;

    extern __shared__ __align__(16) std::uint8_t smem[];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp / S::kWarpsN;
    const int wn   = warp % S::kWarpsN;
    const int gr   = lane >> 2;
    const int gc   = lane & 3;

    // Job of this row tile. The select chain keeps the parameter reads compile-time indexed.
    const int tile  = static_cast<int>(blockIdx.y);
    Int8GemmJob job = args.jobs[0];
    int tile_begin  = 0;
#pragma unroll
    for (int j = 1; j < kInt8GemmMaxJobs; ++j) {
        if (j < args.job_count && tile >= args.jobs[j - 1].tile_end) {
            tile_begin = args.jobs[j - 1].tile_end;
            job        = args.jobs[j];
        }
    }

    const int t0       = static_cast<int>(blockIdx.x) * BM;
    const int cols     = args.cols;
    const int padded_k = args.padded_k;
    const int n_groups = padded_k / Int8RowSplitStorage::kGroupK;
    // Store/AddResidual: staged row r is weight row n0 + r. SwiGlu: the first BN / 2 staged rows
    // are gate rows m0 + r and the rest the matching up rows I + m0 + r - BN / 2.
    const int n0 = (tile - tile_begin) * (kGlu ? BN / 2 : BN);

    auto weight_row = [&](int r) -> int {
        if constexpr (kGlu) {
            return r < BN / 2 ? n0 + r : job.rows + n0 + (r - BN / 2);
        } else {
            return n0 + r;
        }
    };
    auto row_valid = [&](int r) -> bool {
        if constexpr (kGlu) {
            return n0 + (r % (BN / 2)) < job.rows;
        } else {
            return n0 + r < job.rows;
        }
    };
    // Staged row of this warp's 8-row tile ni. SwiGlu: tiles [0, NT/2) are gate, the rest up.
    auto tile_row = [&](int ni) -> int {
        if constexpr (kGlu) {
            return ni < NT / 2 ? wn * (NT / 2) * 8 + ni * 8
                               : BN / 2 + wn * (NT / 2) * 8 + (ni - NT / 2) * 8;
        } else {
            return wn * NT * 8 + ni * 8;
        }
    };

    const std::int8_t* xq   = args.xq;
    const float* xs         = args.xs;
    const std::uint8_t* wc  = job.codes;
    const std::uint8_t* wh  = job.high;
    const std::uint8_t* wsc = job.scales;

    auto load_stage = [&](int slot, int g) {
        std::uint8_t* base = smem + slot * S::kStageBytes;
        // Activation codes: BM rows x 4 chunks.
#pragma unroll
        for (int i = 0; i < (BM * 4 + NTH - 1) / NTH; ++i) {
            const int item = tid + i * NTH;
            if ((BM * 4) % NTH == 0 || item < BM * 4) {
                const int r       = item >> 2;
                const int c       = item & 3;
                std::uint8_t* dst = base + r * 64 + ((c ^ ((r >> 1) & 3)) * 16);
                const std::int8_t* src =
                    xq + static_cast<std::int64_t>(t0 + r) * padded_k + g * 64 + c * 16;
                if (Full || t0 + r < cols) {
                    cp_async<16, Cache::cg>(dst, src);
                } else {
                    cp_async_zfill<16, Cache::cg>(dst, xq, 0);
                }
            }
        }
        // Weight codes: BN rows x 2 chunks.
        std::uint8_t* wdst = base + S::kXBytes;
#pragma unroll
        for (int i = 0; i < (BN * 2 + NTH - 1) / NTH; ++i) {
            const int item = tid + i * NTH;
            if ((BN * 2) % NTH == 0 || item < BN * 2) {
                const int r       = item >> 1;
                const int c       = item & 1;
                std::uint8_t* dst = wdst + r * 32 + c * 16;
                if (Full || row_valid(r)) {
                    const std::int64_t gi = static_cast<std::int64_t>(weight_row(r)) * n_groups + g;
                    cp_async<16, Cache::cg, S::kWeightPrefetch>(dst, wc + gi * 32 + c * 16);
                } else {
                    cp_async_zfill<16, Cache::cg>(dst, wc, 0);
                }
            }
        }
        // Activation group scales.
        float* xsdst = reinterpret_cast<float*>(base + S::kXBytes + S::kWBytes);
#pragma unroll
        for (int i = 0; i < (BM + NTH - 1) / NTH; ++i) {
            const int r = tid + i * NTH;
            if (BM % NTH == 0 || r < BM) {
                const float* src = xs + static_cast<std::int64_t>(g) * cols + t0 + r;
                if (Full || t0 + r < cols) {
                    cp_async<4>(xsdst + S::xs_slot(r), src);
                } else {
                    cp_async_zfill<4>(xsdst + S::xs_slot(r), xs, 0);
                }
            }
        }
        // Weight scales and Q5 high bytes of the group pair (g, g + 1).
        if ((g & 1) == 0) {
            std::uint8_t* pbase = smem + S::kPairOffset + ((g >> 1) % PS) * S::kPairBytes;
#pragma unroll
            for (int i = 0; i < (BN + NTH - 1) / NTH; ++i) {
                const int r = tid + i * NTH;
                if (BN % NTH == 0 || r < BN) {
                    const bool valid      = Full || row_valid(r);
                    const std::int64_t gi = static_cast<std::int64_t>(weight_row(r)) * n_groups + g;
                    if (valid) {
                        cp_async<4, Cache::ca, S::kWeightPrefetch>(pbase + r * 4, wsc + gi * 2);
                    } else {
                        cp_async_zfill<4>(pbase + r * 4, wsc, 0);
                    }
                    if constexpr (kQ5) {
                        std::uint8_t* hdst = pbase + S::kWsBytes + r * 16;
                        if (valid) {
                            cp_async<16, Cache::cg, S::kWeightPrefetch>(hdst, wh + gi * 8);
                        } else {
                            cp_async_zfill<16, Cache::cg>(hdst, wh, 0);
                        }
                    }
                }
            }
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc[mi][ni][c] = 0.0f; }
        }
    }

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < n_groups) { load_stage(s, s); }
        cp_commit();
    }

    if constexpr (Epilogue == Int8GemmEpilogue::SwiGluLora) {
        // Seeds gate and up with the correction while the first stages land; the K loop then
        // accumulates the projection on top.
        lora_expand_mma_tokens_m<2, MT, NT / 2>(
            args.lora, 3u, t0 + wm * MT * 16, cols, n0 + wn * (NT / 2) * 8, job.rows,
            [&](int s, int mi, int ni) -> float(&)[4] { return acc[mi][s * (NT / 2) + ni]; });
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
#pragma unroll
                for (int c = 0; c < 4; ++c) { acc[mi][ni][c] = lora_expand_seed(acc[mi][ni][c]); }
            }
        }
    }
    if constexpr (Epilogue == Int8GemmEpilogue::StoreLora ||
                  Epilogue == Int8GemmEpilogue::AddResidualLora) {
        // As SwiGluLora, over the one site of this tile's job.
        if (job.lora_site >= 0) {
            // Five row tiles at a time keeps the B operands of a 10-tile warp out of the
            // registers the accumulators need.
            lora_expand_chunks<NT, 5>([&]<int C0, int N>() {
                lora_expand_mma_tokens_site<MT, N>(
                    args.lora, job.lora_site, t0 + wm * MT * 16, cols,
                    job.lora_row + n0 + (wn * NT + C0) * 8, job.lora_row + job.rows,
                    [&](int mi, int ni) -> float(&)[4] { return acc[mi][C0 + ni]; });
            });
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[mi][ni][c] = lora_expand_seed(acc[mi][ni][c]);
                    }
                }
            }
        }
    }

#pragma unroll 1
    for (int g = 0; g < n_groups; ++g) {
        // Commit j carries group j: entering iteration g, ST - 1 + g commits exist and groups
        // 0..g must have landed, so at most ST - 2 may still be pending.
        cp_wait<ST - 2>();
        __syncthreads();
        {
            const int next = g + ST - 1;
            if (next < n_groups) { load_stage(next % ST, next); }
            cp_commit();
        }

        const std::uint8_t* base  = smem + (g % ST) * S::kStageBytes;
        const std::uint8_t* xbase = base + (wm * MT * 16) * 64;
        const std::uint8_t* wbase = base + S::kXBytes;
        const float* xsbase       = reinterpret_cast<const float*>(base + S::kXBytes + S::kWBytes);
        const std::uint8_t* pbase = smem + S::kPairOffset + ((g >> 1) % PS) * S::kPairBytes;
        const int parity          = g & 1;

        // A registers of k32 step h: matrices (tokens 0-7, chunk 2h), (8-15, 2h), (0-7, 2h + 1),
        // (8-15, 2h + 1); lane L addresses row L & 7 of matrix L >> 3.
        unsigned af[MT][2][4];
        float xr[MT][2];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m   = lane >> 3;
                const int row = (m & 1) * 8 + (lane & 7);
                const int c   = 2 * h + (m >> 1);
                ldmatrix_x4(
                    af[mi][h][0], af[mi][h][1], af[mi][h][2], af[mi][h][3],
                    smem_addr(xbase + (mi * 16 + row) * 64 + ((c ^ ((row >> 1) & 3)) * 16)));
            }
        }
#pragma unroll
        for (int v = 0; v < MT / 2; ++v) {
            const float4 q =
                *reinterpret_cast<const float4*>(xsbase + wm * MT * 16 + gr * 2 * MT + 4 * v);
            xr[2 * v][0]     = q.x;
            xr[2 * v][1]     = q.y;
            xr[2 * v + 1][0] = q.z;
            xr[2 * v + 1][1] = q.w;
        }

#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int r8  = tile_row(ni);
            const uint2 w = *reinterpret_cast<const uint2*>(wbase + (r8 + gr) * 32 + gc * 8);
            unsigned b[4];
            if constexpr (kQ5) {
                const std::uint32_t h = *reinterpret_cast<const std::uint16_t*>(
                    pbase + S::kWsBytes + (r8 + gr) * 16 + parity * 8 + gc * 2);
                b[0] = q5_lift_even(w.x, h);
                b[1] = q5_lift_odd(w.x, h);
                b[2] = q5_lift_even(w.y, h >> 8);
                b[3] = q5_lift_odd(w.y, h >> 8);
            } else {
                b[0] = q4_lift_even(w.x);
                b[1] = q4_lift_odd(w.x);
                b[2] = q4_lift_even(w.y);
                b[3] = q4_lift_odd(w.y);
            }
            // Weight scales of the accumulator's two channels 2gc and 2gc + 1.
            std::uint16_t s0;
            std::uint16_t s1;
            if constexpr (S::kPairedScaleLoad) {
                const uint2 sc = *reinterpret_cast<const uint2*>(pbase + (r8 + 2 * gc) * 4);
                s0             = static_cast<std::uint16_t>(parity ? sc.x >> 16 : sc.x);
                s1             = static_cast<std::uint16_t>(parity ? sc.y >> 16 : sc.y);
            } else {
                const std::uint16_t* ws16 = reinterpret_cast<const std::uint16_t*>(pbase);
                s0                        = ws16[(r8 + 2 * gc) * 2 + parity];
                s1                        = ws16[(r8 + 2 * gc + 1) * 2 + parity];
            }
            const float w0  = __half2float(__ushort_as_half(s0)) * S::kScaleLift;
            const float w1  = __half2float(__ushort_as_half(s1)) * S::kScaleLift;
            const float nb0 = w0 * -kInt8MagicBias;
            const float nb1 = w1 * -kInt8MagicBias;

#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                int d[4];
                mma_s8_seeded(d, af[mi][0], b[0], b[1], kInt8MagicSeed);
                mma_s8_accumulate(d, af[mi][1], b[2], b[3]);
                const float r0 = __fmaf_rn(__int_as_float(d[0]), w0, nb0);
                const float r1 = __fmaf_rn(__int_as_float(d[1]), w1, nb1);
                const float r2 = __fmaf_rn(__int_as_float(d[2]), w0, nb0);
                const float r3 = __fmaf_rn(__int_as_float(d[3]), w1, nb1);
                acc[mi][ni][0] = __fmaf_rn(r0, xr[mi][0], acc[mi][ni][0]);
                acc[mi][ni][1] = __fmaf_rn(r1, xr[mi][0], acc[mi][ni][1]);
                acc[mi][ni][2] = __fmaf_rn(r2, xr[mi][1], acc[mi][ni][2]);
                acc[mi][ni][3] = __fmaf_rn(r3, xr[mi][1], acc[mi][ni][3]);
            }
        }
    }
    cp_wait<0>();

    // ---- epilogue ------------------------------------------------------------------------------
    // Accumulator (mi, ni) holds tokens gr and gr + 8 of its token tile and channels 2gc, 2gc + 1
    // of its row tile, so every store is one BF16 pair.
    __nv_bfloat16* out   = job.out;
    const int out_stride = job.out_row_stride;
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int t = t0 + wm * MT * 16 + mi * 16 + gr + half * 8;
            if (!Full && t >= cols) { continue; }
            __nv_bfloat16* orow = out + static_cast<std::int64_t>(t) * out_stride;
            if constexpr (kGlu) {
#pragma unroll
                for (int ni = 0; ni < NT / 2; ++ni) {
                    const int n = n0 + wn * (NT / 2) * 8 + ni * 8 + 2 * gc;
                    if (!Full && n >= job.rows) { continue; }
                    const float* gv = &acc[mi][ni][2 * half];
                    const float* uv = &acc[mi][ni + NT / 2][2 * half];
                    *reinterpret_cast<__nv_bfloat162*>(orow + n) =
                        __halves2bfloat162(__float2bfloat16_rn(silu(gv[0]) * uv[0]),
                                           __float2bfloat16_rn(silu(gv[1]) * uv[1]));
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int n = n0 + wn * NT * 8 + ni * 8 + 2 * gc;
                    if (!Full && n >= job.rows) { continue; }
                    const float* v = &acc[mi][ni][2 * half];
                    auto* dst      = reinterpret_cast<__nv_bfloat162*>(orow + n);
                    if constexpr (Epilogue == Int8GemmEpilogue::AddResidual ||
                                  Epilogue == Int8GemmEpilogue::AddResidualLora) {
                        const __nv_bfloat162 old = *dst;
                        *dst =
                            __halves2bfloat162(__float2bfloat16_rn(__bfloat162float(old.x) + v[0]),
                                               __float2bfloat16_rn(__bfloat162float(old.y) + v[1]));
                    } else {
                        *dst = __halves2bfloat162(__float2bfloat16_rn(v[0]),
                                                  __float2bfloat16_rn(v[1]));
                    }
                }
            }
        }
    }
}

template <class Schedule, Int8GemmEpilogue Epilogue, bool Full>
void launch_int8_rowsplit_gemm_grid(const Int8GemmArgs& args, dim3 grid, cudaStream_t stream) {
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(int8_rowsplit_gemm_kernel<Schedule, Epilogue, Full>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        Schedule::kSharedBytes));
        return true;
    }();
    (void)configured;
    int8_rowsplit_gemm_kernel<Schedule, Epilogue, Full>
        <<<grid, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

// Fills each job's tile_end and launches one grid over every job's row tiles, token tiles fastest
// so the CTAs that share a weight tile run together and the weights stream from DRAM once.
template <class Schedule, Int8GemmEpilogue Epilogue>
void launch_int8_rowsplit_gemm(Int8GemmArgs args, cudaStream_t stream) {
    constexpr int kTileRows =
        Epilogue == Int8GemmEpilogue::SwiGlu || Epilogue == Int8GemmEpilogue::SwiGluLora
            ? Schedule::kBlockRows / 2
            : Schedule::kBlockRows;
    bool full = args.cols % Schedule::kBlockCols == 0;
    int tiles = 0;
    for (int j = 0; j < args.job_count; ++j) {
        tiles += div_up(args.jobs[j].rows, kTileRows);
        args.jobs[j].tile_end = tiles;
        full                  = full && args.jobs[j].rows % kTileRows == 0;
    }
    const dim3 grid(static_cast<unsigned>(div_up(args.cols, Schedule::kBlockCols)),
                    static_cast<unsigned>(tiles));
    if (full) {
        launch_int8_rowsplit_gemm_grid<Schedule, Epilogue, true>(args, grid, stream);
    } else {
        launch_int8_rowsplit_gemm_grid<Schedule, Epilogue, false>(args, grid, stream);
    }
}

} // namespace ninfer::ops::detail
