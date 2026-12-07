// ninfer::ops::detail - gated residual (four-stream hyper-connection) kernels for sm_89.
//
// Every route evaluates the same private profile:
//   z   = BF16(r * (1+g)), the MMA operand of the down and inject rows; a K slice never crosses a
//         stream, so the stream's 1/rms factors out of a slice partial: a = sum_s rho_s * P_s;
//   u   = BF16(silu(a/S)), the operand of the up rows;
//   b   = Wu u in FP32; x = (1/S) sum_s sigmoid(b) * n with n = r * rho * (1+g) in FP32;
//   w   = 2 sigmoid(c/S), c the FP32 inject dot over the same z.
// W8 codes are dequantized to BF16 operands (q * scale rounded once). Every reduction is FP32 in a
// fixed order, so a call is bit-reproducible. The combined or expanded residual is written in the
// up stage, once per element by the thread that read it, so residual_out may alias h.
//
// Two routes:
//   split (T <= kSplitMaxTokens, one 32-token chunk): one weight-parallel launch. 16 K slices x
//     (16 down row blocks + the inject block) publish FP32 partials; the last CTA of each row block
//     reduces the 16 slices into u (the inject block also rho and w) and bumps the ready counter;
//     64 up CTAs (32 features x 4 streams) prefetch their Wu rows, wait for the counter and run the
//     up GEMM with the gated mean. Up CTAs wait only on down CTAs, whose block indices are lower
//     and which are therefore dispatched first, so every wait makes progress.
//   full (T > kSplitMaxTokens): down_full runs 32 columns x all 256 rows per CTA. While the
//     column blocks cannot fill the GPU it splits K into full_ksplit(T) stream-aligned slices that
//     down_finalize reduces into u, rho and w; otherwise one CTA covers all of K and writes them
//     itself. up_full keeps its dequantized Wu fragments in registers and streams 32-token u tiles.

#include "ops/gated_residual/launch.h"

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using bf16   = __nv_bfloat16;
using Source = GatedResidualSource;

constexpr int kS  = 4;
constexpr int kH  = 2048;
constexpr int kHS = kS * kH;
constexpr int kR  = 256;
constexpr int kRI = kR + kS; // partial rows: down rows then inject rows

constexpr int kThreads = 256;

// Split route geometry.
constexpr int kSlice          = 512;
constexpr int kSlices         = kHS / kSlice; // 16
constexpr int kSlicesPerStream = kSlices / kS; // 4
constexpr int kRowBlock       = 16;
constexpr int kRowBlocks      = kR / kRowBlock; // 16 down row blocks (+1 inject block)
constexpr int kChunk          = 32;
constexpr int kUpDT           = 32;
constexpr int kUpPerChunk     = kH / kUpDT; // 64
constexpr int kUpGroups       = kR / 32;
static_assert(kSyncPerChunk == kRowBlocks + 4);
static_assert(kSplitMaxTokens % kChunk == 0);

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("gated_residual ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

__device__ __forceinline__ void unpack8(uint4 v, float f[8]) {
    f[0] = __uint_as_float(v.x << 16);
    f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16);
    f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16);
    f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16);
    f[7] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ void unpack4(uint2 v, float f[4]) {
    f[0] = __uint_as_float(v.x << 16);
    f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16);
    f[3] = __uint_as_float(v.y & 0xffff0000u);
}

__device__ __forceinline__ std::uint32_t pack2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ float round_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float sigmoid_f(float v) { return 1.0F / (1.0F + expf(-v)); }

__device__ __forceinline__ float silu_f(float v) { return v / (1.0F + expf(-v)); }

// The one combine rounding; the down and up stages evaluate it identically.
__device__ __forceinline__ float combine_value(float h, float coefficient, float y) {
    return round_bf16(fmaf(coefficient, y, h));
}

// GPU-scope acquire load for the split route's hand-over counter.
__device__ __forceinline__ int load_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float code_value(uint2 v, int j) {
    const std::uint32_t word = j < 4 ? v.x : v.y;
    return static_cast<float>(static_cast<std::int8_t>((word >> ((j & 3) * 8)) & 0xffu));
}

__device__ __forceinline__ float scale_half(std::uint32_t pair, int g) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>((pair >> (16 * g)) & 0xffffu)));
}

// A fragments of one 32-column W8 group for the two m16n8k16 steps. Lane (gid, lid) holds codes
// 8*lid..8*lid+7 of rows gid and gid+8; K is permuted consistently with the B operand, so the
// first step covers physical columns 8*lid+{0..3} and the second 8*lid+{4..7}.
__device__ __forceinline__ void dequant_group(uint2 lo, uint2 hi, float s_lo, float s_hi,
                                              std::uint32_t a[2][4]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int j = 4 * m;
        a[m][0] = pack2(code_value(lo, j) * s_lo, code_value(lo, j + 1) * s_lo);
        a[m][1] = pack2(code_value(hi, j) * s_hi, code_value(hi, j + 1) * s_hi);
        a[m][2] = pack2(code_value(lo, j + 2) * s_lo, code_value(lo, j + 3) * s_lo);
        a[m][3] = pack2(code_value(hi, j + 2) * s_hi, code_value(hi, j + 3) * s_hi);
    }
}

__device__ __forceinline__ void mma_group(float acc[4], const std::uint32_t a[2][4], uint4 b) {
    mma_bf16(acc[0], acc[1], acc[2], acc[3], a[0][0], a[0][1], a[0][2], a[0][3], b.x, b.y);
    mma_bf16(acc[0], acc[1], acc[2], acc[3], a[1][0], a[1][1], a[1][2], a[1][3], b.z, b.w);
}

// A BF16 operand row of 16-byte chunks: odd rows swap the two 4-chunk halves of every 128-byte
// block, so the two rows of a quarter-warp B load hit all 32 banks.
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) { return chunk ^ ((row & 1) << 2); }

// ---- split route ------------------------------------------------------------------------------
//
// Per 32-token chunk the launch holds kSlices x Blocks down CTAs, Blocks = 16 down row blocks plus,
// in the sublayer form, one inject block (the four inject rows as BF16 A rows, 12 zero rows), then
// kUpPerChunk up CTAs. Chunks follow each other in block order, so an up CTA waits only on lower
// block indices. Three CTAs fit an SM, so a decode call is resident at once and the up CTAs'
// weight stream overlaps the down hand-over.

template <bool Inject>
inline constexpr int kBlocks = kRowBlocks + (Inject ? 1 : 0);

template <bool Inject>
inline constexpr int kChunkCtas = kSlices * kBlocks<Inject> + kUpPerChunk;

struct SplitSync {
    int* rows;   // [kRowBlocks + 1] slice arrivals of each row block
    int* ready;  // finished row blocks
    int* done;   // up CTAs past the wait
    int* issued; // down CTAs whose weight loads are issued
};

__device__ __forceinline__ SplitSync split_sync(const GatedResidualParams& p, int chunk) {
    int* base = p.sync + chunk * kSyncPerChunk;
    return {base, base + kRowBlocks + 1, base + kRowBlocks + 2, base + kRowBlocks + 3};
}

// The residual words behind one lane's B fragments of a token: columns kc + 32 q + [0,8).
template <Source Src>
struct FragRaw {
    uint4 h[2];
    uint4 y[Src == Source::Combine ? 2 : 1];
    float coefficient;
};

template <Source Src>
__device__ __forceinline__ void frag_load(const GatedResidualParams& p, int kc, int t, bool valid,
                                          FragRaw<Src>& raw) {
    if (!valid) { return; }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int i0 = kc + q * 32;
        if constexpr (Src == Source::Expand) {
            raw.h[q] = load_vec<uint4>(p.h + static_cast<std::size_t>(t) * kH + (i0 & (kH - 1)));
        } else {
            raw.h[q] = load_vec<uint4>(p.h + static_cast<std::size_t>(t) * kHS + i0);
            if constexpr (Src == Source::Combine) {
                raw.y[q] = load_vec<uint4>(p.y + static_cast<std::size_t>(t) * kH + (i0 & (kH - 1)));
            }
        }
    }
    if constexpr (Src == Source::Combine) { raw.coefficient = p.w_prev[t * kS + kc / kH]; }
}

// Down CTA (chunk, slice, rb): rows [16 rb, 16 rb + 16) (or the inject rows) over K columns
// [512 slice, +512) of the chunk's tokens. Warp w owns K columns kc = 512 slice + 64 w + [0,64);
// lane (gid, lid) forms its own B fragments, z of token 8 nt + gid at columns kc + 32 q + 8 lid +
// [0,8), straight from the residual, and its share of that token's sum of squares. Every block
// keeps its own copy of the slice sums of squares, so a block's last CTA reads only what its own
// slices wrote.
template <Source Src, bool Inject>
__device__ __forceinline__ void split_down(const GatedResidualParams& p, int chunk, int slice,
                                           int rb, unsigned char* smem) {
    __shared__ int last;
    __shared__ float ssw[kThreads / 32][kChunk];
    const int t0      = chunk * kChunk;
    const int tc      = min(kChunk, p.T - t0);
    const int ntc     = (tc + 7) / 8;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int lid     = lane & 3;
    const int kbase   = slice * kSlice;
    const int kc      = kbase + warp * 64 + 8 * lid;
    const bool inject = Inject && rb == kRowBlocks;

    // The activations are few bytes: issue them ahead of the weight stream.
    FragRaw<Src> next{};
    frag_load<Src>(p, kc, t0 + gid, gid < tc, next);
    uint4 gain_raw[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) { gain_raw[q] = load_ldg<uint4>(p.norm + kc + q * 32); }

    // Weights. A down row block holds W8 codes and scales; the inject block holds BF16 words of
    // rows gid < 4 (code_lo/code_hi of group q carry 8 BF16 values of one row).
    const int row_lo = rb * kRowBlock + gid;
    const int row_hi = row_lo + 8;
    const int g0     = (kbase + warp * 64) / 32;
    uint2 code_lo[2], code_hi[2];
    std::uint32_t scale_lo = 0, scale_hi = 0;
    if (inject) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint4 v{0, 0, 0, 0};
            if (gid < kS) {
                v = load_ldg<uint4>(p.inject + static_cast<std::size_t>(gid) * kHS + kc + q * 32);
            }
            code_lo[q] = make_uint2(v.x, v.y);
            code_hi[q] = make_uint2(v.z, v.w);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            code_lo[q] = load_ldg<uint2>(p.down_codes + static_cast<std::size_t>(row_lo) * kHS +
                                         (g0 + q) * 32 + 8 * lid);
            code_hi[q] = load_ldg<uint2>(p.down_codes + static_cast<std::size_t>(row_hi) * kHS +
                                         (g0 + q) * 32 + 8 * lid);
        }
        scale_lo = load_ldg<std::uint32_t>(p.down_scales +
                                           (static_cast<std::size_t>(row_lo) * (kHS / 32) + g0) * 2);
        scale_hi = load_ldg<std::uint32_t>(p.down_scales +
                                           (static_cast<std::size_t>(row_hi) * (kHS / 32) + g0) * 2);
    }
    const SplitSync sync = split_sync(p, chunk);
    if (tid == 0) { atomicAdd(sync.issued, 1); }

    float acc[kChunk / 8][4];
#pragma unroll
    for (int nt = 0; nt < kChunk / 8; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0F;
        if (nt < ntc) {
            const FragRaw<Src> cur = next;
            const bool valid       = nt * 8 + gid < tc;
            if (nt + 1 < ntc) {
                frag_load<Src>(p, kc, t0 + (nt + 1) * 8 + gid, (nt + 1) * 8 + gid < tc, next);
            }
            uint4 b[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            float ss   = 0.0F;
            if (valid) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    float r[8], gain[8], z[8];
                    unpack8(cur.h[q], r);
                    if constexpr (Src == Source::Combine) {
                        float y[8];
                        unpack8(cur.y[q], y);
#pragma unroll
                        for (int j = 0; j < 8; ++j) { r[j] = combine_value(r[j], cur.coefficient, y[j]); }
                    }
                    unpack8(gain_raw[q], gain);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ss   = fmaf(r[j], r[j], ss);
                        z[j] = round_bf16(r[j] * (gain[j] + 1.0F));
                    }
                    b[q] = make_uint4(pack2(z[0], z[1]), pack2(z[2], z[3]), pack2(z[4], z[5]),
                                      pack2(z[6], z[7]));
                }
            }
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            if (lid == 0) { ssw[warp][nt * 8 + gid] = ss; }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                std::uint32_t a[2][4];
                if (inject) {
                    // Row gid's BF16 columns 8*lid + {0..7} in the dequant_group fragment order.
                    a[0][0] = code_lo[q].x;
                    a[0][2] = code_lo[q].y;
                    a[1][0] = code_hi[q].x;
                    a[1][2] = code_hi[q].y;
                    a[0][1] = a[0][3] = a[1][1] = a[1][3] = 0U;
                } else {
                    dequant_group(code_lo[q], code_hi[q], scale_half(scale_lo, q),
                                  scale_half(scale_hi, q), a);
                }
                mma_group(acc[nt], a, b[q]);
            }
        }
    }

    // Fixed-order cross-warp reductions: the eight K ranges of every row, and of every token's
    // sum of squares.
    const int cols = ntc * 8;
    const int rows = inject ? kS : kRowBlock;
    const int row0 = inject ? kR : rb * kRowBlock;
    float* rs      = reinterpret_cast<float*>(smem); // [8 warps][16 rows][cols]
#pragma unroll
    for (int nt = 0; nt < kChunk / 8; ++nt) {
        if (nt < ntc) {
            const int c = nt * 8 + 2 * lid;
            float* base = rs + warp * kRowBlock * cols;
            base[gid * cols + c]           = acc[nt][0];
            base[gid * cols + c + 1]       = acc[nt][1];
            base[(gid + 8) * cols + c]     = acc[nt][2];
            base[(gid + 8) * cols + c + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (tid < tc) {
        float ss = 0.0F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) { ss += ssw[w][tid]; }
        p.sumsq[(static_cast<std::size_t>(rb) * kSlices + slice) * p.T + t0 + tid] = ss;
    }
    for (int item = tid; item < rows * tc; item += kThreads) {
        const int r   = item % rows;
        const int col = item / rows;
        float total   = 0.0F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) { total += rs[(w * kRowBlock + r) * cols + col]; }
        p.part[(static_cast<std::size_t>(slice) * p.T + t0 + col) * kRI + row0 + r] = total;
    }

    // Arrival (one releasing thread after the CTA barrier); the block's last slice reduces it.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(sync.rows + rb, 1) == kSlices - 1 ? 1 : 0;
        if (last != 0) {
            __threadfence();
            sync.rows[rb] = 0;
        }
    }
    __syncthreads();
    if (last == 0) { return; }

    // The first item's slice partials are loaded alongside the sums of squares.
    float first[kSlices];
    if (tid < rows * tc) {
        const int t = t0 + tid / rows;
#pragma unroll
        for (int q = 0; q < kSlices; ++q) {
            first[q] = __ldcg(p.part + (static_cast<std::size_t>(q) * p.T + t) * kRI + row0 + tid % rows);
        }
    }
    // rho of the chunk's tokens from this block's slice sums of squares.
    float* rho = reinterpret_cast<float*>(ssw); // [tc][S]
    if (tid < tc * kS) {
        const int t = t0 + tid / kS;
        const int s = tid % kS;
        float ss    = 0.0F;
#pragma unroll
        for (int q = 0; q < kSlicesPerStream; ++q) {
            ss += __ldcg(p.sumsq + (static_cast<std::size_t>(rb) * kSlices + s * kSlicesPerStream + q) *
                                       p.T +
                         t);
        }
        const float value = 1.0F / sqrtf(ss * (1.0F / kH) + p.eps);
        rho[tid]          = value;
        if (rb == 0) { p.inv[t * kS + s] = value; }
    }
    __syncthreads();
    for (int item = tid; item < rows * tc; item += kThreads) {
        const int r  = item % rows;
        const int tl = item / rows;
        const int t  = t0 + tl;
        float part[kSlices];
#pragma unroll
        for (int q = 0; q < kSlices; ++q) {
            part[q] = item == tid ? first[q]
                                  : __ldcg(p.part + (static_cast<std::size_t>(q) * p.T + t) * kRI + row0 + r);
        }
        float a = 0.0F;
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            float partial = 0.0F;
#pragma unroll
            for (int q = 0; q < kSlicesPerStream; ++q) { partial += part[s * kSlicesPerStream + q]; }
            a = fmaf(rho[tl * kS + s], partial, a);
        }
        if (inject) {
            p.w_out[t * kS + r] = 2.0F * sigmoid_f(a * (1.0F / kS));
        } else {
            p.u[static_cast<std::size_t>(t) * kR + row0 + r] =
                __float2bfloat16_rn(silu_f(a * (1.0F / kS)));
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        atomicAdd(sync.ready, 1);
    }
}

// Up CTA shared memory: the u stage (aliased by cs after the MMA) and the epilogue operands, which
// are copied before the wait.
constexpr int kUpStageBytes = kChunk * kR * static_cast<int>(sizeof(bf16));              // 16 KiB
constexpr int kUpHOffset    = kUpStageBytes;                                              // [S][t][32]
constexpr int kUpYOffset    = kUpHOffset + kS * kChunk * kUpDT * static_cast<int>(sizeof(bf16));
constexpr int kUpCOffset    = kUpYOffset + kChunk * kUpDT * static_cast<int>(sizeof(bf16)); // [t][S]
constexpr int kUpGOffset    = kUpCOffset + kChunk * kS * static_cast<int>(sizeof(float));   // [S][32]
constexpr int kUpSmemBytes  = kUpGOffset + kS * kUpDT * static_cast<int>(sizeof(bf16));
static_assert(kS * kChunk * kUpDT * sizeof(float) <= kUpStageBytes);

// cs[s][t][d]: features of a token row are XOR-permuted in 8-float blocks by bits 1-2 of the token,
// which makes both the fragment stores and the epilogue float4 loads conflict-free.
__device__ __forceinline__ int cs_index(int s, int t, int d) {
    return (s * kChunk + t) * kUpDT + (d ^ (((t >> 1) & 3) << 3));
}

// Up CTA (chunk, d-block): rows s*H + d0 + [0,32) of Wu for every stream s, eight m-tiles; warp w
// owns m-tile (stream w/2, half w%2) over the full K. Epilogue thread (tl = tid/8, dq = tid%8)
// owns features d0 + 4 dq + [0,4) of token tl for all four streams.
template <Source Src, bool Inject>
__device__ __forceinline__ void split_up(const GatedResidualParams& p, int chunk, int dblock,
                                         unsigned char* smem) {
    const int d0    = dblock * kUpDT;
    const int t0    = chunk * kChunk;
    const int tc    = min(kChunk, p.T - t0);
    const int ntc   = (tc + 7) / 8;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const int s_mt  = warp >> 1;
    const int dl_mt = (warp & 1) * 16;
    const int row_lo = s_mt * kH + d0 + dl_mt + gid;
    const int row_hi = row_lo + 8;

    // The down weights go to DRAM first: their hand-over is the longer chain.
    const SplitSync sync = split_sync(p, chunk);
    if (tid == 0) {
        while (load_acquire(sync.issued) < kSlices * kBlocks<Inject>) {}
    }
    __syncthreads();

    uint2 code_lo[kUpGroups], code_hi[kUpGroups];
#pragma unroll
    for (int q = 0; q < kUpGroups; ++q) {
        code_lo[q] = load_ldg<uint2>(p.up_codes + static_cast<std::size_t>(row_lo) * kR + q * 32 + 8 * lid);
        code_hi[q] = load_ldg<uint2>(p.up_codes + static_cast<std::size_t>(row_hi) * kR + q * 32 + 8 * lid);
    }
    const uint4 scale_lo = load_ldg<uint4>(p.up_scales + static_cast<std::size_t>(row_lo) * 16);
    const uint4 scale_hi = load_ldg<uint4>(p.up_scales + static_cast<std::size_t>(row_hi) * 16);

    // Epilogue operands: 16-byte pieces of 8 features.
    bf16* hs  = reinterpret_cast<bf16*>(smem + kUpHOffset);
    bf16* ys  = reinterpret_cast<bf16*>(smem + kUpYOffset);
    float* co = reinterpret_cast<float*>(smem + kUpCOffset);
    bf16* gs  = reinterpret_cast<bf16*>(smem + kUpGOffset);
    constexpr int kHStreams = Src == Source::Expand ? 1 : kS;
    for (int piece = tid; piece < kHStreams * tc * (kUpDT / 8); piece += kThreads) {
        const int c = piece % (kUpDT / 8);
        const int t = (piece / (kUpDT / 8)) % tc;
        const int s = piece / (kUpDT / 8) / tc;
        const bf16* src = Src == Source::Expand
                              ? p.h + static_cast<std::size_t>(t0 + t) * kH + d0 + 8 * c
                              : p.h + static_cast<std::size_t>(t0 + t) * kHS + s * kH + d0 + 8 * c;
        cp_async<16, Cache::cg>(hs + (s * kChunk + t) * kUpDT + 8 * c, src);
    }
    if constexpr (Src == Source::Combine) {
        for (int piece = tid; piece < tc * (kUpDT / 8 + 1); piece += kThreads) {
            const int t = piece / (kUpDT / 8 + 1);
            const int c = piece % (kUpDT / 8 + 1);
            if (c < kUpDT / 8) {
                cp_async<16, Cache::cg>(ys + t * kUpDT + 8 * c,
                                        p.y + static_cast<std::size_t>(t0 + t) * kH + d0 + 8 * c);
            } else {
                cp_async<16, Cache::cg>(co + t * kS, p.w_prev + (t0 + t) * kS);
            }
        }
    }
    if (tid < kS * (kUpDT / 8)) {
        const int s = tid / (kUpDT / 8);
        const int c = tid % (kUpDT / 8);
        cp_async<16, Cache::cg>(gs + s * kUpDT + 8 * c, p.norm + s * kH + d0 + 8 * c);
    }
    cp_commit();

    if (tid == 0) {
        while (load_acquire(sync.ready) < kBlocks<Inject>) {}
        // Every up CTA of the chunk is past both waits once `done` completes: reset the counters.
        if (atomicAdd(sync.done, 1) == kUpPerChunk - 1) {
            *sync.ready  = 0;
            *sync.issued = 0;
            *sync.done   = 0;
        }
    }
    __syncthreads();

    // u of the chunk: one cp.async per 16-byte piece, all in flight at once.
    bf16* us = reinterpret_cast<bf16*>(smem); // [t][256] swizzled
    for (int piece = tid; piece < tc * (kR / 8); piece += kThreads) {
        const int t = piece / (kR / 8);
        const int c = piece % (kR / 8);
        cp_async<16, Cache::cg>(us + t * kR + swizzle_chunk(t, c) * 8,
                                p.u + static_cast<std::size_t>(t0 + t) * kR + 8 * c);
    }
    cp_commit();
    const int tl = tid >> 3;
    const int dq = tid & 7;
    float4 rho{0.0F, 0.0F, 0.0F, 0.0F};
    if (tl < tc) { rho = __ldcg(reinterpret_cast<const float4*>(p.inv + (t0 + tl) * kS)); }
    cp_wait<0>();
    __syncthreads();

    float acc[kChunk / 8][4];
#pragma unroll
    for (int nt = 0; nt < kChunk / 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0F; }
    const std::uint32_t sl[4] = {scale_lo.x, scale_lo.y, scale_lo.z, scale_lo.w};
    const std::uint32_t sh[4] = {scale_hi.x, scale_hi.y, scale_hi.z, scale_hi.w};
#pragma unroll
    for (int q = 0; q < kUpGroups; ++q) {
        std::uint32_t a[2][4];
        dequant_group(code_lo[q], code_hi[q], scale_half(sl[q / 2], q & 1), scale_half(sh[q / 2], q & 1), a);
#pragma unroll
        for (int nt = 0; nt < kChunk / 8; ++nt) {
            if (nt < ntc) {
                // Token rows past tc hold stale words; they only feed discarded output columns.
                const int r   = nt * 8 + gid;
                const uint4 b = load_vec<uint4>(us + r * kR + swizzle_chunk(r, q * 4 + lid) * 8);
                mma_group(acc[nt], a, b);
            }
        }
    }
    __syncthreads();
    float* cs = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int nt = 0; nt < kChunk / 8; ++nt) {
        if (nt < ntc) {
            const int c = nt * 8 + 2 * lid;
            const int r = dl_mt + gid;
            cs[cs_index(s_mt, c, r)]         = acc[nt][0];
            cs[cs_index(s_mt, c + 1, r)]     = acc[nt][1];
            cs[cs_index(s_mt, c, r + 8)]     = acc[nt][2];
            cs[cs_index(s_mt, c + 1, r + 8)] = acc[nt][3];
        }
    }
    __syncthreads();

    if (tl < tc) {
        const int t          = t0 + tl;
        const float rhos[kS] = {rho.x, rho.y, rho.z, rho.w};
        float y[4]           = {0.0F, 0.0F, 0.0F, 0.0F};
        float coef[kS]       = {0.0F, 0.0F, 0.0F, 0.0F};
        if constexpr (Src == Source::Combine) {
            unpack4(load_vec<uint2>(ys + tl * kUpDT + 4 * dq), y);
            const float4 c4 = load_vec<float4>(co + tl * kS);
            coef[0] = c4.x;
            coef[1] = c4.y;
            coef[2] = c4.z;
            coef[3] = c4.w;
        }
        float x[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            float r[4], g[4];
            unpack4(load_vec<uint2>(hs + ((Src == Source::Expand ? 0 : s) * kChunk + tl) * kUpDT + 4 * dq), r);
            unpack4(load_vec<uint2>(gs + s * kUpDT + 4 * dq), g);
            if constexpr (Src == Source::Combine) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { r[j] = combine_value(r[j], coef[s], y[j]); }
            }
            if constexpr (Src != Source::Residual) {
                store_vec(p.h_out + static_cast<std::size_t>(t) * kHS + s * kH + d0 + 4 * dq,
                          make_uint2(pack2(r[0], r[1]), pack2(r[2], r[3])));
            }
            const float4 b = load_vec<float4>(cs + cs_index(s, tl, 4 * dq));
            const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float n = r[j] * rhos[s] * (1.0F + g[j]);
                x[j]          = fmaf(sigmoid_f(bv[j]), n, x[j]);
            }
        }
        store_vec(p.x + static_cast<std::size_t>(t) * kH + d0 + 4 * dq,
                  make_uint2(pack2(x[0] * (1.0F / kS), x[1] * (1.0F / kS)),
                             pack2(x[2] * (1.0F / kS), x[3] * (1.0F / kS))));
    }
}

template <Source Src, bool Inject>
__global__ __launch_bounds__(kThreads, 3) void split_kernel(GatedResidualParams p) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int index = static_cast<int>(blockIdx.x);
    const int chunk = index / kChunkCtas<Inject>;
    const int rem   = index % kChunkCtas<Inject>;
    constexpr int kDown = kSlices * kBlocks<Inject>;
    if (rem < kDown) {
        split_down<Src, Inject>(p, chunk, rem / kBlocks<Inject>, rem % kBlocks<Inject>, smem);
    } else {
        split_up<Src, Inject>(p, chunk, rem - kDown, smem);
    }
}

// ---- full route -------------------------------------------------------------------------------

// Full-K down stage for large T: one CTA owns 32 columns and all 256 down rows, streams K in
// 64-wide tiles and keeps two accumulators, the current stream's and the rho-weighted total, so it
// writes u, rho and w directly. Thread (tl = tid / 8, k8 = tid % 8) produces z for column tl and
// tile columns 8*k8..8*k8+7; warp w owns down rows [32w, 32w+32) for all 32 columns.
constexpr int kFullCols    = 32;
constexpr int kFullBK      = 64;
constexpr int kFullPitch   = kFullBK + 32; // 64-byte row skew
constexpr int kFullTiles   = kHS / kFullBK;
constexpr int kTilesStream = kH / kFullBK;

template <Source Src, bool Inject>
struct FullRaw {
    uint4 h, y, gain;
    uint4 inject[Inject ? kS : 1];
    float coefficient;
};

template <Source Src, bool Inject>
__device__ __forceinline__ void load_full_raw(const GatedResidualParams& p, int tile, int t,
                                              bool valid, int k8, FullRaw<Src, Inject>& raw) {
    const int i0 = tile * kFullBK + k8 * 8;
    raw.gain     = load_ldg<uint4>(p.norm + i0);
    if constexpr (Inject) {
#pragma unroll
        for (int k = 0; k < kS; ++k) {
            raw.inject[k] = load_ldg<uint4>(p.inject + static_cast<std::size_t>(k) * kHS + i0);
        }
    }
    if (!valid) { return; }
    if constexpr (Src == Source::Expand) {
        raw.h = load_vec<uint4>(p.h + static_cast<std::size_t>(t) * kH + (i0 & (kH - 1)));
    } else {
        raw.h = load_vec<uint4>(p.h + static_cast<std::size_t>(t) * kHS + i0);
        if constexpr (Src == Source::Combine) {
            raw.y = load_vec<uint4>(p.y + static_cast<std::size_t>(t) * kH + (i0 & (kH - 1)));
            raw.coefficient = p.w_prev[t * kS + i0 / kH];
        }
    }
}

struct FullCodes {
    uint2 code[2][4]; // [group][row slot]
    std::uint32_t scale[4];
};

__device__ __forceinline__ void load_full_codes(const GatedResidualParams& p, int tile,
                                                const int rows[4], int lid, FullCodes& c) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            c.code[g][r] = load_ldg<uint2>(p.down_codes + static_cast<std::size_t>(rows[r]) * kHS +
                                           (tile * 2 + g) * 32 + 8 * lid);
        }
        c.scale[r] = load_ldg<std::uint32_t>(
            p.down_scales + (static_cast<std::size_t>(rows[r]) * (kHS / 32) + tile * 2) * 2);
    }
}

// Partial: CTA (column block, j) covers the ktiles tiles from j*ktiles, all inside one stream, and
// writes its raw down sums, inject sums and sum of squares to part/sumsq slice j for
// down_finalize_kernel. Otherwise the CTA covers all of K and writes u, inv and w itself.
template <Source Src, bool Inject, bool Partial>
__global__ __launch_bounds__(kThreads, Partial ? 2 : 1) void down_full_kernel(GatedResidualParams p,
                                                                              int ktiles) {
    constexpr int kNt = kFullCols / 8;
    __shared__ __align__(16) bf16 bs[2][kFullCols][kFullPitch];
    __shared__ float ssm[kFullCols];
    __shared__ float cm[kFullCols][kS];

    const int kt0  = static_cast<int>(blockIdx.y) * ktiles;
    const int kt1  = kt0 + ktiles;
    const int t0   = static_cast<int>(blockIdx.x) * kFullCols;
    const int tc   = min(kFullCols, p.T - t0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int tl   = tid >> 3;
    const int k8   = tid & 7;
    const bool col_valid = tl < tc;
    const int rows[4] = {warp * 32 + gid, warp * 32 + 8 + gid, warp * 32 + 16 + gid,
                         warp * 32 + 24 + gid};

    float acc_s[2][kNt][4];
    float acc_t[2][kNt][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { acc_s[m][nt][e] = acc_t[m][nt][e] = 0.0F; }
        }
    }
    float ss = 0.0F;
    float ci[kS] = {0.0F, 0.0F, 0.0F, 0.0F};
    float ct[kS] = {0.0F, 0.0F, 0.0F, 0.0F};

    FullRaw<Src, Inject> raw{};
    auto produce = [&](int tile) {
        // Stash the finished stream's column statistics before the first tile of the next one.
        if (!Partial && tile % kTilesStream == 0 && tile > 0) {
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
#pragma unroll
                for (int k = 0; k < kS; ++k) { ci[k] += __shfl_xor_sync(0xffffffffu, ci[k], off); }
            }
            if (k8 == 0) {
                ssm[tl] = ss;
#pragma unroll
                for (int k = 0; k < kS; ++k) { cm[tl][k] = ci[k]; }
            }
            ss = 0.0F;
#pragma unroll
            for (int k = 0; k < kS; ++k) { ci[k] = 0.0F; }
        }
        if (tile >= kt1) { return; }
        uint4 packed{0, 0, 0, 0};
        if (col_valid) {
            float r[8], gain[8];
            unpack8(raw.h, r);
            if constexpr (Src == Source::Combine) {
                float y[8];
                unpack8(raw.y, y);
#pragma unroll
                for (int j = 0; j < 8; ++j) { r[j] = combine_value(r[j], raw.coefficient, y[j]); }
            }
            unpack8(raw.gain, gain);
            float z[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss   = fmaf(r[j], r[j], ss);
                z[j] = round_bf16(r[j] * (gain[j] + 1.0F));
            }
            if constexpr (Inject) {
#pragma unroll
                for (int k = 0; k < kS; ++k) {
                    float wi[8];
                    unpack8(raw.inject[k], wi);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { ci[k] = fmaf(wi[j], z[j], ci[k]); }
                }
            }
            packed = make_uint4(pack2(z[0], z[1]), pack2(z[2], z[3]), pack2(z[4], z[5]),
                                pack2(z[6], z[7]));
        }
        store_vec(&bs[tile & 1][tl][k8 * 8], packed);
    };

    FullCodes cur{}, next{};
    load_full_raw<Src, Inject>(p, kt0, t0 + tl, col_valid, k8, raw);
    load_full_codes(p, kt0, rows, lid, cur);
    produce(kt0);
    load_full_raw<Src, Inject>(p, kt0 + 1, t0 + tl, col_valid, k8, raw);
    __syncthreads();

    for (int kt = kt0; kt < kt1; ++kt) {
        if (kt + 1 < kt1) { load_full_codes(p, kt + 1, rows, lid, next); }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                std::uint32_t a[2][4];
                dequant_group(cur.code[g][2 * m], cur.code[g][2 * m + 1],
                              scale_half(cur.scale[2 * m], g), scale_half(cur.scale[2 * m + 1], g), a);
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    const uint4 b = load_vec<uint4>(&bs[kt & 1][nt * 8 + gid][g * 32 + 8 * lid]);
                    mma_group(acc_s[m][nt], a, b);
                }
            }
        }
        produce(kt + 1);
        if (kt + 2 < kt1) {
            load_full_raw<Src, Inject>(p, kt + 2, t0 + tl, col_valid, k8, raw);
        }
        cur = next;
        __syncthreads();
        if (!Partial && (kt + 1) % kTilesStream == 0) {
            const int s = kt / kTilesStream;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c       = nt * 8 + 2 * lid + e;
                    const float scale = 1.0F / sqrtf(ssm[c] * (1.0F / kH) + p.eps);
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        acc_t[m][nt][e]     = fmaf(scale, acc_s[m][nt][e], acc_t[m][nt][e]);
                        acc_t[m][nt][e + 2] = fmaf(scale, acc_s[m][nt][e + 2], acc_t[m][nt][e + 2]);
                        acc_s[m][nt][e]     = 0.0F;
                        acc_s[m][nt][e + 2] = 0.0F;
                    }
                }
            }
            if (k8 == 0) {
                const float scale = 1.0F / sqrtf(ssm[tl] * (1.0F / kH) + p.eps);
#pragma unroll
                for (int k = 0; k < kS; ++k) { ct[k] = fmaf(scale, cm[tl][k], ct[k]); }
                if (col_valid) { p.inv[(t0 + tl) * kS + s] = scale; }
            }
            // ssm and cm are rewritten only after the next stream's 32 tiles and their barriers.
        }
    }

    const std::size_t slice = static_cast<std::size_t>(blockIdx.y) * p.T; // Partial slice j
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c   = nt * 8 + 2 * lid + (e & 1);
                const int row = rows[2 * m + (e >> 1)];
                if (c < tc) {
                    if constexpr (Partial) {
                        p.part[(slice + t0 + c) * kRI + row] = acc_s[m][nt][e];
                    } else {
                        p.u[static_cast<std::size_t>(t0 + c) * kR + row] =
                            __float2bfloat16_rn(silu_f(acc_t[m][nt][e] * (1.0F / kS)));
                    }
                }
            }
        }
    }
    if constexpr (Partial) {
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
#pragma unroll
            for (int k = 0; k < kS; ++k) { ci[k] += __shfl_xor_sync(0xffffffffu, ci[k], off); }
        }
        if (k8 == 0 && col_valid) {
            p.sumsq[slice + t0 + tl] = ss;
            if constexpr (Inject) {
#pragma unroll
                for (int k = 0; k < kS; ++k) { p.part[(slice + t0 + tl) * kRI + kR + k] = ci[k]; }
            }
        }
    } else if constexpr (Inject) {
        if (k8 == 0 && col_valid) {
#pragma unroll
            for (int k = 0; k < kS; ++k) {
                p.w_out[(t0 + tl) * kS + k] = 2.0F * sigmoid_f(ct[k] * (1.0F / kS));
            }
        }
    }
}

// Reduces the ksplit partial slices of down_full_kernel<Partial>: one CTA per token, thread r owns
// down row r. Slices of a stream are summed in slice order before the stream's 1/rms weight.
template <bool Inject>
__global__ __launch_bounds__(kThreads) void down_finalize_kernel(GatedResidualParams p, int ksplit) {
    const int t   = static_cast<int>(blockIdx.x);
    const int r   = static_cast<int>(threadIdx.x);
    const int per = ksplit / kS;
    const std::size_t stride = static_cast<std::size_t>(p.T) * kRI;
    const float* part = p.part + static_cast<std::size_t>(t) * kRI;
    float rho[kS];
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        float ss = 0.0F;
        for (int j = s * per; j < (s + 1) * per; ++j) { ss += p.sumsq[static_cast<std::size_t>(j) * p.T + t]; }
        rho[s] = 1.0F / sqrtf(ss * (1.0F / kH) + p.eps);
    }
    float a = 0.0F, c = 0.0F;
    const bool inject_row = Inject && r < kS;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        float as = 0.0F, cs = 0.0F;
        for (int j = s * per; j < (s + 1) * per; ++j) {
            as += part[j * stride + r];
            if (inject_row) { cs += part[j * stride + kR + r]; }
        }
        a = fmaf(rho[s], as, a);
        c = fmaf(rho[s], cs, c);
    }
    p.u[static_cast<std::size_t>(t) * kR + r] = __float2bfloat16_rn(silu_f(a * (1.0F / kS)));
    if (r < kS) {
        p.inv[t * kS + r] = rho[r];
        if (inject_row) { p.w_out[t * kS + r] = 2.0F * sigmoid_f(c * (1.0F / kS)); }
    }
}

// Full-route up stage. Grid (H/32 feature blocks, token groups). A CTA owns Wu rows s*H + d0 +
// [0,32) of every stream (eight m-tiles, one per warp: stream w/2, half w%2), dequantizes them once
// into register fragments over the whole K = 256, and streams its 32-token tiles of u through a
// double-buffered cp.async stage. The epilogue thread (tl = tid/8, dq = tid%8) owns features
// d0 + 4dq + [0,4) of token tl for all four streams; its residual words are loaded before the
// tile's MMA.
constexpr int kUpFullDT     = 32;
constexpr int kUpFullTT     = 32;
constexpr int kUpFullGroups = kR / 32;
constexpr int kUpFullUBytes = kUpFullTT * kR * static_cast<int>(sizeof(bf16)); // 16 KiB per stage
constexpr int kUpFullCBytes = kS * kUpFullTT * kUpFullDT * static_cast<int>(sizeof(float));
constexpr int kUpFullSmem   = 2 * kUpFullUBytes + kUpFullCBytes;
constexpr int kUpFullGroupsMax = 4; // token groups per feature block

static_assert(kUpFullTT == kChunk && kUpFullDT == kUpDT); // shares cs_index

template <Source Src>
__global__ __launch_bounds__(kThreads, 2) void up_full_kernel(GatedResidualParams p,
                                                              int tiles_per_cta) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* us  = reinterpret_cast<bf16*>(smem);                          // [2][32][256] swizzled
    float* cs = reinterpret_cast<float*>(smem + 2 * kUpFullUBytes);     // [S][32][32] permuted

    const int d0    = static_cast<int>(blockIdx.x) * kUpFullDT;
    const int tiles = (p.T + kUpFullTT - 1) / kUpFullTT;
    const int tb    = static_cast<int>(blockIdx.y) * tiles_per_cta;
    const int te    = min(tiles, tb + tiles_per_cta);
    if (tb >= te) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    auto load_tile = [&](int tile) {
        bf16* dst = us + (tile & 1) * (kUpFullTT * kR);
#pragma unroll
        for (int j = 0; j < kUpFullTT * kR / 8 / kThreads; ++j) {
            const int idx   = tid + j * kThreads;
            const int row   = idx / (kR / 8);
            const int chunk = idx % (kR / 8);
            const int t     = tile * kUpFullTT + row;
            bf16* d         = dst + row * kR + swizzle_chunk(row, chunk) * 8;
            if (t < p.T) {
                cp_async<16, Cache::cg>(d, p.u + static_cast<std::size_t>(t) * kR + chunk * 8);
            } else {
                cp_async_zfill<16, Cache::cg>(d, p.u, 0);
            }
        }
        cp_commit();
    };
    load_tile(tb);

    // Resident A fragments: rows s*H + d0 + 16*half + gid (+8), all eight K groups.
    const int s_mt   = warp >> 1;
    const int dl_mt  = (warp & 1) * 16;
    const int row_lo = s_mt * kH + d0 + dl_mt + gid;
    const int row_hi = row_lo + 8;
    std::uint32_t a[kUpFullGroups][2][4];
    {
        const uint4 sl = load_ldg<uint4>(p.up_scales + static_cast<std::size_t>(row_lo) * 16);
        const uint4 sh = load_ldg<uint4>(p.up_scales + static_cast<std::size_t>(row_hi) * 16);
        const std::uint32_t scale_lo[4] = {sl.x, sl.y, sl.z, sl.w};
        const std::uint32_t scale_hi[4] = {sh.x, sh.y, sh.z, sh.w};
#pragma unroll
        for (int g = 0; g < kUpFullGroups; ++g) {
            const uint2 lo =
                load_ldg<uint2>(p.up_codes + static_cast<std::size_t>(row_lo) * kR + g * 32 + 8 * lid);
            const uint2 hi =
                load_ldg<uint2>(p.up_codes + static_cast<std::size_t>(row_hi) * kR + g * 32 + 8 * lid);
            dequant_group(lo, hi, scale_half(scale_lo[g / 2], g & 1), scale_half(scale_hi[g / 2], g & 1),
                          a[g]);
        }
    }

    const int etl = tid >> 3;
    const int edq = tid & 7;
    const int ed  = d0 + 4 * edq;
    uint2 gain_raw[kS];
#pragma unroll
    for (int s = 0; s < kS; ++s) { gain_raw[s] = load_ldg<uint2>(p.norm + s * kH + ed); }

    for (int tile = tb; tile < te; ++tile) {
        if (tile + 1 < te) { load_tile(tile + 1); }

        // Epilogue operands of this tile, loaded ahead of the MMA.
        const int t      = tile * kUpFullTT + etl;
        const bool valid = t < p.T;
        uint2 hw[Src == Source::Expand ? 1 : kS];
        uint2 yw{0, 0};
        float4 coefficient{0.0F, 0.0F, 0.0F, 0.0F};
        if (valid) {
            if constexpr (Src == Source::Expand) {
                hw[0] = load_vec<uint2>(p.h + static_cast<std::size_t>(t) * kH + ed);
            } else {
#pragma unroll
                for (int s = 0; s < kS; ++s) {
                    hw[s] = load_vec<uint2>(p.h + static_cast<std::size_t>(t) * kHS + s * kH + ed);
                }
                if constexpr (Src == Source::Combine) {
                    yw          = load_vec<uint2>(p.y + static_cast<std::size_t>(t) * kH + ed);
                    coefficient = load_vec<float4>(p.w_prev + t * kS);
                }
            }
        }

        if (tile + 1 < te) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const bf16* ub = us + (tile & 1) * (kUpFullTT * kR);
        float acc[kUpFullTT / 8][4];
#pragma unroll
        for (int nt = 0; nt < kUpFullTT / 8; ++nt) {
            acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0F;
        }
#pragma unroll
        for (int g = 0; g < kUpFullGroups; ++g) {
#pragma unroll
            for (int nt = 0; nt < kUpFullTT / 8; ++nt) {
                const int r   = nt * 8 + gid;
                const uint4 b = load_vec<uint4>(ub + r * kR + swizzle_chunk(r, g * 4 + lid) * 8);
                mma_group(acc[nt], a[g], b);
            }
        }
#pragma unroll
        for (int nt = 0; nt < kUpFullTT / 8; ++nt) {
            const int c = nt * 8 + 2 * lid;
            cs[cs_index(s_mt, c, dl_mt + gid)]         = acc[nt][0];
            cs[cs_index(s_mt, c + 1, dl_mt + gid)]     = acc[nt][1];
            cs[cs_index(s_mt, c, dl_mt + gid + 8)]     = acc[nt][2];
            cs[cs_index(s_mt, c + 1, dl_mt + gid + 8)] = acc[nt][3];
        }
        __syncthreads();

        if (valid) {
            const float4 rho = load_vec<float4>(p.inv + t * kS);
            const float rhos[kS] = {rho.x, rho.y, rho.z, rho.w};
            const float coef[kS] = {coefficient.x, coefficient.y, coefficient.z, coefficient.w};
            float y[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            if constexpr (Src == Source::Combine) { unpack4(yw, y); }
            float x[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                float r[4];
                unpack4(hw[Src == Source::Expand ? 0 : s], r);
                if constexpr (Src == Source::Combine) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { r[j] = combine_value(r[j], coef[s], y[j]); }
                }
                if constexpr (Src != Source::Residual) {
                    store_vec(p.h_out + static_cast<std::size_t>(t) * kHS + s * kH + ed,
                              make_uint2(pack2(r[0], r[1]), pack2(r[2], r[3])));
                }
                const float4 b = *reinterpret_cast<const float4*>(cs + cs_index(s, etl, 4 * edq));
                const float bv[4] = {b.x, b.y, b.z, b.w};
                float gain[4];
                unpack4(gain_raw[s], gain);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float n = r[j] * rhos[s] * (1.0F + gain[j]);
                    x[j]          = fmaf(sigmoid_f(bv[j]), n, x[j]);
                }
            }
            store_vec(p.x + static_cast<std::size_t>(t) * kH + ed,
                      make_uint2(pack2(x[0] * (1.0F / kS), x[1] * (1.0F / kS)),
                                 pack2(x[2] * (1.0F / kS), x[3] * (1.0F / kS))));
        }
        // The next tile's stores into cs and its cp.async into this u stage follow the next
        // iteration's barrier.
    }
}

__global__ __launch_bounds__(kThreads) void combine_kernel(const bf16* h, const bf16* y,
                                                           const float* w_prev, bf16* h_out,
                                                           std::int64_t chunks) {
    const std::int64_t chunk =
        static_cast<std::int64_t>(blockIdx.x) * kThreads + static_cast<std::int64_t>(threadIdx.x);
    if (chunk >= chunks) { return; }
    const std::int64_t t = chunk / (kHS / 8);
    const int i0         = static_cast<int>(chunk - t * (kHS / 8)) * 8;
    float r[8], yv[8];
    unpack8(load_vec<uint4>(h + t * kHS + i0), r);
    unpack8(load_vec<uint4>(y + t * kH + (i0 & (kH - 1))), yv);
    const float c = w_prev[t * kS + i0 / kH];
#pragma unroll
    for (int j = 0; j < 8; ++j) { r[j] = combine_value(r[j], c, yv[j]); }
    store_vec(h_out + t * kHS + i0,
              make_uint4(pack2(r[0], r[1]), pack2(r[2], r[3]), pack2(r[4], r[5]),
                         pack2(r[6], r[7])));
}

// K slices of the full-route down stage (measured on the RTX 4090's 128 SMs). A partial CTA runs
// two per SM, so four stream slices beyond two partial waves lose to the fused CTA (1 slice);
// below that the fewest stream-aligned slices that give every SM a CTA, at most 32 (4 K tiles).
int full_ksplit(std::int32_t tokens) {
    constexpr int kSms      = 128;
    constexpr int kMaxSplit = kFullTiles / 4;
    const int blocks        = (tokens + kFullCols - 1) / kFullCols;
    if (blocks * kS > 2 * kSms) { return 1; }
    for (int ksplit = kS; ksplit < kMaxSplit; ksplit *= 2) {
        if (blocks * ksplit >= kSms) { return ksplit; }
    }
    return kMaxSplit;
}

template <Source Src, bool Inject>
void launch_split(const GatedResidualParams& p, cudaStream_t stream) {
    const int chunks     = (p.T + kChunk - 1) / kChunk;
    const std::size_t smem = std::max<std::size_t>(sizeof(float) * (kThreads / 32) * kRowBlock * kChunk,
                                                   kUpSmemBytes);
    split_kernel<Src, Inject><<<static_cast<unsigned>(chunks * kChunkCtas<Inject>), kThreads, smem,
                                stream>>>(p);
    check_launch("split");
}

template <Source Src, bool Inject>
void launch_full(const GatedResidualParams& p, cudaStream_t stream) {
    const int blocks = (p.T + kFullCols - 1) / kFullCols;
    const int ksplit = full_ksplit(p.T);
    if (ksplit == 1) {
        down_full_kernel<Src, Inject, false>
            <<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(p, kFullTiles);
        check_launch("down_full");
    } else {
        down_full_kernel<Src, Inject, true>
            <<<dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(ksplit)), kThreads, 0,
               stream>>>(p, kFullTiles / ksplit);
        check_launch("down_full");
        down_finalize_kernel<Inject><<<static_cast<unsigned>(p.T), kThreads, 0, stream>>>(p, ksplit);
        check_launch("down_finalize");
    }
    static const bool attributes = [] {
        cudaFuncSetAttribute(up_full_kernel<Src>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kUpFullSmem);
        return true;
    }();
    (void)attributes;
    const int tiles  = (p.T + kUpFullTT - 1) / kUpFullTT;
    const int groups = std::min(tiles, kUpFullGroupsMax);
    const int per    = (tiles + groups - 1) / groups;
    up_full_kernel<Src><<<dim3(kH / kUpFullDT, static_cast<unsigned>(groups)), kThreads,
                          kUpFullSmem, stream>>>(p, per);
    check_launch("up_full");
}

template <Source Src>
void launch_source(const GatedResidualParams& p, cudaStream_t stream) {
    const bool split = p.T <= kSplitMaxTokens;
    if (p.inject != nullptr) {
        split ? launch_split<Src, true>(p, stream) : launch_full<Src, true>(p, stream);
    } else {
        split ? launch_split<Src, false>(p, stream) : launch_full<Src, false>(p, stream);
    }
}

std::size_t align256(std::size_t value) { return (value + 255) & ~static_cast<std::size_t>(255); }

} // namespace

GatedResidualWorkspaceLayout gated_residual_workspace_layout(std::int32_t tokens) {
    const auto T = static_cast<std::size_t>(tokens);
    GatedResidualWorkspaceLayout layout{};
    std::size_t cursor = 0;
    layout.u_offset    = cursor;
    cursor             = align256(cursor + T * kR * sizeof(bf16));
    layout.inv_offset  = cursor;
    cursor             = align256(cursor + T * kS * sizeof(float));
    if (tokens <= kSplitMaxTokens) {
        layout.part_offset  = cursor;
        cursor              = align256(cursor + static_cast<std::size_t>(kSlices) * T * kRI * sizeof(float));
        layout.sumsq_offset = cursor;
        cursor += static_cast<std::size_t>(kRowBlocks + 1) * kSlices * T * sizeof(float);
    } else if (const int ksplit = full_ksplit(tokens); ksplit > 1) {
        layout.part_offset  = cursor;
        cursor              = align256(cursor + static_cast<std::size_t>(ksplit) * T * kRI * sizeof(float));
        layout.sumsq_offset = cursor;
        cursor += static_cast<std::size_t>(ksplit) * T * sizeof(float);
    } else {
        layout.part_offset  = cursor;
        layout.sumsq_offset = cursor;
    }
    layout.bytes = cursor;
    return layout;
}

void gated_residual_launch(const GatedResidualParams& params, GatedResidualSource source,
                           cudaStream_t stream) {
    switch (source) {
    case Source::Residual:
        launch_source<Source::Residual>(params, stream);
        return;
    case Source::Combine:
        launch_source<Source::Combine>(params, stream);
        return;
    case Source::Expand:
        launch_source<Source::Expand>(params, stream);
        return;
    }
}

void gated_residual_combine_launch(const bf16* h, const bf16* y, const float* w_prev, bf16* h_out,
                                   std::int32_t tokens, cudaStream_t stream) {
    const std::int64_t chunks = static_cast<std::int64_t>(tokens) * (kHS / 8);
    const auto blocks         = static_cast<unsigned>((chunks + kThreads - 1) / kThreads);
    combine_kernel<<<blocks, kThreads, 0, stream>>>(h, y, w_prev, h_out, chunks);
    check_launch("combine");
}

} // namespace ninfer::ops::detail
