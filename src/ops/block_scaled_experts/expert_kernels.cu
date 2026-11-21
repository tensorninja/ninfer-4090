#include "ops/block_scaled_experts/expert_launch.h"
#include "core/device.h"
#include <cuda_fp8.h>

namespace ninfer::ops::detail {
namespace {
// Stable compaction of assignments, one warp per expert. No global atomics or host counts.
__global__ void group_slots(Grouping group, const int* ids, int t) {
    int e = blockIdx.x, l = threadIdx.x, count = 0;
    for (int base = 0; base < 8 * t; base += 32) {
        int i         = base + l;
        bool selected = i < t * 8 && ids[i] == e;
        unsigned mask = __ballot_sync(~0u, selected);
        if (selected) group.slots[e * t + count + __popc(mask & ((1u << l) - 1))] = i;
        count += __popc(mask);
    }
    if (!l) group.counts[e] = count;
}

__global__ void group_tiles(Grouping g, int t, int width) {
    int e = threadIdx.x, start = 0;
    for (int i = 0; i < e; i++) start += (g.counts[i] + width - 1) / width;
    int n = (g.counts[e] + width - 1) / width;
    for (int i = 0; i < n; i++) g.tiles[start + i] = make_int2(e, i * width);
    if (e == 127)
        for (int i = start + n; i < tile_capacity(t); i++) g.tiles[i] = make_int2(-1, 0);
}

// Four packed nibbles become four signed bytes containing 2*E2M1. Both lookup
// tables fit in registers; prmt selects the byte before applying the sign mask.
__device__ uint32_t unpack4(unsigned p) {
    unsigned mag = __byte_perm(0x03020100, 0x0c080604, p & 0x7777);
    // prmt sign-replicates the selected byte when selector bit 3 is set.
    // The table is nonnegative, so those (negative-code) lanes yield zero.
    unsigned pos;
    asm("prmt.b32 %0,0x03020100,0x0c080604,%1;" : "=r"(pos) : "r"(p));
    return ((0x80808080u + 2 * pos) - mag) ^ 0x80808080u;
}

template <bool Nv>
__device__ uint32_t operand(const uint8_t* row, int k) {
    if constexpr (Nv)
        return unpack4(*reinterpret_cast<const uint16_t*>(row + k / 2));
    else
        return *reinterpret_cast<const uint32_t*>(row + k);
}

template <bool Nv>
__device__ float scale(uint8_t c) {
    if constexpr (Nv) {
        __nv_fp8_e4m3 s;
        s.__x = c;
        return float(s);
    } else
        return __uint_as_float(c ? uint32_t(c) << 23 : 0x00400000u);
}

__device__ __nv_bfloat16 weighted_swiglu(float g, float u, float gamma) {
    return __float2bfloat16_rn(
        ((4.f * tanhf(g * .25f) / (1.f + expf(-g))) * (25.f * tanhf(u / 25.f))) * gamma);
}

// Exact widening matters here: native sm89 FP8 QMMA loses low bits even
// when all 32 products and their sum are exactly representable in FP32.
__device__ uint32_t widen_pair(const uint8_t* p) {
    uint32_t v;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(v) : "h"(*reinterpret_cast<const uint16_t*>(p)));
    return v;
}

// One CTA computes 16 output channels for <=8 routed rows. A is the weight
// tile, B the gathered activation tile. Four warps own fixed K residues across
// all T, then reduce their four partials in a fixed order. No cross-CTA split K.
template <bool Nv, bool Up, bool Grouped>
__global__ void project(Codes a, Matrix w, const int* ids, const float* gamma, Grouping group,
                        int t, __nv_bfloat16* dst) {
    constexpr int K = Up ? 2304 : 1152, N = 2304, G = Nv ? 16 : 32, Pack = Nv ? 2 : 1;
    int tile = blockIdx.y, e = Grouped ? group.tiles[tile].x : ids[tile];
    if (e < 0) return;
    int l = threadIdx.x % 32, warp = threadIdx.x / 32, m = l / 4, quad = l % 4, n = blockIdx.x * 16;
    int start = Grouped ? group.tiles[tile].y : 0;
    int slot  = Grouped ? (start + m < group.counts[e] ? group.slots[e * t + start + m] : -1)
                        : (m == 0 ? tile : -1);
    int ar    = Grouped ? (slot < 0 ? 0 : (Up ? slot / 8 : slot)) : (Up ? tile / 8 : tile);
    const uint8_t* act    = a.q + ar * (K / Pack);
    int row               = (e * N + n + m);
    const uint8_t* weight = w.q + size_t(row) * (K / Pack);
    int slots[2];
    float outer[2];
    for (int j = 0; j < 2; j++) {
        slots[j] = __shfl_sync(~0u, slot, 4 * (quad * 2 + j));
        outer[j] = 1;
        if constexpr (Nv)
            outer[j] = (a.a[slots[j] < 0 ? 0
                            : Up         ? slots[j] / 8
                                         : slots[j]] *
                        w.a[e]) /
                       (1536.f * w.denominator[0]);
    }
    float acc[4] = {};
#pragma unroll 4
    for (int k = warp * G; k < K; k += 4 * G) {
        float dot[4] = {};
        if constexpr (Nv) {
            int off     = k + quad * 4;
            uint32_t a0 = operand<true>(weight, off),
                     a1 = operand<true>(weight + 8 * (K / Pack), off), b0 = operand<true>(act, off);
            int d0, d1, d2, d3;
            asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(b0));
            dot[0] = d0 * .25f;
            dot[1] = d1 * .25f;
            dot[2] = d2 * .25f;
            dot[3] = d3 * .25f;
        } else {
#pragma unroll
            for (int half = 0; half < 2; half++) {
                int off = k + half * 16 + quad * 2;
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(widen_pair(weight + off)), "r"(widen_pair(weight + 8 * K + off)),
                      "r"(widen_pair(weight + off + 8)), "r"(widen_pair(weight + 8 * K + off + 8)),
                      "r"(widen_pair(act + off)), "r"(widen_pair(act + off + 8)));
            }
        }
        float as   = scale<Nv>(a.s[ar * (K / G) + k / G]);
        float ws[] = {scale<Nv>(w.s[row * (K / G) + k / G]),
                      scale<Nv>(w.s[(row + 8) * (K / G) + k / G])};
        for (int j = 0; j < (Grouped ? 2 : 1); j++) {
            float s = Grouped ? __shfl_sync(~0u, as, 4 * (quad * 2 + j)) : as;
            for (int h = 0; h < 2; h++)
                acc[h * 2 + j] = fmaf(dot[h * 2 + j], s * ws[h], acc[h * 2 + j]);
        }
    }
    __shared__ float partial[4][32][4];
    for (int i = 0; i < 4; i++) partial[warp][l][i] = acc[i];
    __syncthreads();
    if (warp) return;
    for (int i = 0; i < 4; i++) {
        float z = partial[0][l][i] + partial[1][l][i] + partial[2][l][i] + partial[3][l][i];
        int j   = i % 2;
        float v = float(__float2bfloat16_rn(z * outer[j]));
        int out = n + m + (i / 2) * 8;
        if constexpr (Up) {
            float u = __shfl_xor_sync(~0u, v, 4);
            if (slots[j] >= 0 && !(m % 2))
                dst[slots[j] * (N / 2) + out / 2] = weighted_swiglu(v, u, gamma[slots[j]]);
        } else if (slots[j] >= 0)
            dst[slots[j] * N + out] = __float2bfloat16_rn(v);
    }
}

// The warp streams 64 bytes from each immutable weight row per iteration;
// request the adjacent sector for the following iteration as well.
__device__ uint32_t streaming_operand(const uint8_t* p) {
    uint16_t bits;
    asm("ld.global.nc.L2::128B.u16 %0,[%1];" : "=h"(bits) : "l"(p));
    return unpack4(bits);
}

// A warp reads eight adjacent K16 blocks from two output rows. B columns
// are the corresponding eight activation blocks. Only the MMA diagonal is
// needed. Fold its high four contributions into the low four in exactly the
// same K order as the grouped kernel; neither route materializes split-K.
template <bool Up>
__global__ void project_single(Codes a, Matrix w, const int* ids, const float* gamma,
                               __nv_bfloat16* dst) {
    constexpr int K = Up ? 2304 : 1152;
    int l = threadIdx.x % 32, m = l / 4, quad = l % 4, slot = blockIdx.y, e = ids[slot],
        n = 2 * (blockIdx.x * 4 + threadIdx.x / 32), row = e * 2304 + n, ar = Up ? slot / 8 : slot;
    const uint8_t* weight = w.q + size_t(row) * K / 2;
    const uint8_t* act    = a.q + ar * K / 2;
    float sum[2]          = {};
#pragma unroll 9
    for (int base = 0; base < K / 16; base += 8) {
        int g = base + m, k = 16 * g + 4 * quad;
        unsigned a0 = streaming_operand(weight + k / 2),
                 a1 = streaming_operand(weight + K / 2 + k / 2), b = operand<true>(act, k);
        int d[4];
        asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(b));
        float as = scale<true>(a.s[ar * (K / 16) + g]);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float z = float((m % 2) ? d[2 * j + 1] : d[2 * j]) * .25f,
                  s = as * scale<true>(w.s[(row + j) * (K / 16) + g]);
            sum[j]  = fmaf(z, s, sum[j]);
            sum[j]  = fmaf(__shfl_xor_sync(~0u, z, 18), __shfl_xor_sync(~0u, s, 18), sum[j]);
        }
    }
    float outer = a.a[ar] * w.a[e] / (1536.f * w.denominator[0]);
    float y[2];
    for (int j = 0; j < 2; j++) {
        float v = sum[j];
        v       = __shfl_sync(~0u, v, 0) + __shfl_sync(~0u, v, 4) + __shfl_sync(~0u, v, 9) +
            __shfl_sync(~0u, v, 13);
        y[j] = float(__float2bfloat16_rn(v * outer));
    }
    if (l == 0) {
        if constexpr (Up)
            dst[slot * 1152 + n / 2] = weighted_swiglu(y[0], y[1], gamma[slot]);
        else {
            dst[slot * 2304 + n]     = __float2bfloat16_rn(y[0]);
            dst[slot * 2304 + n + 1] = __float2bfloat16_rn(y[1]);
        }
    }
}

#include "grouped.cuh"

template <class D>
__global__ void combine(const __nv_bfloat16* rows, D* dst) {
    int t = blockIdx.x;
    int n   = blockIdx.y * blockDim.x + threadIdx.x;
    float v = 0;
    for (int j = 0; j < 8; j++) v += float(rows[(t * 8 + j) * 2304 + n]);
    dst[t * 2304 + n] = D(v);
}

template <bool Nv, bool Grouped, bool Large = false>
void execute(Codes x, const int* ids, const float* gammas, Matrix up, Matrix down, ExpertScratch p,
             int t, cudaStream_t stream) {
    int tiles = Grouped ? tile_capacity(t) : 8 * t;
    if constexpr (Large)
        grouped_project<Nv, true>
            <<<dim3(36, t / 4 + 128), 256, 0, stream>>>(x, up, gammas, p.group, t, p.activated);
    else if constexpr (Nv && !Grouped)
        project_single<true><<<dim3(288, tiles), 128, 0, stream>>>(x, up, ids, gammas, p.activated);
    else
        project<Nv, true, Grouped>
            <<<dim3(144, tiles), 128, 0, stream>>>(x, up, ids, gammas, p.group, t, p.activated);
    CUDA_CHECK(cudaGetLastError());
    launch_block_quant(p.activated, p.y.q, p.y.s, p.y.a, t * 8, 1152, stream);
    if constexpr (Large)
        grouped_project<Nv, false>
            <<<dim3(36, t / 4 + 128), 256, 0, stream>>>(p.y, down, gammas, p.group, t, p.projected);
    else if constexpr (Nv && !Grouped)
        project_single<false>
            <<<dim3(288, tiles), 128, 0, stream>>>(p.y, down, ids, gammas, p.projected);
    else
        project<Nv, false, Grouped>
            <<<dim3(144, tiles), 128, 0, stream>>>(p.y, down, ids, gammas, p.group, t, p.projected);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_block_experts(bool nv, Codes x, const int* ids, const float* gamma, Matrix up,
                          Matrix down, void* dst, bool fp32, ExpertScratch p, int t,
                          cudaStream_t stream) {
    if (group_experts(t)) {
        group_slots<<<128, 32, 0, stream>>>(p.group, ids, t);
        CUDA_CHECK(cudaGetLastError());
        bool large = t >= 128 &&
                     ((uintptr_t(up.q) | uintptr_t(down.q) | uintptr_t(x.q)) % 16 == 0) &&
                     ((uintptr_t(up.s) | uintptr_t(down.s) | uintptr_t(x.s)) % 4 == 0);
        group_tiles<<<1, 128, 0, stream>>>(p.group, t, large ? 32 : 8);
        CUDA_CHECK(cudaGetLastError());
        if (large && nv)
            execute<true, true, true>(x, ids, gamma, up, down, p, t, stream);
        else if (large)
            execute<false, true, true>(x, ids, gamma, up, down, p, t, stream);
        else if (nv)
            execute<true, true>(x, ids, gamma, up, down, p, t, stream);
        else
            execute<false, true>(x, ids, gamma, up, down, p, t, stream);
    } else if (nv)
        execute<true, false>(x, ids, gamma, up, down, p, t, stream);
    else
        execute<false, false>(x, ids, gamma, up, down, p, t, stream);
    if (fp32)
        combine<<<dim3(t, 2304 / 64), 64, 0, stream>>>(p.projected, static_cast<float*>(dst));
    else
        combine<<<dim3(t, 2304 / 64), 64, 0, stream>>>(p.projected,
                                                       static_cast<__nv_bfloat16*>(dst));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
