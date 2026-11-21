// Included inside the kernel TU's private namespace. One CTA processes 64
// weight rows and 32 routed rows. Stage four scale groups together so both
// scales and native code planes are coalesced, then keep the four K-residue
// accumulators in registers until the identical decode reduction.
template <bool Nv>
struct alignas(16) ExpertStage {
    static constexpr int bytes = Nv ? 32 : 128;
    // Without the skew, all eight MX operand rows in a warp start at the
    // same shared-memory bank (128-byte row). Keep cp.async 16-byte aligned.
    static constexpr int stride = Nv ? bytes : bytes + 16;
    alignas(16) uint8_t w[64][stride], x[32][stride];
    alignas(4) uint8_t ws[64][4], xs[32][4];
};

template <int Bytes>
__device__ void copy_async(void* dst, const void* src) {
    unsigned s = __cvta_generic_to_shared(dst);
    if constexpr (Bytes == 16)
        asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16;" ::"r"(s), "l"(src));
    else
        asm volatile("cp.async.ca.shared.global [%0],[%1],4;" ::"r"(s), "l"(src));
}

template <bool Nv, bool Up>
__device__ void fetch_stage(ExpertStage<Nv>& s, Codes a, Matrix w, int row, const int* slots,
                            int step) {
    constexpr int K = Up ? 2304 : 1152, P = Nv ? 2 : 1, G = Nv ? 16 : 32,
                  B = ExpertStage<Nv>::bytes;
    int tid         = threadIdx.x;
    for (int i = tid; i < 64 * (B / 16); i += 256) {
        int r = i / (B / 16), col = (i % (B / 16)) * 16;
        copy_async<16>(s.w[r] + col, w.q + size_t(row + r) * (K / P) + step * B + col);
    }
    for (int i = tid; i < 32 * (B / 16); i += 256) {
        int r = i / (B / 16), col = (i % (B / 16)) * 16, slot = max(0, slots[r]);
        int ar = Up ? slot / 8 : slot;
        copy_async<16>(s.x[r] + col, a.q + ar * (K / P) + step * B + col);
    }
    if (tid < 64) copy_async<4>(s.ws[tid], w.s + (row + tid) * (K / G) + step * 4);
    if (tid < 32) {
        int slot = max(0, slots[tid]);
        copy_async<4>(s.xs[tid], a.s + (Up ? slot / 8 : slot) * (K / G) + step * 4);
    }
    asm volatile("cp.async.commit_group;");
}

template <bool Nv, bool Up, bool Adapt>
__global__ void grouped_project(Codes a, Matrix w, const int* ids, const float* gamma,
                                Grouping group, int t, __nv_bfloat16* dst, Correction c) {
    constexpr int K = Up ? 2304 : 1152, G = Nv ? 16 : 32;
    int2 tile = group.tiles[blockIdx.y];
    if (tile.x < 0) return;
    __shared__ ExpertStage<Nv> stage[2];
    __shared__ int slots[32];
    int tid = threadIdx.x, l = tid % 32, warp = tid / 32, row = (tile.x * 2304 + blockIdx.x * 64),
        m = 16 * (warp % 4) + l / 4, r = 16 * (warp / 4) + l / 4, q = l % 4;
    if (tid < 32)
        slots[tid] =
            tile.y + tid < group.counts[tile.x] ? group.slots[tile.x * t + tile.y + tid] : -1;
    __syncthreads();
    fetch_stage<Nv, Up>(stage[0], a, w, row, slots, 0);
    float acc[4][2][4] = {};
    for (int step = 0; step < K / (4 * G); step++) {
        if (step + 1 < K / (4 * G))
            fetch_stage<Nv, Up>(stage[(step + 1) % 2], a, w, row, slots, step + 1);
        if (step + 1 < K / (4 * G))
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        auto& s = stage[step % 2];
#pragma unroll
        for (int g = 0; g < 4; g++) {
            float ws[] = {scale<Nv>(s.ws[m][g]), scale<Nv>(s.ws[m + 8][g])};
#pragma unroll
            for (int b = 0; b < 2; b++) {
                float dot[4] = {};
                if constexpr (Nv) {
                    int d[4];
                    int k = g * 16 + q * 4;
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
                        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                        : "r"(operand<true>(s.w[m], k)), "r"(operand<true>(s.w[m + 8], k)),
                          "r"(operand<true>(s.x[r + b * 8], k)));
                    for (int h = 0; h < 4; h++) dot[h] = d[h] * .25f;
                } else {
#pragma unroll
                    for (int half = 0; half < 2; half++) {
                        int off           = g * 32 + half * 16 + q * 2;
                        const uint8_t *w0 = s.w[m] + off, *w1 = s.w[m + 8] + off,
                                      *x = s.x[r + b * 8] + off;
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                            : "r"(widen_pair(w0)), "r"(widen_pair(w1)), "r"(widen_pair(w0 + 8)),
                              "r"(widen_pair(w1 + 8)), "r"(widen_pair(x)), "r"(widen_pair(x + 8)));
                    }
                }
                for (int j = 0; j < 2; j++) {
                    float as = scale<Nv>(s.xs[16 * (warp / 4) + b * 8 + 2 * q + j][g]);
                    for (int h = 0; h < 2; h++)
                        acc[g][b][h * 2 + j] =
                            fmaf(dot[h * 2 + j], as * ws[h], acc[g][b][h * 2 + j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int slot = slots[16 * (warp / 4) + 8 * b + 2 * q + i % 2];
            if (slot < 0) continue;
            float v = acc[0][b][i] + acc[1][b][i] + acc[2][b][i] + acc[3][b][i];
            if constexpr (Nv)
                v *= a.a[Up ? slot / 8 : slot] * w.a[tile.x] / (1536.f * w.denominator[0]);
            int n = blockIdx.x * 64 + m + (i / 2) * 8;
            if constexpr (Adapt) {
                int r = c.adapter.rank;
                v = corrected<0>(v, Up ? c.adapter.up : c.adapter.down, c.adapter.slots[slot / 8],
                                 tile.x, n, c.low + slot * r, r);
            }
            v = float(__float2bfloat16_rn(v));
            if constexpr (Up) {
                unsigned mask = __activemask();
                float u       = __shfl_xor_sync(mask, v, 4);
                if (!(m % 2)) dst[slot * 1152 + n / 2] = weighted_swiglu(v, u, gamma[slot]);
            } else
                dst[slot * 2304 + n] = __float2bfloat16_rn(v);
        }
}
