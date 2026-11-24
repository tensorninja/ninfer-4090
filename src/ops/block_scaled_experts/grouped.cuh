// Included inside the kernel TU's private namespace. One CTA processes 32
// routed rows. Stage four scale groups together so both
// scales and native code planes are coalesced, then keep the four K-residue
// accumulators in registers until the identical decode reduction.
template <bool Nv>
struct alignas(16) ExpertStage {
    static constexpr int rows  = Nv ? 128 : 64;
    static constexpr int bytes = Nv ? 32 : 128;
    // Without the skew, all eight MX operand rows in a warp start at the
    // same shared-memory bank (128-byte row). Keep cp.async 16-byte aligned.
    static constexpr int stride = Nv ? bytes : bytes + 16;
    alignas(16) uint8_t w[rows][stride], x[32][stride];
    using Scale = std::conditional_t<Nv, float, uint8_t>;
    alignas(4) Scale ws[rows][4], xs[32][4];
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
    for (int i = tid; i < s.rows * (B / 16); i += 256) {
        int r = i / (B / 16), col = (i % (B / 16)) * 16;
        copy_async<16>(s.w[r] + col, w.q + size_t(row + r) * (K / P) + step * B + col);
    }
    for (int i = tid; i < 32 * (B / 16); i += 256) {
        int r = i / (B / 16), col = (i % (B / 16)) * 16, slot = max(0, slots[r]);
        int ar = Up ? slot / 8 : slot;
        copy_async<16>(s.x[r] + col, a.q + ar * (K / P) + step * B + col);
    }
    if (tid < s.rows + 32) {
        bool weight = tid < s.rows;
        int r       = weight ? tid : tid - s.rows;
        int slot    = weight ? 0 : max(0, slots[r]);
        const uint8_t* src =
            (weight ? w.s + (row + r) * (K / G) : a.s + (Up ? slot / 8 : slot) * (K / G)) +
            step * 4;
        auto* dst = weight ? s.ws[r] : s.xs[r];
        if constexpr (Nv) {
            uint32_t codes = *reinterpret_cast<const uint32_t*>(src);
            float4 v;
            for (int g = 0; g < 4; ++g)
                reinterpret_cast<float*>(&v)[g] = scale<true>(uint8_t(codes >> (8 * g)));
            *reinterpret_cast<float4*>(dst) = v;
        } else
            copy_async<4>(dst, src);
    }
    asm volatile("cp.async.commit_group;");
}

template <bool Nv, bool Up, bool Adapt>
__global__ void grouped_project(Codes a, Matrix w, const int* ids, const float* gamma,
                                Grouping group, int t, __nv_bfloat16* dst, Correction c) {
    constexpr int K = Up ? 2304 : 1152, G = Nv ? 16 : 32;
    int2 tile = group.tiles[blockIdx.y];
    if (tile.x < 0) return;
    constexpr int stages = Nv ? 4 : 2, steps = K / (4 * G);
    constexpr int rows = ExpertStage<Nv>::rows, wm = rows / 16, nb = rows / 32;
    __shared__ ExpertStage<Nv> stage[stages];
    __shared__ int slots[32];
    int tid = threadIdx.x, l = tid % 32, warp = tid / 32, row = (tile.x * 2304 + blockIdx.x * rows),
        slot_base = nb * 8 * (warp / wm), m = 16 * (warp % wm) + l / 4, r = slot_base + l / 4,
        q = l % 4;
    if (tid < 32)
        slots[tid] =
            tile.y + tid < group.counts[tile.x] ? group.slots[tile.x * t + tile.y + tid] : -1;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < stages - 1; ++i) fetch_stage<Nv, Up>(stage[i], a, w, row, slots, i);
    float acc[4][nb][4] = {};
    for (int step = 0; step < steps; step++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(stages - 2) : "memory");
        // This barrier also retires readers of the slot about to be refilled.
        __syncthreads();
        int next = step + stages - 1;
        if (next < steps)
            fetch_stage<Nv, Up>(stage[next % stages], a, w, row, slots, next);
        else
            asm volatile("cp.async.commit_group;");
        auto& s = stage[step % stages];
#pragma unroll
        for (int g = 0; g < 4; g++) {
            auto unpack = [](auto s) {
                if constexpr (Nv)
                    return s;
                else
                    return scale<false>(s);
            };
            float ws[] = {unpack(s.ws[m][g]), unpack(s.ws[m + 8][g])};
#pragma unroll
            for (int b = 0; b < nb; b++) {
                float dot[4] = {};
                if constexpr (Nv) {
                    int d[4];
                    int k = g * 16 + q * 4;
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
                        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                        : "r"(operand<true>(s.w[m], k)), "r"(operand<true>(s.w[m + 8], k)),
                          "r"(operand<true>(s.x[r + b * 8], k)), "r"(0x4b400000));
                    // |d| <= 16*12*12. Both the biased integer and the product of d
                    // with the four-significand-bit block scale are exact in FP32.
                    for (int h = 0; h < 4; h++) {
                        float s = ws[h / 2] * .25f;
                        dot[h]  = fmaf(__int_as_float(d[h]), s, -12582912.f * s);
                    }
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
                    float as = unpack(s.xs[slot_base + b * 8 + 2 * q + j][g]);
                    for (int h = 0; h < 2; h++)
                        acc[g][b][h * 2 + j] =
                            fmaf(dot[h * 2 + j], Nv ? as : as * ws[h], acc[g][b][h * 2 + j]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < nb; b++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int slot = slots[slot_base + 8 * b + 2 * q + i % 2];
            if (slot < 0) continue;
            float v = acc[0][b][i] + acc[1][b][i] + acc[2][b][i] + acc[3][b][i];
            if constexpr (Nv)
                v *= a.a[Up ? slot / 8 : slot] * w.a[tile.x] / (1536.f * w.denominator[0]);
            int n = blockIdx.x * rows + m + (i / 2) * 8;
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
