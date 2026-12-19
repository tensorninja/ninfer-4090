#include "jobs.cuh"
#include "ops/common/math.cuh"
#include "ops/kernel/gelu.cuh"

namespace ninfer::ops {
namespace affine {

// A and B use the same within-k16 permutation: lane c consumes columns
// 4*c+{0,1} and 4*c+{2,3}. Each Q4 word therefore feeds two BF16 MMAs.
template <QType Type, int M, int N, int WN>
struct BfStage {
    static constexpr int Rows = N * 8 * WN, Tokens = M * 16, Threads = 32 * WN;
    static constexpr bool W8 = Type == QType::W8G32_F16S;
    uint4 a[Tokens][16];
    uint4 q[Rows * (W8 ? 8 : 4)];
    half2 params[Rows * (Type == QType::Q4G256_F16SO ? 1 : W8 ? 2 : 4)];

    // SwiGLU interleaves 8-row strips: even strips read the gate rows row/8 + s/2, odd strips
    // the same up rows, so one warp's strip pair holds the gate and up of the same 8 outputs.
    template <bool SwiGLU>
    __device__ __forceinline__ void fetch(const Job& w, const Job& up, const B* x, int row, int t0,
                                          int k, int t, int h) {
        const int tid = threadIdx.x;
#pragma unroll
        for (int i = tid; i < Tokens * 16; i += Threads) {
            const int r = i / 16, c = i % 16;
            const int tx    = t0 + r;
            const auto* src = x + size_t(tx) * k + h * 128 + c * 8;
            cp_async_zfill<16, Cache::cg>(&a[r][c ^ (r % 8)], tx < t ? src : x, tx < t ? 16 : 0);
        }
        if constexpr (W8) {
#pragma unroll
            for (int i = tid; i < Rows * 8; i += Threads) {
                cp_async<16, Cache::cg>(&q[i],
                                        w.q + size_t(row + i / 8) * (k / 16) + h * 8 + i % 8);
            }
            if (tid < Rows) {
                cp_async<8>(params + tid * 2, w.params + size_t(row + tid) * (k / 64) + h * 2);
            }
        } else {
#pragma unroll
            for (int i = tid; i < Rows * 4; i += Threads) {
                const int s = i / 32;
                cp_async<16, Cache::cg>(
                    &q[i], tile(SwiGLU && (s & 1) ? up : w, row / 8 + (SwiGLU ? s / 2 : s), k, h) +
                               i % 32);
            }
            if constexpr (Type == QType::Q4G256_F16SO) {
                if (tid < Rows) {
                    const int strip  = SwiGLU ? tid / 16 : tid / 8;
                    const auto* base = SwiGLU && (tid & 8) ? up.params : w.params;
                    cp_async<4>(params + tid,
                                base + (size_t(row / 8 + strip) * (k / 256) + h / 2) * 8 + tid % 8);
                }
            } else {
#pragma unroll
                for (int i = tid; i < Rows * 4; i += Threads) {
                    cp_async<4>(params + i, w.params + size_t((row / 8 + i / 32)) * (k / 32) * 8 +
                                                h * 32 + i % 32);
                }
            }
        }
    }
};

template <QType Type>
__device__ __forceinline__ unsigned pair(unsigned word, float2 p) {
    float a, b;
    if constexpr (Type == QType::W8G32_F16S) {
        a = float(static_cast<signed char>(word)) * p.x;
        b = float(static_cast<signed char>(word >> 8)) * p.x;
    } else {
        const float u = float(word & 15), v = float((word >> 8) & 15);
        if constexpr (Type == QType::Q4G256_F16SO) {
            a = (u + p.y) * p.x;
            b = (v + p.y) * p.x;
        } else {
            a = u * p.x + p.y;
            b = v * p.x + p.y;
        }
    }
    const auto packed = __floats2bfloat162_rn(a, b);
    return load_vec<unsigned>(&packed);
}

template <QType Type, int M, int N, int WN, int Depth, bool SwiGLU, bool Gelu>
__global__ void bf_mmas(const __grid_constant__ Jobs jobs, const B* x, const B* bias) {
    using S = BfStage<Type, M, N, WN>;
    static_assert(!SwiGLU || (N % 2 == 0 && Type == QType::Q4G256_F16SO));
    extern __shared__ uint4 memory[];
    auto* stages = reinterpret_cast<S*>(memory);
    const int k = jobs.k, t = jobs.t, t0 = blockIdx.x * S::Tokens;
    int row        = blockIdx.y * (S::Rows / (SwiGLU ? 2 : 1));
    const Job w    = SwiGLU ? jobs.jobs[0] : jobs.select(row);
    const Job& up  = jobs.jobs[1];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gr = lane / 4, gc = lane % 4;
    float acc[M][N][4] = {};
    const int steps    = k / 128;
#pragma unroll
    for (int h = 0; h < Depth - 1; h++) {
        if (h < steps) stages[h].template fetch<SwiGLU>(w, up, x, row, t0, k, t, h);
        cp_commit();
    }
#pragma unroll 1
    for (int h = 0; h < steps; h++) {
        cp_wait<Depth - 2>();
        __syncthreads();
        if (h + Depth - 1 < steps)
            stages[(h + Depth - 1) % Depth].template fetch<SwiGLU>(w, up, x, row, t0, k, t,
                                                                   h + Depth - 1);
        cp_commit();
        const S& sm = stages[h % Depth];
        uint4 q[N];
        if constexpr (!S::W8) {
#pragma unroll
            for (int n = 0; n < N; n++) q[n] = sm.q[(warp * N + n) * 32 + lane];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int side = 0; side < 2; side++) {
                uint2 a[M][2];
#pragma unroll
                for (int m = 0; m < M; m++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int r = m * 16 + gr + 8 * u;
                        const int c = 4 * j + 2 * side + gc / 2;
                        a[m][u]     = load_vec<uint2>(
                            reinterpret_cast<const uint2*>(&sm.a[r][c ^ (r % 8)]) + (gc % 2));
                    }
                }
#pragma unroll
                for (int n = 0; n < N; n++) {
                    const int r8 = warp * N + n, r = r8 * 8 + gr;
                    float2 p;
                    unsigned bits;
                    if constexpr (S::W8) {
                        p = {float(reinterpret_cast<const half*>(sm.params)[r * 4 + j]), 0};
                        bits =
                            reinterpret_cast<const unsigned*>(sm.q)[r * 32 + j * 8 + side * 4 + gc];
                    } else {
                        p = __half22float2(
                            sm.params[Type == QType::Q4G256_F16SO ? r : r8 * 32 + j * 8 + gr]);
                        const auto v = q[n];
                        bits = (j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w) >> (side * 4);
                    }
                    const unsigned b0 = pair<Type>(bits, p), b1 = pair<Type>(bits >> 16, p);
#pragma unroll
                    for (int m = 0; m < M; m++) {
                        auto& c = acc[m][n];
                        mma_bf16(c[0], c[1], c[2], c[3], a[m][0].x, a[m][1].x, a[m][0].y, a[m][1].y,
                                 b0, b1);
                    }
                }
            }
        }
    }
    if constexpr (SwiGLU) {
#pragma unroll
        for (int n = 0; n < N; n += 2) {
            const int r = row + (warp * N + n) * 4 + 2 * gc;
#pragma unroll
            for (int m = 0; m < M; m++) {
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int tx = t0 + m * 16 + gr + 8 * u;
                    if (tx >= t) continue;
                    float y[2];
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const float gate = float(B(acc[m][n][2 * u + j]));
                        y[j]             = silu(gate) * float(B(acc[m][n + 1][2 * u + j]));
                    }
                    store_pair(w, r, tx, y[0], y[1]);
                }
            }
        }
        return;
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
        const int r   = row + (warp * N + n) * 8 + 2 * gc;
        float2 offset = {};
        if constexpr (Type != QType::Q4G256_F16SO)
            offset = __bfloat1622float2(load_vec<__nv_bfloat162>(bias + r));
#pragma unroll
        for (int m = 0; m < M; m++) {
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const int tx = t0 + m * 16 + gr + 8 * u;
                if (tx >= t) continue;
                const float a = acc[m][n][2 * u] + offset.x;
                const float b = acc[m][n][2 * u + 1] + offset.y;
                if constexpr (Gelu)
                    store_pair(w, r, tx, gelu_one<false>(a), gelu_one<false>(b));
                else
                    store_pair(w, r, tx, a, b);
            }
        }
    }
}

template <QType Type, int M, int N, int WN, int Depth, bool SwiGLU = false, bool Gelu = false>
void launch_bf(const Jobs& jobs, const Tensor& x, const B* bias, cudaStream_t stream) {
    using S             = BfStage<Type, M, N, WN>;
    constexpr int bytes = sizeof(S) * Depth;
    if constexpr (bytes > 48 * 1024) {
        static const bool configured = [] {
            CUDA_CHECK(cudaFuncSetAttribute(bf_mmas<Type, M, N, WN, Depth, SwiGLU, Gelu>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return true;
        }();
        (void)configured;
    }
    dim3 grid(1 + (jobs.t - 1) / S::Tokens, jobs.rows / S::Rows);
    bf_mmas<Type, M, N, WN, Depth, SwiGLU, Gelu>
        <<<grid, S::Threads, bytes, stream>>>(jobs, static_cast<const B*>(x.data), bias);
    CUDA_CHECK(cudaGetLastError());
}

template <bool SwiGLU>
void dispatch_bf(const Tensor& x, std::span<const AffineProjection> jobs, cudaStream_t stream) {
    const int k = x.ne[0], t = x.ne[1];
    matrix(x, DType::BF16, k, t);
    require(k % 256 == 0, "fractional linear: expected complete 256-column groups");
    constexpr auto type = QType::Q4G256_F16SO;
    const Jobs args     = make_jobs(jobs, k, t, type);
    if (t <= 32)
        launch_bf<type, 1, 2, 4, 5, SwiGLU>(args, x, nullptr, stream);
    else if (t <= 64)
        launch_bf<type, 2, 2, 4, 3, SwiGLU>(args, x, nullptr, stream);
    else
        launch_bf<type, 8, 2, 4, 2, SwiGLU>(args, x, nullptr, stream);
}
} // namespace affine

void fractional_linear(const Tensor& x, std::span<const AffineProjection> jobs,
                       cudaStream_t stream) {
    affine::dispatch_bf<false>(x, jobs, stream);
}

void fractional_linear_swiglu(const Tensor& x, const Weight& gate, const Weight& up, Tensor& out,
                              cudaStream_t stream) {
    affine::require(gate.n == up.n, "fractional linear swiglu: gate and up differ in rows");
    const AffineProjection jobs[] = {{gate, out}, {up, out}};
    affine::dispatch_bf<true>(x, jobs, stream);
}

void group32_linear_bias(const Tensor& x, const Weight& weight, const Tensor& bias, Tensor& out,
                         cudaStream_t stream) {
    using namespace affine;
    const int k = x.ne[0], t = x.ne[1];
    matrix(x, DType::BF16, k, t);
    matrix(bias, DType::BF16, weight.n, 1, 4);
    require(k % 128 == 0, "group32 linear: expected a multiple of 128 columns");
    const bool w8 = weight.qtype == QType::W8G32_F16S;
    const AffineProjection job{weight, out};
    const Jobs args = make_jobs({&job, 1}, k, t, w8 ? QType::W8G32_F16S : QType::Q4G32_F16SM);
    auto b          = static_cast<const B*>(bias.data);
    if (w8)
        launch_bf<QType::W8G32_F16S, 8, 2, 4, 2>(args, x, b, stream);
    else
        launch_bf<QType::Q4G32_F16SM, 8, 2, 4, 2>(args, x, b, stream);
}

void group32_linear_bias_gelu(const Tensor& x, const Weight& weight, const Tensor& bias,
                              Tensor& out, cudaStream_t stream) {
    using namespace affine;
    const int k = x.ne[0], t = x.ne[1];
    matrix(x, DType::BF16, k, t);
    matrix(bias, DType::BF16, weight.n, 1, 4);
    require(k % 128 == 0, "group32 linear: expected a multiple of 128 columns");
    const AffineProjection job{weight, out};
    const Jobs args = make_jobs({&job, 1}, k, t, QType::Q4G32_F16SM);
    launch_bf<QType::Q4G32_F16SM, 8, 2, 4, 2, false, true>(
        args, x, static_cast<const B*>(bias.data), stream);
}
} // namespace ninfer::ops
