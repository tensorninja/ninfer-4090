#include "jobs.cuh"
#include "ninfer/ops/affine_linear.h"
#include "ops/common/int8_mma.cuh"
#include "ops/common/lora_expand.cuh"
#include "ops/common/math.cuh"

#include <array>
#include <stdexcept>

namespace ninfer::ops {
namespace affine {

struct Activations {
    const signed char* codes;
    const half* scales;
    const int* sums;
};

// One pipeline stage covers half of a 256-wide group. The integer accumulator
// lives across both halves, then the offset correction and the scale are each
// applied by a single FP32 FMA, in increasing group order for every schedule.
template <int WM, int WN, int M, int N>
struct Stage {
    static constexpr int Rows = WN * N * 8, Tokens = WM * M * 16, Threads = WM * WN * 32;
    uint4 a[Tokens][8];
    uint4 b[Rows / 8][32];
    half2 params[Rows];
    int sums[Tokens];

    template <bool SwiGLU>
    __device__ __forceinline__ void fetch(const Job& w, const Job& up, Activations x, int row,
                                          int t0, int k, int t, int h) {
        const int tid = threadIdx.x;
#pragma unroll
        for (int i = 0; i < Tokens * 8; i += Threads) {
            const int r = (i + tid) / 8, col = tid % 8;
            if (i + tid < Tokens * 8) {
                const int tx    = t0 + r;
                const auto* src = x.codes + size_t(tx) * k + h * 128 + col * 16;
                cp_async_zfill<16, Cache::cg>(&a[r][col ^ (r % 8)], tx < t ? src : x.codes,
                                              tx < t ? 16 : 0);
            }
        }
#pragma unroll
        for (int i = 0; i < Rows * 4; i += Threads) {
            const int r = (i + tid) / 32, lane = tid % 32;
            if (i + tid < Rows * 4) {
                const int strip = SwiGLU ? r / 2 : r;
                cp_async<16, Cache::cg>(
                    &b[r][lane], tile(SwiGLU && (r & 1) ? up : w, row / 8 + strip, k, h) + lane);
            }
        }
        if (h % 2 == 0) {
#pragma unroll
            for (int i = 0; i < Rows; i += Threads) {
                const int r = i + tid;
                if (r < Rows) {
                    const int strip  = SwiGLU ? r / 16 : r / 8;
                    const auto* base = SwiGLU && (r & 8) ? up.params : w.params;
                    cp_async<4>(&params[r],
                                base + (size_t(row / 8 + strip) * (k / 256) + h / 2) * 8 + r % 8);
                }
            }
#pragma unroll
            for (int i = 0; i < Tokens; i += Threads) {
                const int r = i + tid;
                if (r < Tokens) {
                    const bool valid = t0 + r < t;
                    cp_async_zfill<4>(&sums[r], x.sums + (valid ? size_t(h / 2) * t + t0 + r : 0),
                                      valid ? 4 : 0);
                }
            }
        }
    }
};

// With Lora, the epilogue applies the token scale to the accumulators, then adds the corrections
// before the BF16 casts: a block's job is its site, and with SwiGLU even strips hold gate rows and
// odd strips up rows of the same outputs, so row tile jj of site s is strip 2 jj + s.
template <int WM, int WN, int M, int N, int Depth, bool SwiGLU, bool Lora>
__global__ void immas(const __grid_constant__ Jobs jobs, Activations x,
                      const __grid_constant__ detail::LoraExpand lora) {
    using S = Stage<WM, WN, M, N>;
    extern __shared__ uint4 memory[];
    auto* stages = reinterpret_cast<S*>(memory);
    const int k = jobs.k, t = jobs.t, t0 = blockIdx.x * S::Tokens;
    static_assert(!SwiGLU || N % 2 == 0);
    int row      = blockIdx.y * (S::Rows / (SwiGLU ? 2 : 1));
    int site     = 0;
    const Job w  = SwiGLU ? jobs.jobs[0] : jobs.select(row, site);
    const int wm = threadIdx.x / (32 * WN), wn = (threadIdx.x / 32) % WN;
    const int lane = threadIdx.x % 32, gr = lane / 4, gc = lane % 4;
    const int m0 = wm * M * 16, n0 = wn * N * 8;
    float acc[M][N][4] = {};
    const int steps    = k / 128;
#pragma unroll
    for (int h = 0; h < Depth - 1; h++) {
        if (h < steps) stages[h].template fetch<SwiGLU>(w, jobs.jobs[1], x, row, t0, k, t, h);
        cp_commit();
    }
#pragma unroll 1
    for (int g = 0; g < steps / 2; g++) {
        int dots[M][N][4];
        float2 p[N][2];
        float sum[M][2];
#pragma unroll
        for (int half_idx = 0; half_idx < 2; half_idx++) {
            const int h = 2 * g + half_idx;
            cp_wait<Depth - 2>();
            __syncthreads();
            if (h + Depth - 1 < steps)
                stages[(h + Depth - 1) % Depth].template fetch<SwiGLU>(w, jobs.jobs[1], x, row, t0,
                                                                       k, t, h + Depth - 1);
            cp_commit();
            const S& sm = stages[h % Depth];
            if (half_idx == 0) {
#pragma unroll
                for (int n = 0; n < N; n++) {
                    p[n][0] = __half22float2(sm.params[n0 + 8 * n + 2 * gc]);
                    p[n][1] = __half22float2(sm.params[n0 + 8 * n + 2 * gc + 1]);
                }
#pragma unroll
                for (int m = 0; m < M; m++) {
                    sum[m][0] = float(sm.sums[m0 + m * 16 + gr]);
                    sum[m][1] = float(sm.sums[m0 + m * 16 + 8 + gr]);
                }
            }
            uint4 weights[N];
#pragma unroll
            for (int n = 0; n < N; n++) weights[n] = sm.b[wn * N + n][lane];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned a[M][4];
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const int r     = m0 + m * 16 + (lane % 16);
                    const auto addr = smem_addr(&sm.a[r][(2 * j + lane / 16) ^ (r % 8)]);
                    ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], addr);
                }
#pragma unroll
                for (int n = 0; n < N; n++) {
                    const auto v      = weights[n];
                    const unsigned q  = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
                    const unsigned lo = q & 0x0f0f0f0f, hi = (q >> 4) & 0x0f0f0f0f;
#pragma unroll
                    for (int m = 0; m < M; m++) {
                        if (half_idx == 0 && j == 0)
                            detail::mma_s8_seeded(dots[m][n], a[m], lo, hi, 0);
                        else
                            detail::mma_s8_accumulate(dots[m][n], a[m], lo, hi);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
#pragma unroll
            for (int n = 0; n < N; n++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 pair = p[n][j % 2];
                    const float v     = __fmaf_rn(sum[m][j / 2], pair.y, float(dots[m][n][j]));
                    acc[m][n][j]      = __fmaf_rn(v, pair.x, acc[m][n][j]);
                }
            }
        }
    }
    if constexpr (Lora) {
#pragma unroll
        for (int m = 0; m < M; m++) {
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const int tx  = t0 + m0 + m * 16 + gr + 8 * u;
                const float s = tx < t ? float(x.scales[tx]) : 0.0f;
#pragma unroll
                for (int n = 0; n < N; n++) {
                    acc[m][n][2 * u] *= s;
                    acc[m][n][2 * u + 1] *= s;
                }
            }
        }
        if constexpr (SwiGLU) {
            detail::lora_expand_mma_tokens_m<2, M, N / 2>(
                lora, 3u, t0 + m0, t, row + n0 / 2, w.n,
                [&](int s, int i, int jj) -> float(&)[4] { return acc[i][2 * jj + s]; });
        } else {
            detail::lora_expand_mma_tokens_site<M, N>(
                lora, site, t0 + m0, t, row + n0, w.n,
                [&](int i, int j) -> float(&)[4] { return acc[i][j]; });
        }
        // The masked expansion of an unselected token adds zeros, which may turn a +0 into -0.
#pragma unroll
        for (int m = 0; m < M; m++) {
#pragma unroll
            for (int n = 0; n < N; n++) {
#pragma unroll
                for (int j = 0; j < 4; j++) acc[m][n][j] = detail::lora_expand_seed(acc[m][n][j]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int tx = t0 + m0 + m * 16 + gr + 8 * u;
            if (tx < t) {
                const float s = Lora ? 1.0f : float(x.scales[tx]);
#pragma unroll
                for (int n = 0; n < N; n += (SwiGLU ? 2 : 1)) {
                    if constexpr (SwiGLU) {
                        float y[2];
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            const float gate = float(B(acc[m][n][2 * u + j] * s));
                            const float up   = float(B(acc[m][n + 1][2 * u + j] * s));
                            y[j]             = silu(gate) * up;
                        }
                        store_pair(w, row + (n0 + n * 8) / 2 + 2 * gc, tx, y[0], y[1]);
                    } else
                        store_pair(w, row + n0 + n * 8 + 2 * gc, tx, acc[m][n][2 * u] * s,
                                   acc[m][n][2 * u + 1] * s);
                }
            }
        }
    }
}

template <int WM, int WN, int M, int N, int Depth, bool SwiGLU, bool Lora>
void launch(const Jobs& jobs, Activations x, const detail::LoraExpand& lora, cudaStream_t stream) {
    using S             = Stage<WM, WN, M, N>;
    constexpr int bytes = sizeof(S) * Depth;
    if constexpr (bytes > 48 * 1024) {
        static const bool configured = [] {
            CUDA_CHECK(cudaFuncSetAttribute(immas<WM, WN, M, N, Depth, SwiGLU, Lora>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return true;
        }();
        (void)configured;
    }
    const dim3 grid(1 + (jobs.t - 1) / S::Tokens, jobs.rows / S::Rows);
    immas<WM, WN, M, N, Depth, SwiGLU, Lora><<<grid, S::Threads, bytes, stream>>>(jobs, x, lora);
    CUDA_CHECK(cudaGetLastError());
}

template <bool SwiGLU, bool Lora = false>
void dispatch(const TokenInt8& x, std::span<const AffineProjection> jobs, cudaStream_t stream,
              const detail::LoraExpand& lora = {}) {
    const int k = x.codes.ne[0], t = x.codes.ne[1];
    token(x, k, t);
    const Jobs args = make_jobs(jobs, k, t, QType::Q4G256_F16SO);
    const Activations a{static_cast<const signed char*>(x.codes.data),
                        static_cast<const half*>(x.scales.data),
                        static_cast<const int*>(x.sums.data)};
    // Narrow tiles keep many row blocks in flight for decode. At large T two
    // k128 stages of a 128x64 tile fit twice per SM and amortize the code lift.
    bool wide = true;
    for (const auto& job : jobs) wide &= job.weight.n % 128 == 0;
    if (t <= 16)
        launch<1, 4, 1, 2, 6, SwiGLU, Lora>(args, a, lora, stream);
    else if (t <= 64)
        launch<1, 4, 2, 2, 5, SwiGLU, Lora>(args, a, lora, stream);
    else if (t <= 128 && (SwiGLU || wide))
        launch<2, 4, 2, 4, 4, SwiGLU, Lora>(args, a, lora, stream);
    else if (t <= 768 && (SwiGLU || wide))
        launch<2, 4, 4, 4, 3, SwiGLU, Lora>(args, a, lora, stream);
    else
        launch<2, 2, 4, 4, 2, SwiGLU, Lora>(args, a, lora, stream);
}

// The gate and up sites of the LoRA form, each expanding its own shrink.
std::array<detail::LoraExpandSiteSpec, 2> swiglu_lora_sites(std::int32_t rows) {
    return {{{rows, 0}, {rows, 1}}};
}
} // namespace affine

void fractional_linear(const TokenInt8& x, std::span<const AffineProjection> jobs,
                       cudaStream_t stream) {
    affine::dispatch<false>(x, jobs, stream);
}

std::size_t fractional_linear_lora_workspace_capacity_bytes(std::int32_t lora_rank,
                                                            std::int32_t projections,
                                                            std::int32_t max_tokens) {
    if (!detail::lora_expand_registered_rank(lora_rank) || projections < 1 ||
        projections > detail::kLoraExpandMaxSites || max_tokens < 1) {
        throw std::invalid_argument("fractional_linear: LoRA capacity needs rank 8, 16, 32 or 64, "
                                    "one to four projections and positive T");
    }
    return detail::lora_expand_shrink_bytes(lora_rank, projections, max_tokens);
}

void fractional_linear(const TokenInt8& x, const Tensor& x_bf16,
                       std::span<const AffineProjection> jobs, const LoraGroup& lora,
                       const Tensor& adapter_index, WorkspaceArena& ws, cudaStream_t stream) {
    const int k = x.codes.ne[0], t = x.codes.ne[1];
    affine::matrix(x_bf16, DType::BF16, k, t);
    affine::require(!jobs.empty() && jobs.size() <= std::size_t{detail::kLoraExpandMaxSites},
                    "affine linear: expected one to four projections");
    // Each projection is one site expanding its own shrink.
    std::array<detail::LoraExpandSiteSpec, detail::kLoraExpandMaxSites> specs{};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        specs[i] = {jobs[i].weight.n, static_cast<std::int32_t>(i)};
    }
    const std::span<const detail::LoraExpandSiteSpec> sites(specs.data(), jobs.size());
    if (!detail::validate_lora_expand(lora, adapter_index, sites, k, t, "fractional_linear")) {
        fractional_linear(x, jobs, stream);
        return;
    }
    auto scope = ws.scope();
    const detail::LoraExpand exp =
        detail::prepare_lora_expand(x_bf16, lora, adapter_index, sites, ws, stream);
    affine::dispatch<false, true>(x, jobs, stream, exp);
}

void fractional_linear_swiglu(const TokenInt8& x, const Weight& gate, const Weight& up, Tensor& out,
                              cudaStream_t stream) {
    const AffineProjection jobs[] = {{gate, out}, {up, out}};
    affine::dispatch<true>(x, jobs, stream);
}

std::size_t fractional_linear_swiglu_lora_workspace_capacity_bytes(std::int32_t lora_rank,
                                                                   std::int32_t max_tokens) {
    if (!detail::lora_expand_registered_rank(lora_rank) || max_tokens < 1) {
        throw std::invalid_argument(
            "fractional_linear_swiglu: LoRA capacity needs rank 8, 16, 32 or 64 and positive T");
    }
    return detail::lora_expand_shrink_bytes(lora_rank, 2, max_tokens);
}

void fractional_linear_swiglu(const TokenInt8& x, const Tensor& x_bf16, const Weight& gate,
                              const Weight& up, const LoraGroup& lora, const Tensor& adapter_index,
                              Tensor& out, WorkspaceArena& ws, cudaStream_t stream) {
    const int k = x.codes.ne[0], t = x.codes.ne[1];
    affine::matrix(x_bf16, DType::BF16, k, t);
    affine::require(gate.n == up.n, "fractional linear swiglu: gate and up differ in rows");
    const auto sites = affine::swiglu_lora_sites(gate.n);
    if (!detail::validate_lora_expand(lora, adapter_index, sites, k, t,
                                      "fractional_linear_swiglu")) {
        fractional_linear_swiglu(x, gate, up, out, stream);
        return;
    }
    auto scope = ws.scope();
    const detail::LoraExpand exp =
        detail::prepare_lora_expand(x_bf16, lora, adapter_index, sites, ws, stream);
    const AffineProjection jobs[] = {{gate, out}, {up, out}};
    affine::dispatch<true, true>(x, jobs, stream, exp);
}
} // namespace ninfer::ops
