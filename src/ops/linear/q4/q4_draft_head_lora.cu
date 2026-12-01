// LoRA form of the Q4 draft head: the vocabulary shortlist [131072,5120] whose output row n is
// vocabulary row b_rows[n]. Each route adds one FP32 dot of the mapped B row with the shrink to
// the row's FP32 projection before its BF16 rounding (lora_expand_add), so the draft head sees the
// same output-head correction as the full head.

#include "core/device.h"
#include "ops/common/lora_expand.cuh"
#include "ops/common/math.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_rowsplit_gemv.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

using Geometry             = Q4DraftHeadGeometry<5120>;
constexpr int kLastSmallT  = 8;
constexpr int kFirstSmallT = 2;

struct Q4DraftHeadLoraGemvEpilogue {
    LoraExpand lora;
    const std::int32_t* b_rows;

    template <bool SplitOutput, int SplitRow>
    __device__ __forceinline__ void operator()(__nv_bfloat16* out, __nv_bfloat16* out_tail, int row,
                                               float value) const {
        lora_expand_add<0>(lora, __ldg(b_rows + row), 0, value);
        q4_gemv_store<SplitOutput, SplitRow>(out, out_tail, row, value);
    }
};

struct Q4DraftHeadLoraSmallTEpilogue {
    LoraExpand lora;
    const std::int32_t* b_rows;
    __nv_bfloat16* out;

    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 sum) const {
        const int top    = __ldg(b_rows + row);
        const int bottom = __ldg(b_rows + row + 8);
        const auto put   = [&](int output_row, int b_row, int col, float value) {
            lora_expand_add<0>(lora, b_row, col, value);
            out[static_cast<std::int64_t>(col) * Geometry::kOutputRows + output_row] =
                __float2bfloat16_rn(value);
        };
        if (col0 < ActiveCols) {
            put(row, top, col0, sum.x);
            put(row + 8, bottom, col0, sum.z);
        }
        if (col0 + 1 < ActiveCols) {
            put(row, top, col0 + 1, sum.y);
            put(row + 8, bottom, col0 + 1, sum.w);
        }
    }
};

void launch_gemv(const Tensor& x, const Weight& w, Tensor& out, const LoraExpand& lora,
                 const std::int32_t* b_rows, cudaStream_t stream) {
    using Schedule = Q4GemvR4W1DirectSchedule;
    static_assert(Schedule::kActivationAccess == Q4GemvActivationAccess::Direct);
    const dim3 grid(static_cast<unsigned>(div_up(Geometry::kOutputRows, Schedule::kRowsPerCta)), 1u,
                    1u);
    q4_rowsplit_gemv_kernel<Schedule, false, 0, Q4DraftHeadLoraGemvEpilogue>
        <<<grid, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            nullptr, Geometry::kOutputRows, Geometry::kInputRows,
            Q4DraftHeadLoraGemvEpilogue{lora, b_rows});
    CUDA_CHECK(cudaGetLastError());
}

using LoraLaunch = void (*)(const Tensor&, const Weight&, Tensor&, const LoraExpand&,
                            const std::int32_t*, cudaStream_t);

template <int ActiveTokens>
void launch_small_t(const Tensor& x, const Weight& w, Tensor& out, const LoraExpand& lora,
                    const std::int32_t* b_rows, cudaStream_t stream) {
    using Schedule        = Q4DraftSmallTSchedule;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    auto* output          = static_cast<__nv_bfloat16*>(out.data);
    q4_small_t_mma_kernel<Geometry, 8, ActiveTokens, Q4DraftHeadLoraSmallTEpilogue>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), output,
            Q4DraftHeadLoraSmallTEpilogue{lora, b_rows, output});
    CUDA_CHECK(cudaGetLastError());
}

template <std::size_t... Offsets>
constexpr auto make_small_t_launchers(std::index_sequence<Offsets...>) {
    return std::array<LoraLaunch, sizeof...(Offsets)>{
        &launch_small_t<kFirstSmallT + static_cast<int>(Offsets)>...};
}

constexpr auto kSmallTLaunchers =
    make_small_t_launchers(std::make_index_sequence<kLastSmallT - kFirstSmallT + 1>{});

} // namespace

void launch_q4_draft_head_lora(const Tensor& x, const Weight& w, Tensor& out,
                               const LoraExpand& lora, const std::int32_t* b_rows,
                               cudaStream_t stream) {
    if (w.n != Geometry::kOutputRows || w.k != Geometry::kInputRows ||
        w.padded_shape[1] != Geometry::kInputRows || x.ne[1] < 1 || x.ne[1] > kLastSmallT) {
        throw std::invalid_argument("Q4 Linear draft-head LoRA: unsupported exact problem");
    }
    if (x.ne[1] == 1) {
        launch_gemv(x, w, out, lora, b_rows, stream);
        return;
    }
    kSmallTLaunchers[static_cast<std::size_t>(x.ne[1] - kFirstSmallT)](x, w, out, lora, b_rows,
                                                                       stream);
}

} // namespace ninfer::ops::detail
