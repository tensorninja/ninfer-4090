#pragma once

// LoRA corrections of the W8 vocabulary projection's routes: the small-T epilogue and the MMA
// correction add the banked expand B[a][row, :r] . u[t] of a precomputed FP32 shrink to the route's
// FP32 sums before their one BF16 rounding (lora_expand_mma_rows_m; ops::linear's LoRA form).

#include "ops/common/lora_expand.cuh"

#include <cstdint>

namespace ninfer::ops::detail {

// Small-T: corrects warp 0's reduced 16-row tile. The expand lands in a zeroed tile first, and a
// sum takes only a nonzero correction, so a column whose selector is negative keeps its bits.
struct W8SmallTLoraEpilogue {
    static constexpr bool kCorrectsTile = true;
    LoraExpand lora;
    std::int32_t rows;

    template <int ActiveCols, int Nt>
    __device__ __forceinline__ void correct(int row0, float (&sums)[Nt][4]) const {
        float delta[Nt][4] = {};
        lora_expand_mma_rows_m<1, 1, Nt>(lora, 1u, row0, rows, 0, ActiveCols,
                                         [&](int, int, int j) -> float(&)[4] { return delta[j]; });
#pragma unroll
        for (int j = 0; j < Nt; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (delta[j][e] != 0.0f) { sums[j][e] += delta[j][e]; }
            }
        }
    }
};

// MMA GEMM: expands into a warp's finished accumulators after the K loop. Columns routed elsewhere
// receive exact zero products; a warp tile with no selected column issues no expand.
struct W8MmaLoraCorrection {
    LoraExpand lora;

    template <int MT, int NT>
    __device__ __forceinline__ void correct(int row0, int rows, int col0, int cols,
                                            float (&acc)[MT][NT][4]) const {
        lora_expand_mma_rows_m<1, MT, NT>(
            lora, 1u, row0, rows, col0, cols,
            [&](int, int i, int j) -> float(&)[4] { return acc[i][j]; });
    }
};

} // namespace ninfer::ops::detail
