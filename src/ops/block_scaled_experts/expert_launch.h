#pragma once
#include "ops/block_scaled_experts/launch.h"

namespace ninfer::ops::detail {
struct Codes {
    uint8_t* q;
    uint8_t* s;
    float* a;
};

struct Matrix {
    const uint8_t* q;
    const uint8_t* s;
    const float* a;
    const float* denominator;
};

struct Grouping {
    int* slots;
    int* counts;
    int2* tiles;
};

struct ExpertScratch {
    Codes y;
    Grouping group;
    __nv_bfloat16* activated;
    __nv_bfloat16* projected;
};

inline constexpr int kExpertChunk = 1024;

// Both routes accumulate in the same K order, so the crossover is a pure speed choice. Per-slot
// projection rereads an expert shared by several slots but outruns grouping through T=20 on RTX
// 4090 (DSpark verify spans; 28 vs 32 ms per B=2 W=8 round); the two tie at T=24.
inline constexpr bool group_experts(int t) { return t > 24; }

__host__ __device__ inline constexpr int tile_capacity(int t) {
    return t + 112;
} // ceil(p/8) slack <=128*7/8

void launch_block_experts(bool nv, Codes x, const int* ids, const float* gammas, Matrix up,
                          Matrix down, void* dst, bool fp32, ExpertScratch scratch, int t,
                          cudaStream_t stream);
} // namespace ninfer::ops::detail
