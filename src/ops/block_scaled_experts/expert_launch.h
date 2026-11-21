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
    Codes x, y;
    Grouping group;
    __nv_bfloat16* activated;
    __nv_bfloat16* projected;
};

inline constexpr int kExpertChunk = 1024;

inline constexpr bool group_experts(int t) { return t > 8; }

__host__ __device__ inline constexpr int tile_capacity(int t) {
    return t + 112;
} // ceil(p/8) slack <=128*7/8

void launch_block_experts(bool nv, const __nv_bfloat16* x, const int* ids, const float* gammas,
                          Matrix up, Matrix down, void* dst, bool fp32, ExpertScratch scratch,
                          int t, cudaStream_t stream);
} // namespace ninfer::ops::detail
