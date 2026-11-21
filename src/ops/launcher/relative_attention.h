#pragma once
#include "ninfer/ops/relative_attention.h"

namespace ninfer::ops::detail {
enum class RelativeCodec { Ring, Bf16, I8, R8, R4, E8 };

struct RelativeParams {
    void *k, *v, *ks, *vs, *dk, *dv;
    const int *table, *pos, *select, *valid;
    int stride, width, batch;
    RelativeCodec codec;
};

// Narrow partitions expose enough parallelism for a single query. Beyond the
// first 4k global keys, amortize merge traffic over a larger absolute partition.
__host__ __device__ constexpr int relative_split(int key, bool ring) {
    return ring || key < 4096 ? key / 32 : 128 + (key - 4096) / 256;
}

__host__ __device__ constexpr int relative_split_start(int split, bool ring) {
    return ring || split < 128 ? split * 32 : 4096 + (split - 128) * 256;
}

struct RelativePlan {
    int splits, columns;
};

void relative_prologue_launch(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                              const Tensor& qs, const Tensor& rs, RelativeParams p, cudaStream_t s);
void relative_attention_launch(const Tensor& q, const Tensor& r, const Tensor& proj,
                               const Tensor& sinks, const Tensor& gate, RelativeParams p,
                               RelativePlan plan, float* scratch, Tensor& out, cudaStream_t stream);
} // namespace ninfer::ops::detail
