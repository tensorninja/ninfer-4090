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

template <class Body>
void relative_dispatch(RelativeCodec c, Body body) {
    switch (c) {
    case RelativeCodec::Ring:
        return body.template operator()<RelativeCodec::Ring>();
    case RelativeCodec::Bf16:
        return body.template operator()<RelativeCodec::Bf16>();
    case RelativeCodec::I8:
        return body.template operator()<RelativeCodec::I8>();
    case RelativeCodec::R8:
        return body.template operator()<RelativeCodec::R8>();
    case RelativeCodec::R4:
        return body.template operator()<RelativeCodec::R4>();
    case RelativeCodec::E8:
        return body.template operator()<RelativeCodec::E8>();
    }
}

struct RelativePlan {
    int splits, columns;
};

// Amortize prompt-only query preparation over the absolute key partitions.
inline constexpr int relative_prepare_width  = 64;
inline constexpr int relative_prepare_floats = 1024 + 128 / 2; // bias and rotated half query

// Segmented pass. `state` addresses the committed lane (select[0]) and the codec; `own` holds the
// private planes of the pass columns (row c*8+h on rings, page-major c/64 pages otherwise).
// Partitions are the absolute splits of relative_split, cut once at the frontier when it is not
// a split start: element(key) = relative_split(key) + (cut && key >= frontier).
struct RelativeSegmentedParams {
    RelativeParams state, own;
    const int* segments;
    int count, frontier, columns, cut, slots;
};

__host__ __device__ constexpr int relative_element(int key, bool ring, int frontier, int cut) {
    return relative_split(key, ring) + (cut && key >= frontier ? 1 : 0);
}

void relative_prologue_launch(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                              const Tensor& qs, const Tensor& rs, RelativeParams p, cudaStream_t s);
void relative_attention_launch(const Tensor& q, const Tensor& r, const Tensor& proj,
                               const Tensor& sinks, const Tensor& gate, RelativeParams p,
                               RelativePlan plan, float* scratch, Tensor& out, cudaStream_t stream);
void relative_segmented_prologue_launch(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                                        const Tensor& qs, const Tensor& rs,
                                        const RelativeSegmentedParams& p, cudaStream_t stream);
void relative_segmented_launch(const Tensor& q, const Tensor& r, const Tensor& proj,
                               const Tensor& sinks, const Tensor& gate,
                               const RelativeSegmentedParams& p, int chunk, float* scratch,
                               Tensor& out, cudaStream_t stream);
} // namespace ninfer::ops::detail
