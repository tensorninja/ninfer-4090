#pragma once
#include "ninfer/ops/bidirectional_gqa_attention.h"

namespace ninfer::ops::detail {
struct BlockContextPlanes {
    const void *k, *v;
    const int* pages;
    int stride;
};

void block_context_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& lengths,
                          const Tensor& selectors, BlockContextPlanes planes, int w, int b, int n,
                          float* tmp, Tensor& out, cudaStream_t stream);
} // namespace ninfer::ops::detail
