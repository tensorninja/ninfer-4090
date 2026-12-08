#pragma once

#include "ninfer/ops/qsa_indexer.h"

namespace ninfer::ops::detail {
void launch_index_prepare(const Tensor& projection, const Tensor& positions, const Tensor& qw,
                          const Tensor& kw, const QsaIndexBatch& batch, const Tensor& slots,
                          Tensor& tails, Tensor& q, cudaStream_t stream);
void launch_index_carry(const Tensor& projection, const Tensor& positions, const Tensor& starts,
                        const Tensor& slots, const Tensor& ends, Tensor& tails,
                        cudaStream_t stream);
void launch_index_select(const Tensor& q, const QsaIndexBatch& batch, int begin, int length,
                         int stride, float* scores, Tensor& ids, Tensor& counts,
                         cudaStream_t stream);
} // namespace ninfer::ops::detail
