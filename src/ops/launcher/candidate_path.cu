// Implements: include/ninfer/ops/candidate_path.h
// Launch policy: top-k uses a (32 chunks x C) stage and a per-column merge, both 256 threads;
// path selection projects with one warp per rank row, then runs one 256-thread CTA per batch row.
#include "ops/launcher/candidate_path.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/candidate_path.cuh"

namespace ninfer::ops::detail {

void top_k_logits_launch(const Tensor& logits, std::int32_t domain, Tensor& partial_value,
                         Tensor& partial_index, Tensor& values, Tensor& indices,
                         cudaStream_t stream) {
    const unsigned columns = static_cast<unsigned>(logits.ne[1]);
    top_k_stage_kernel<<<dim3(kTopKChunks, columns), kTopKThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.nb[1] / 2, domain,
        static_cast<float*>(partial_value.data), static_cast<int*>(partial_index.data));
    CUDA_CHECK(cudaGetLastError());
    top_k_merge_kernel<<<columns, kTopKThreads, 0, stream>>>(
        static_cast<const float*>(partial_value.data), static_cast<const int*>(partial_index.data),
        static_cast<float*>(values.data), static_cast<int*>(indices.data));
    CUDA_CHECK(cudaGetLastError());
}

void candidate_path_select_launch(const Tensor& hidden, const Tensor& weight, const Tensor& values,
                                  const Tensor& indices, const Tensor& anchors,
                                  const Tensor& predecessor, const Tensor& successor,
                                  Tensor& projected, Tensor& path, cudaStream_t stream) {
    const int rank    = weight.ne[1];
    const int columns = hidden.ne[1];
    candidate_projection_kernel<<<
        dim3(static_cast<unsigned>(rank / 8), static_cast<unsigned>(columns)), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const __nv_bfloat16*>(weight.data), hidden.ne[0], rank,
        static_cast<float*>(projected.data));
    CUDA_CHECK(cudaGetLastError());
    candidate_path_kernel<<<static_cast<unsigned>(path.ne[1]), 256, 0, stream>>>(
        static_cast<const float*>(projected.data), static_cast<const float*>(values.data),
        static_cast<const int*>(indices.data), static_cast<const std::int32_t*>(anchors.data),
        static_cast<const __nv_bfloat16*>(predecessor.data),
        static_cast<const __nv_bfloat16*>(successor.data), path.ne[0],
        static_cast<std::int32_t*>(path.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
