#pragma once

// ninfer::ops::detail - private launch prototypes for embedding variants.

#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

enum class W8EmbedRoute {
    Auto,
    Grouped,
    Row,
};

void embed_gather_dense_launch(const Tensor& ids, const Tensor& table, Tensor& out,
                               cudaStream_t stream);
void embed_gather_q6_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
void embed_gather_w8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
void embed_gather_w8_2048_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 W8EmbedRoute route, cudaStream_t stream);
const char* w8_embed_route_name(W8EmbedRoute route);

// W8 D=5120 gather with the correction B[a][d, :rank] . A[a][:rank, id] of the group's one active
// site, routed by `adapter_index` (validated by the caller).
void embed_gather_w8_lora_launch(const Tensor& ids, const Weight& table, const LoraGroup& group,
                                 const Tensor& adapter_index, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
