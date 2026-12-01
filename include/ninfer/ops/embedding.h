#pragma once

#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Gathers one embedding row per token:
 *
 *   ideal[d,t] = dequantize(table)[ids[t],d].
 *
 * `ids` is contiguous I32 [T], `out` is contiguous BF16 [D,T], and every id is in
 * [0,vocab). `table` has logical shape [vocab,D] and is contiguous BF16_CTRL, Q6G64_F16S
 * RowSplit, or W8G32_F16S RowSplit with FP16 scales. Dense BF16 values are copied bit-exactly. For
 * quantized tables, the oracle independently decodes each signed code and multiplies it by the
 * exact stored FP16 scale in FP64; the BF16 output is promoted and compared directly with that
 * ideal. Final output storage rounding belongs to the quantized embedding criterion, not the
 * oracle. The registered domains are Q6/D=5120 and W8/D=2048 or D=5120. With a W8G32_F16S table,
 * the code plane and `out` are 16-byte aligned. `out` must not overlap `ids` or any table plane.
 * There is no workspace or persistent state side effect.
 */
void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

/**
 * Banked low-rank correction of the gathered rows, for the LoRA form below.
 *
 * `group` carries exactly one site with K = vocab and N = D: A is `[stored_rank, vocab]` and B is
 * `[D, stored_rank]`, the orientation of a PEFT embedding adapter. It may be inactive.
 * `adapter_index` routes the T tokens as ops::lora_delta_add routes columns: one entry for the
 * whole call, one per token, or one per equal run of tokens; a negative entry leaves its tokens
 * uncorrected.
 */
struct EmbeddingLora {
    LoraGroup group;
    Tensor adapter_index;
};

/**
 * Embedding, LoRA form:
 *
 *   r = group.rank; a = adapter_index[t / (T / adapter_index.ne[0])];
 *   ideal[d,t] = dequantize(table)[ids[t],d] + B[a][d, :r] . A[a][:r, ids[t]]
 *
 * when a >= 0, and the uncorrected value otherwise. The registered domain is the W8G32_F16S
 * RowSplit table with D=5120 and any vocab, with the code plane and `out` 16-byte aligned as in
 * the plain form. The oracle exact-decodes the row and the factors and evaluates `ideal` in FP64;
 * the BF16 output is compared with it under the quantized embedding criterion. The kernel adds an
 * FP32 dot of the BF16 B row with the BF16 A column to the FP32 decoded value and rounds once. A
 * token's bits depend only on its id and its selector, never on the call width or its column. A
 * token whose adapter index is negative, and every token of a call whose site is inactive, is
 * bit-identical to the uncorrected form; so is an element whose computed correction is exactly
 * zero. Every factor value of every banked adapter is finite (ops::LoraGroup). `out` must not
 * overlap `ids`, a table plane, the factors or the selectors. There is no workspace or persistent
 * state side effect.
 */
void embedding(const Tensor& ids, const Weight& table, const EmbeddingLora& lora, Tensor& out,
               cudaStream_t stream);

} // namespace ninfer::ops
