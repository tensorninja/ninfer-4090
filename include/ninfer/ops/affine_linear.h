#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

// All T are positive. Tensors are contiguous, fastest axis first. All buffers are
// caller-owned, mutually disjoint except for shared read-only inputs. No workspace,
// asynchronous on stream, capture safe. Matrix data and code planes are 16-byte aligned;
// weight metadata is 4-byte aligned (8 for W8), group32 bias is 4-byte aligned.
struct TokenInt8 {
    Tensor codes;  // I8 [K,T]
    Tensor scales; // FP16 [T]
    Tensor sums;   // I32 [T,K/256], sum of signed codes for each token and group
};

/**
 * Op: token INT8 encoding, optionally composed with one BF16 producer.
 * For each column of finite BF16 X[K,T], K=4096,6656 or 19968, write
 * s = fp16(max(max(abs(X))/127,2^-24)), a = clamp(roundEven(X/s),-127,127)
 * and the sums above. Division is FP32, s must be finite. For a producer X is
 * the BF16-rounded result of the following expression (also written to `bf16`
 * when non-null); input matrices have the same shape as X:
 *   RMSNorm: x * rsqrt(mean(x*x)+eps) * (centered ? BF16(1+w) : w), BF16 w[K];
 *   SwiGLU: (gate * sigmoid(gate)) * up;
 *   sigmoid gate: attention * sigmoid(gate).
 */
void quantize_token_int8(const Tensor& x, TokenInt8 out, cudaStream_t stream);
void rmsnorm_token_int8(const Tensor& x, const Tensor& w, float eps, bool centered, TokenInt8 out,
                        Tensor* bf16, cudaStream_t stream);
void swiglu_token_int8(const Tensor& gate, const Tensor& up, TokenInt8 out, Tensor* bf16,
                       cudaStream_t stream);
void sigmoid_gate_token_int8(const Tensor& attention, const Tensor& gate, TokenInt8 out,
                             Tensor* bf16, cudaStream_t stream);

/**
 * Op: centered RMSNorm followed by residual addition. For BF16 X and residual
 * [6656,T], BF16 w[6656] and positive finite eps, update each residual column
 * in place: residual = BF16(residual + BF16(X * rsqrt(mean(X*X)+eps) * BF16(1+w))).
 * X and w are read-only. No quantization or separate norm output.
 */
void centered_rmsnorm_add(const Tensor& x, const Tensor& w, float eps, Tensor& residual,
                          cudaStream_t stream);

/**
 * Op: gather Q4G256_F16SO [N,6656] AffineRow weights (mapped host or device).
 * Given I32 ids[T] in [0,N), write BF16 [6656,T]. Each row is decoded exactly to
 * x=BF16((q+offset)*scale) in FP32, optionally followed by x*rsqrt(mean(x^2)+1e-5).
 */
void fractional_embedding(const Tensor& ids, const Weight& table, bool normalize, Tensor& out,
                          cudaStream_t stream);

struct AffineProjection {
    Weight weight;
    Tensor out;
};

/**
 * Op: 1 to 4 independent Y_i = W_i X, sharing one input X[K,T].
 * W_i[N_i,K] Q4G256_F16SO AffineN8K128, N_i divisible by 64. Write disjoint
 * BF16 Y_i[N_i,T]. The TokenInt8 overload reads X=a*s per the observable codec
 * above, and computes scale*(dot(q,a)+offset*sum(a)) per group before the token
 * rescale. Thus it approximates the BF16-decoded W by distributing before rounding.
 * The BF16 overload reads X directly and uses BF16-decoded weights, K a multiple
 * of 256. A token's result is independent of T and its position for either profile.
 */
void fractional_linear(const TokenInt8& x, std::span<const AffineProjection> jobs,
                       cudaStream_t stream);
void fractional_linear(const Tensor& x, std::span<const AffineProjection> jobs,
                       cudaStream_t stream);

/**
 * Returns the transient capacity of the LoRA form below for every T in [1,max_tokens], with
 * `lora_rank` the largest leading rank any call evaluates (8, 16, 32 or 64) and `projections` the
 * largest job count of a call (1 to 4).
 */
[[nodiscard]] std::size_t fractional_linear_lora_workspace_capacity_bytes(std::int32_t lora_rank,
                                                                          std::int32_t projections,
                                                                          std::int32_t max_tokens);

/**
 * Op: fractional_linear over a token codec, LoRA form. `x_bf16` is the BF16 [K,T] matrix that `x`
 * encodes, and `lora` carries one site per job in job order, each [N_i,K] with its own A; any may
 * be inactive. With r = lora.rank and a = adapter_index[t / (T / adapter_index.ne[0])]:
 *   Y_i[:,t] = BF16((W_i X)[:,t] + B_i[a][:,:r] * (A_i[a][:r,:] * x_bf16[:,t]))   when a >= 0.
 * `adapter_index` routes columns as ops::lora_delta_add does.
 *
 * The correction reads the BF16 input, not the codec: only the base projection sees the INT8
 * activation, and the TokenInt8 criterion covers the call. The oracle evaluates W_i X in FP64 from
 * the exactly decoded weights and the represented codec, adds the FP64 correction and rounds once.
 * The kernel adds the correction to the token-scaled FP32 accumulator before the BF16 store,
 * expanding a private FP32 A x split into BF16 hi and lo halves through BF16 MMAs. A column whose
 * index is negative, and every column of a call whose sites are all inactive, is bit-identical to
 * the uncorrected form, and a column's result does not depend on T, its position or the other
 * columns' adapters. Every factor of every banked adapter must be finite (ops::LoraGroup).
 * Workspace is the caller's transient storage, scoped to the call.
 */
void fractional_linear(const TokenInt8& x, const Tensor& x_bf16,
                       std::span<const AffineProjection> jobs, const LoraGroup& lora,
                       const Tensor& adapter_index, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: two fractional_linear projections of the same shape, followed by
 * BF16(silu(BF16(gate X)) * BF16(up X)). Write only this BF16 [N,T] product.
 * The TokenInt8 overload feeds the next codec as swiglu_token_int8 does; the
 * BF16 overload is the A16 peer with the BF16 overload's profile.
 */
void fractional_linear_swiglu(const TokenInt8& x, const Weight& gate, const Weight& up, Tensor& out,
                              cudaStream_t stream);
void fractional_linear_swiglu(const Tensor& x, const Weight& gate, const Weight& up, Tensor& out,
                              cudaStream_t stream);

/**
 * Returns the transient capacity of the LoRA form below for every T in [1,max_tokens], with
 * `lora_rank` the largest leading rank any call evaluates (8, 16, 32 or 64).
 */
[[nodiscard]] std::size_t
fractional_linear_swiglu_lora_workspace_capacity_bytes(std::int32_t lora_rank,
                                                       std::int32_t max_tokens);

/**
 * Op: fractional_linear_swiglu over a token codec, LoRA form. `x_bf16` is the BF16 [K,T] matrix
 * that `x` encodes. With r = lora.rank and a = adapter_index[t / (T / adapter_index.ne[0])]:
 *   g[i,t] = (gate X)[i,t] + B_0[a][i,:r] * (A_0[a][:r,:] * x_bf16[:,t])   when a >= 0;
 *   u[i,t] = (up X)[i,t]   + B_1[a][i,:r] * (A_1[a][:r,:] * x_bf16[:,t])   when a >= 0;
 *   out[i,t] = BF16(silu(BF16(g)) * BF16(u)).
 * `lora` carries exactly two sites, gate then up, each [N,K] with its own A; either may be
 * inactive. `adapter_index` routes columns as ops::lora_delta_add does.
 *
 * The correction reads the BF16 input, not the codec: only the base projections see the INT8
 * activation, and the TokenInt8 criterion covers the call. The oracle evaluates g and u in FP64
 * from the represented inputs, the exactly decoded weights and factors. The kernel adds the
 * correction to the token-scaled FP32 gate and up accumulators before their BF16 casts, expanding
 * a private FP32 A x split into BF16 hi and lo halves through BF16 MMAs.
 * A column whose index is negative, and every column of a call whose sites are both inactive, is
 * bit-identical to the uncorrected form, and a column's result does not depend on T, its position
 * or the other columns' adapters. Every factor of every banked adapter must be finite
 * (ops::LoraGroup). Workspace is the caller's transient storage, scoped to the call.
 */
void fractional_linear_swiglu(const TokenInt8& x, const Tensor& x_bf16, const Weight& gate,
                              const Weight& up, const LoraGroup& lora, const Tensor& adapter_index,
                              Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: grouped affine or symmetric linear with bias. X BF16[K,T], bias BF16[N],
 * W[N,K] Q4G32_F16SM AffineN8K128 or W8G32_F16S RowSplit. N,K multiples of
 * 64,128 respectively. Decode each weight to BF16(q*scale+minimum) or
 * BF16(signed_code*scale), respectively. Write BF16 Y[N,T] = W X + bias.
 */
void group32_linear_bias(const Tensor& x, const Weight& weight, const Tensor& bias, Tensor& out,
                         cudaStream_t stream);

// Q4G32_F16SM form above with exact-erf GELU applied to W X + bias before BF16 storage.
void group32_linear_bias_gelu(const Tensor& x, const Weight& weight, const Tensor& bias,
                              Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
