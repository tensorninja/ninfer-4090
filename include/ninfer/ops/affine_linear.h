#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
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
