#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * @brief Permitted private activation-compute profiles for a linear projection.
 *
 * The policy constrains private route selection; it does not select a kernel or prescribe a
 * particular MMA instruction. The public activation and output tensors remain BF16 for every
 * policy.
 */
enum class LinearPolicy : std::uint8_t {
    A16Only, ///< Admit only A16 compute profiles.
    AllowA8, ///< Admit either A16 or A8 compute profiles.
    AllowA4, ///< Admit either A16 or A4 compute profiles.
};

/**
 * Returns the caller-owned transient capacity required by Linear for every T in the inclusive
 * `[min_tokens,max_tokens]` interval. Invalid registered profiles, policies, or intervals throw;
 * a legal route that requires no transient storage returns zero.
 */
[[nodiscard]] std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                          std::int32_t input_rows,
                                                          LinearPolicy policy,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens);

/**
 * @brief Applies a bias-free matrix projection independently to every input column.
 *
 * @details The ideal mathematical result is
 *
 * @f[
 *   \mathrm{ideal}_{n,t} =
 *   \sum_{k=0}^{K-1}
 *     \mathrm{FP32Dequant}(w)_{n,k}\,\mathrm{FP32}(x_{k,t}).
 * @f]
 *
 * `out` stores a BF16 approximation of this ideal result under the named numerical criterion for
 * the selected private activation-compute path.
 *
 * @par Logical tensors and layout
 * `x` is contiguous, non-null, 16-byte-aligned BF16 `[K,T]`, `w` has logical shape `[N,K]`, and
 * `out` is contiguous, non-null, 16-byte-aligned BF16 `[N,T]`. Every logical extent is positive;
 * in particular, `T=0` is invalid rather than a no-op. Dimension zero is stored fastest. The Op has
 * no bias, activation, residual addition, or transpose mode.
 *
 * @par Supported execution domain
 * Registered execution uses RowSplit Q4G64_F16S, Q5G64_F16S, Q6G64_F16S, or W8G32_F16S weights
 * with FP16 scales, block-scaled NVFP4 weights, plus registered contiguous BF16_CTRL problems.
 * The contiguous BF16 registrations include the spatial matrices [1024,1200], [1024,1024],
 * [4096,1024], [1024,4096], [4096,4096], [2304,4096], [1536,1176], [4096,6144], [6656,4096],
 * plus [2304,3072], [2304,9216] and
 * [{32,1024,3072,9216,201024},2304] with BF16 output. Each format owns a finite registry of exact
 * physical weight problems and selects its kernel internally; a valid encoding and alignment do
 * not imply arbitrary N/K support. The current
 * NVFP4 problems `[N,K]` in `{[14336,5120], [16384,5120], [34816,5120],
 * [5120,6144], [5120,17408]}` accept every positive T. Text and MTP packed-weight problems accept
 * every positive column extent T. Registered Vision problems accept raw-patch P in
 * `{4,8,...,131072}` or merged-token V in `[1,32768]`; a matrix column does not inherently
 * represent a text token. FP32_CTRL is unsupported.
 *
 * @par Numerical contract
 * Test fixture code materializes the persistent weight as its logical FP32 dequantized matrix.
 * The one Linear oracle accepts that matrix and the FP32 values represented by the BF16 activation,
 * evaluates every complete dot product with naive FP64 accumulation, and retains the FP64 result.
 * The BF16 output is promoted and compared against that result. Output representation,
 * accumulator precision, activation quantization, staging, reduction order, and kernel schedule
 * are private implementation effects covered by the named tolerance for the selected
 * activation-compute path; none is copied into the oracle. Kernel, schedule, template instance,
 * host launcher, and T region do not create separate criteria inside one path.
 *
 * @par Compute policy
 * `policy` specifies the permitted private activation-compute set. A permission does not require a
 * corresponding low-precision route: the resolved plan may remain A16 when that is the qualified
 * choice. BF16_CTRL admits only LinearPolicy::A16Only. Registered Q4/Q5/Q6/W8 formats admit
 * LinearPolicy::A16Only and LinearPolicy::AllowA8. NVFP4 admits A16Only and AllowA4; AllowA4
 * permits the private resolver to select either a qualified A16 route or activation quantization
 * to NVFP4 at every positive T. The selected route depends only on the registered problem and T.
 *
 * @par Workspace
 * `workspace` is caller-owned call-scoped transient storage sized by
 * linear_workspace_capacity_bytes(). It must not overlap x, any weight plane, or out. Linear does
 * not allocate device memory internally.
 *
 * @param[in] x Contiguous, non-null, 16-byte-aligned BF16 input matrix `[K,T]`.
 * @param[in] w Logical weight matrix `[N,K]` in a registered persistent format and layout.
 * @param[out] out Contiguous, non-null, 16-byte-aligned BF16 output matrix `[N,T]`. It must not
 * overlap `x` or any weight plane.
 * @param[in] policy Permitted private activation-compute profiles.
 * @param[in,out] workspace Caller-owned transient arena.
 * @param[in] stream CUDA stream on which execution is enqueued.
 */
void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream);

/**
 * @brief Applies the A16-only form of the bias-free matrix projection.
 *
 * @details This overload admits only A16 compute and requires no transient workspace. All tensor,
 * weight, aliasing, and execution-domain requirements of the policy-bearing overload apply.
 *
 * @param[in] x Contiguous BF16 input matrix `[K,T]`.
 * @param[in] w Logical weight matrix `[N,K]` in a registered persistent format and layout.
 * @param[out] out Contiguous BF16 output matrix `[N,T]`.
 * @param[in] stream CUDA stream on which execution is enqueued.
 */
void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

/**
 * Banked low-rank correction of the projection, for the LoRA form below.
 *
 * `group` carries exactly one site whose A is `[stored_rank, K]`; it may be inactive.
 * `adapter_index` routes the T columns as ops::lora_delta_add does: one entry for the whole call,
 * one per column, or one per equal run of columns, and a negative entry leaves its columns
 * uncorrected. `b_rows` is empty or a contiguous I32 `[N]` row map: output row n reads B row
 * `b_rows[n]`, each in `[0, site.n)`. Without a map, output row n reads B row n and `site.n` is N.
 */
struct LinearLora {
    LoraGroup group;
    Tensor adapter_index;
    Tensor b_rows;
};

/**
 * Returns the transient capacity of the LoRA form for every T in the inclusive
 * [min_tokens,max_tokens] interval, with `lora_rank` the largest leading rank any call evaluates.
 * Invalid profiles, ranks or intervals throw.
 */
[[nodiscard]] std::size_t
linear_lora_workspace_capacity_bytes(QType qtype, std::int32_t output_rows, std::int32_t input_rows,
                                     std::int32_t lora_rank, std::int32_t min_tokens,
                                     std::int32_t max_tokens);

/**
 * @brief The A16 projection with a banked low-rank correction.
 *
 * @details With `r = group.rank`, `a = adapter_index[t / (T / adapter_index.ne[0])]` and
 * `m(n)` the B row of output row n,
 *
 *   ideal[n,t] = Linear(x,w)[n,t] + B[a][m(n), :r] . (A[a][:r, :] x[:,t])
 *
 * when a >= 0, and the uncorrected value otherwise.
 *
 * @par Supported execution domain
 * The output head: W8G32_F16S RowSplit `[248320,5120]` at every positive T, without a row map.
 * The MTP draft head: Q4G64_F16S RowSplit `[131072,5120]` at T in 1..8, whose rows are a
 * shortlist of the vocabulary; it requires the row map onto the vocabulary-wide site
 * (`site.n` = 248320). Every other weight has no LoRA form.
 *
 * @par Numerical contract
 * The oracle exact-decodes the weight and the factors and evaluates `ideal` naively in FP64 from
 * the represented BF16 x. Every route adds the correction to its FP32 projection before the one
 * BF16 store, and each route is the base route Linear selects at the same T. `A x` is a private
 * FP32 intermediate computed with the reduction tree of ops::lora_delta_add, so it does not depend
 * on the call width. The W8 small-T and MMA routes expand it with BF16 MMAs over its BF16 hi and
 * lo halves after the base K loop; the Q4 routes add one FP32 dot per element. That is accepted
 * reassociation held to the A16 criterion. A column whose adapter index is negative, and every
 * column of a call whose site is inactive, is value-identical to the uncorrected Linear; so is an
 * element whose computed correction is exactly zero. Value-identical is bit-identical, except that
 * the W8 MMA route (T >= 34) adds exact zeros to such an element, and to a negative-index column
 * that shares a warp tile with corrected columns, so a negative zero may become a positive zero.
 *
 * @par Precondition
 * Every factor value of every banked adapter is finite (ops::LoraGroup).
 *
 * @par Workspace
 * Caller-owned transient storage reported by linear_lora_workspace_capacity_bytes(), scoped to
 * the call. x, out, the factors, the selectors, the row map and live workspace must not overlap.
 */
void linear(const Tensor& x, const Weight& w, const LinearLora& lora, Tensor& out,
            WorkspaceArena& workspace, cudaStream_t stream);

/** Affine projection: out[n,t] = bias[n] + sum_k w[n,k] * x[k,t]. Same BF16 A16
 * matrix/layout contract as linear; contiguous, non-overlapping BF16 bias [N].
 * Registered [N,K] = [1024,1024], [4096,1024], [1024,4096]. No workspace.
 */
void linear_bias(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
                 cudaStream_t stream);

/** Unrounded FP32 output of the same bias-free dot product. Exact registration:
 * contiguous BF16_CTRL [201024,2304], contiguous BF16 x [2304,T], contiguous FP32 out
 * [201024,T], T > 0. Nonoverlapping, 16-byte-aligned buffers; no workspace, softcap or bias.
 * A last-column prefill readout passes the corresponding one-column input view.
 */
void linear_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
