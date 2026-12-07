#pragma once

#include "core/arena.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace ninfer::ops {
// All shapes below are physical row-major (Tensor::ne lists the axes in reverse).
// All views contiguous, naturally aligned and disjoint. No persistent state or host sync.
// BF16 x[T,K], T>0. All codec arithmetic is IEEE float RN, without contraction.
// NV: K divisible by 16. A=max(abs(row)), enc=min(1536/A,FLT_MAX), dec=1/enc.
// In each block with max magnitude B try E4M3 RN scales min(B*(enc*f),448),
// f=1/6 and 1/4. Round x*min(1/(s*dec),FLT_MAX) to saturating E2M1 RN-even.
// Minimize pairwise adjacent tree sum of abs((code*s)*(A*(1/1536))-x), ties keep 6.
// Outputs U8[T,K/2] low nibble first, E4M3[T,K/16], F32[T]. Signed zero preserved.
// A nonfinite row yields zero codes/scales and canonical NaN amax. No scratch.
void nvfp4_activation_quant(const Tensor& x, Tensor& codes, Tensor& scales, Tensor& amax,
                            cudaStream_t stream);
// MX: K divisible by 32. Each block's raw=max(abs(x))*(1/448), ignoring NaNs.
// UE8M0 exponent ceil(log2(raw))+127 clamped to [0,254] (zero -> 0; all NaN -> 255).
// Round clamp(x/2^(e-127),-448,448) to E4M3 RN-even, preserving signed zero;
// NaN lanes encode canonical 0x7f. Outputs E4M3[T,K], U8[T,K/32]. No scratch.
void mxfp8_activation_quant(const Tensor& x, Tensor& codes, Tensor& scales, cudaStream_t stream);
enum class ExpertBlockFormat { Nvfp4, Mxfp8 };

struct BlockScaledActivation {
    Tensor codes, scales, amax; // MX has no amax plane.
};

// Allocate the three (NV) or two (MX) public codec output planes for x[T,2304].
BlockScaledActivation alloc_expert_activation(WorkspaceArena& arena, ExpertBlockFormat format,
                                              int t);

// Finite BF16 x[T,2304], BF16 w[128,2304] (both 16-byte aligned), FP32 bias[128].
// s=sigmoid(x @ w.T).
// Sort by descending s+bias, ties by ascending expert id. Return first 8 ids (I32[T,8])
// and FP32[T,8] weights 8*s_i/(sum(selected s)+1e-20), and encode x using the
// corresponding activation codec above. Caller-owned workspace, stream ordered. Against FP64
// logits, selection can differ in near ties: for bounded logit dot products a
// conservative score margin per expert is 80*2^-24*sum(abs(w*x))/4 + 2^-22
// (72 products per partial, 5 tree levels, sigmoid Lipschitz 1/4, FP32 score
// and bias rounding for |bias|<=1). Compare the sum of both candidates' margins.
// Optional device U32 route_counts[128] gains 1 per (token, selected expert) with wrapping
// atomics. No other output depends on it.
size_t sigmoid_top8_quant_workspace_capacity_bytes(int min_tokens, int max_tokens);
void sigmoid_top8_quant(const Tensor& x, const Tensor& w, const Tensor& bias, Tensor& ids,
                        Tensor& weights, ExpertBlockFormat format,
                        BlockScaledActivation& activation, WorkspaceArena& workspace,
                        cudaStream_t stream, std::uint32_t* route_counts = nullptr);

struct ExpertBank {
    Tensor codes, scales, amax, denominator;
};

// Slot-zero device pointers to contiguous BF16 A[128,r,K] and B[128,2304,r].
// Strides between slots are in bytes; pointers and strides are 16-byte aligned.
// Both pointers null omits the site. B includes alpha/r and any rank padding is zero.
struct ExpertLoraSite {
    const void *a = nullptr, *b = nullptr;
    size_t a_stride = 0, b_stride = 0;
};

struct ExpertLora {
    Tensor input; // Original BF16[T,2304], 16-byte aligned, before activation quantization.
    Tensor slots; // Device I32[T]: -1 for base, otherwise a resident slot.
    ExpertLoraSite gate_up, down;
    int rank; // 8, 16, 32 or 64, common to the bank.
};

// Block-scaled top-8 SwiGLU. Encoded x[T,2304], I32 ids and FP32 gammas[T,8];
// each row has eight distinct ids in [0,128). BF16 or FP32 destination[T,2304].
// gate_up has (N,K)=(2304,2304) with gate/up in even/odd rows; down=(2304,1152).
// Both banks are native row-major. NV planes: U8[128,N,K/2], E4M3[128,N,K/16],
// FP32[128], FP32[1]. Weight = E2M1 * scale * amax[e]/denominator[0].
// MX: E4M3[128,N,K], UE8M0 (U8)[128,N,K/32], empty outer planes. Read the
// scale for each output row; values can differ within a nominal 32x32 tile.
// NV and MX code-plane bases must be aligned to 2 and 4 bytes, respectively.
// x uses the corresponding activation codec above (codes aligned as for weights). Project and round
// g,u to BF16; compute BF16((4*tanh(g/4)*sigmoid(g))*(25*tanh(u/25))*gamma), quantize this row with
// the same codec, then project down. Sum BF16 expert rows in rank order in FP32; cast once to the
// destination dtype. Finite inference domain. No aliasing. Enqueued on stream. Caller-owned
// workspace from a 256-byte aligned arena cursor. Optional LoRA adds B(A input) to each
// FP32 projection before its BF16 rounding, reading original x for gate_up and the BF16
// weighted SwiGLU (before re-quantization) for down. The rank intermediate is FP32.
size_t block_scaled_experts_workspace_capacity_bytes(ExpertBlockFormat format, int min_tokens,
                                                     int max_tokens, int lora_rank = 0);
void block_scaled_experts(const BlockScaledActivation& x, const Tensor& ids, const Tensor& gammas,
                          ExpertBlockFormat format, const ExpertBank& gate_up,
                          const ExpertBank& down, Tensor& destination, WorkspaceArena& workspace,
                          cudaStream_t stream, const ExpertLora* lora = nullptr);
} // namespace ninfer::ops
