#pragma once

// Banked low-rank correction that a projection epilogue adds to its FP32 accumulators: the expand
// B[a][row, :rank] . u[t] over a shrink u = A x computed beforehand from the BF16 input. Host
// visible so plans and launch parameters can carry it; the device half is lora_expand.cuh.
//
// An Op lists up to kLoraExpandMaxSites destinations (sites), each with its own B plane, and up to
// as many shrink vectors per token (slots). Sites that read one A share a slot: attention's query
// and output gate expand the same shrink.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

inline constexpr int kLoraExpandMaxSites = 4;

struct LoraExpandSite {
    // Adapter 0's B plane, row-major [rows, b_pitch], 16-byte aligned. Null is an inactive site,
    // which adds nothing.
    const __nv_bfloat16* b = nullptr;
    // Elements from one adapter's plane to the next; a multiple of 8.
    std::int64_t b_stride = 0;
    // The shrink vector this site expands.
    std::int32_t shrink_slot = 0;
};

struct LoraExpand {
    LoraExpandSite sites[kLoraExpandMaxSites];
    // FP32 [T][shrink_slots][rank] for the call's T tokens. Defined for every token whose adapter
    // index is non-negative.
    const float* shrink = nullptr;
    // I32 selectors; entry t / adapter_span routes call token t, and span 0 routes the whole call
    // with entry 0. A negative entry leaves the token uncorrected.
    const std::int32_t* adapters = nullptr;
    std::int32_t adapter_span    = 0;
    std::int32_t shrink_slots    = 0;
    // Leading rank evaluated (a multiple of 8) and the stored rank, the row pitch of every B plane.
    std::int32_t rank    = 0;
    std::int32_t b_pitch = 0;
    // Call token of the launch's column 0, for routes that split a call into several launches.
    std::int32_t token_offset = 0;
};

// One registered destination of an Op's LoRA form: its row count and its shrink slot.
struct LoraExpandSiteSpec {
    std::int32_t rows;
    std::int32_t shrink_slot;
};

// Bank ranks a LoRA form evaluates: 8, 16, 32 or 64.
bool lora_expand_registered_rank(std::int32_t rank);

// Validates `group` and `adapter_index` for an Op whose sites are `sites` in group order over
// `input_rows` and `tokens` columns: ranks 8/16/32/64 with rank <= stored_rank, aligned planes and
// strides, the registered geometry, and sites of one slot reading one A plane. Returns whether any
// site is active. Throws std::invalid_argument prefixed by `op`.
bool validate_lora_expand(const LoraGroup& group, const Tensor& adapter_index,
                          std::span<const LoraExpandSiteSpec> sites, std::int32_t input_rows,
                          std::int32_t tokens, const char* op);

// Bytes of the FP32 [tokens][slots][rank] shrink plane.
std::size_t lora_expand_shrink_bytes(std::int32_t rank, std::int32_t slots, std::int32_t tokens);

// Allocates the shrink plane in `ws` (the caller holds the scope), launches the shrink of every
// slot's A against `x`, and returns the expand parameters of a validated, active group.
LoraExpand prepare_lora_expand(const Tensor& x, const LoraGroup& group, const Tensor& adapter_index,
                               std::span<const LoraExpandSiteSpec> sites, WorkspaceArena& ws,
                               cudaStream_t stream);

} // namespace ninfer::ops::detail
