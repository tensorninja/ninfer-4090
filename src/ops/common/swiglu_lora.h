#pragma once

// Banked gate/up low-rank correction that a fused SwiGLU epilogue adds to its FP32 pre-activations
// before silu(gate) * up (ops::linear_swiglu's LoRA form). The shrink A x is computed beforehand
// from the BF16 input; the epilogue only expands it against B. Host-visible so plans can carry it;
// the device half is swiglu_lora.cuh.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct SwiGluLora {
    // Adapter 0's B planes, row-major [intermediate, b_pitch], 16-byte aligned. A null plane is an
    // inactive site and adds nothing.
    const __nv_bfloat16* gate_b = nullptr;
    const __nv_bfloat16* up_b   = nullptr;
    // Elements from one adapter's plane to the next; multiples of 8.
    std::int64_t gate_b_stride = 0;
    std::int64_t up_b_stride   = 0;
    // FP32 [T][2][rank] for the call's T tokens: A_gate x, then A_up x. Defined for every token
    // whose adapter index is non-negative.
    const float* shrink = nullptr;
    // I32 selectors; entry t / adapter_span routes call token t, and span 0 routes the whole call
    // with entry 0. A negative entry leaves the token uncorrected.
    const std::int32_t* adapters = nullptr;
    std::int32_t adapter_span    = 0;
    // Leading rank evaluated (a multiple of 8) and the stored rank, the row pitch of both B planes.
    std::int32_t rank    = 0;
    std::int32_t b_pitch = 0;
    // Call token of the launch's column 0, for routes that split a call into several launches.
    std::int32_t token_offset = 0;
};

} // namespace ninfer::ops::detail
