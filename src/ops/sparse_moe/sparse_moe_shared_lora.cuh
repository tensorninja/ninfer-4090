#pragma once

// Device half of the shared expert's LoRA form. A kernel takes its correction as a template type:
// SparseMoeNoCorrection compiles the uncorrected kernel, LoraExpand the corrected one.

#include "ops/common/lora_expand.cuh"
#include "ops/sparse_moe/sparse_moe_shared_lora.h"

#include <type_traits>

namespace ninfer::ops::detail {

struct SparseMoeNoCorrection {};

template <class Correction>
inline constexpr bool kSparseMoeCorrects = std::is_same_v<Correction, LoraExpand>;

// Calls launch(SparseMoeNoCorrection{}) without a correction, launch(expand) with one.
template <class Launch>
void with_sparse_moe_correction(const LoraExpand* expand, Launch&& launch) {
    if (expand == nullptr) {
        launch(SparseMoeNoCorrection{});
    } else {
        launch(*expand);
    }
}

inline const LoraExpand* sparse_moe_gate_up_correction(const SparseMoeSharedCorrection* lora) {
    return lora != nullptr && lora->gate_up_active ? &lora->gate_up : nullptr;
}

inline const LoraExpand* sparse_moe_down_correction(const SparseMoeSharedCorrection* lora) {
    return lora != nullptr && lora->down_active ? &lora->down : nullptr;
}

} // namespace ninfer::ops::detail
