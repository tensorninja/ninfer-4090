#include "ninfer/ops/linear_swiglu.h"

#include "core/layout.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/w8/w8_linear_swiglu_plan.h"
#include "ops/launcher/lora_delta.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear_swiglu: invalid compute policy");
}

} // namespace

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_swiglu workspace: invalid profile or token interval");
    }
    if (qtype == QType::W8G32_F16S) {
        if (policy != LinearPolicy::A16Only) {
            throw std::invalid_argument("linear_swiglu workspace: W8 admits only A16");
        }
        (void)detail::w8_linear_swiglu_resolve_plan(
            {gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens});
        (void)detail::w8_linear_swiglu_resolve_plan(
            {gate_up_rows, gate_up_rows / 2, input_rows, input_rows, max_tokens});
        return 0;
    }
    if (qtype == QType::Q4G64_F16S) {
        if (policy == LinearPolicy::AllowA4) {
            throw std::invalid_argument("linear_swiglu workspace: Q4 admits A16 or A8");
        }
        return detail::q4_linear_swiglu_capacity_workspace_bytes(
            gate_up_rows, gate_up_rows / 2, input_rows, input_rows, policy, min_tokens, max_tokens);
    }
    if (qtype == QType::NVFP4 && gate_up_rows == 34816 && input_rows == 5120) {
        return detail::nvfp4_linear_swiglu_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    }
    throw std::invalid_argument("linear_swiglu workspace: unsupported weight format");
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    return linear_swiglu_workspace_capacity_bytes(qtype, gate_up_rows, input_rows,
                                                  LinearPolicy::A16Only, min_tokens, max_tokens);
}

namespace {

enum class SwiGluWeight { Q4, W8, Nvfp4 };

// Validates the uncorrected Op's operands and returns the registered weight profile.
SwiGluWeight validate_call(const Tensor& x, const Weight& gate_up_weight, const Tensor& out,
                           LinearPolicy policy) {
    validate_policy(policy);
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear_swiglu: x/out must be BF16");
    }
    const std::int32_t t   = x.ne[1];
    const bool large_shape = x.ne[0] == 5120 && out.ne[0] == 17408 && gate_up_weight.n == 34816 &&
                             gate_up_weight.k == 5120 && gate_up_weight.padded_shape[0] == 34816 &&
                             gate_up_weight.padded_shape[1] == 5120;
    const bool w8_shape = x.ne[0] == 2048 && out.ne[0] == 6144 && gate_up_weight.n == 12288 &&
                          gate_up_weight.k == 2048 && gate_up_weight.padded_shape[0] == 12288 &&
                          gate_up_weight.padded_shape[1] == 2048;
    if (t <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || out.ne[1] != t || out.ne[2] != 1 ||
        out.ne[3] != 1 || (!large_shape && !w8_shape)) {
        throw std::invalid_argument("linear_swiglu: invalid tensor shape");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear_swiglu: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear_swiglu: x/out must be non-null and 16-byte aligned");
    }

    const bool common_row_split =
        gate_up_weight.layout == QuantLayout::RowSplit &&
        gate_up_weight.scale_dtype == DType::FP16 && gate_up_weight.ndim == 2 &&
        gate_up_weight.shape[0] == gate_up_weight.n &&
        gate_up_weight.shape[1] == gate_up_weight.k && gate_up_weight.qdata != nullptr &&
        gate_up_weight.scales != nullptr;
    const bool q4_weight = large_shape && gate_up_weight.qtype == QType::Q4G64_F16S &&
                           gate_up_weight.group_size == 64 && gate_up_weight.group == 64 &&
                           common_row_split;
    const bool w8_weight = w8_shape && gate_up_weight.qtype == QType::W8G32_F16S &&
                           gate_up_weight.group_size == 32 && gate_up_weight.group == 32 &&
                           gate_up_weight.qhigh == nullptr &&
                           gate_up_weight.high_plane_bytes == 0 && common_row_split;
    const bool nvfp4_weight = large_shape && gate_up_weight.qtype == QType::NVFP4;
    if (!q4_weight && !w8_weight && !nvfp4_weight) {
        throw std::invalid_argument("linear_swiglu: unsupported weight");
    }

    if (nvfp4_weight) {
        (void)detail::validate_nvfp4_weight(gate_up_weight, "nvfp4 linear_swiglu");
        return SwiGluWeight::Nvfp4;
    }

    if (policy == LinearPolicy::AllowA4 || (w8_weight && policy != LinearPolicy::A16Only)) {
        throw std::invalid_argument("linear_swiglu: W8 admits only A16, Q4 admits A16 or A8");
    }
    if (!aligned_to(gate_up_weight.qdata, 16) ||
        !aligned_to(gate_up_weight.scales, w8_weight ? 16 : 4)) {
        throw std::invalid_argument("linear_swiglu: required code/scale alignment is missing");
    }
    return w8_weight ? SwiGluWeight::W8 : SwiGluWeight::Q4;
}

constexpr std::int32_t kLoraSites = 2;

bool registered_lora_rank(std::int32_t rank) {
    return rank == 8 || rank == 16 || rank == 32 || rank == 64;
}

// FP32 [T][2][rank] shrink of the gate and up sites, live across the route.
std::size_t shrink_bytes(std::int32_t rank, std::int32_t tokens) {
    return sizeof(float) * static_cast<std::size_t>(kLoraSites) * static_cast<std::size_t>(rank) *
           static_cast<std::size_t>(tokens);
}

// Returns whether either site is active; throws on a malformed group or selector.
bool validate_lora(const LinearSwiGluLora& lora, std::int32_t input_rows, std::int32_t output_rows,
                   std::int32_t tokens) {
    const LoraGroup& group = lora.group;
    if (group.site_count != kLoraSites) {
        throw std::invalid_argument(
            "linear_swiglu: the LoRA group must carry the gate and up sites");
    }
    if (!registered_lora_rank(group.rank) || !registered_lora_rank(group.stored_rank) ||
        group.rank > group.stored_rank) {
        throw std::invalid_argument(
            "linear_swiglu: LoRA ranks must be 8, 16, 32 or 64 with rank <= stored_rank");
    }
    if (group.adapter_count <= 0) {
        throw std::invalid_argument("linear_swiglu: LoRA adapter_count must be positive");
    }
    const Tensor& index = lora.adapter_index;
    if (index.dtype != DType::I32 || !index.is_contiguous() || index.data == nullptr ||
        index.ne[1] != 1 || index.ne[2] != 1 || index.ne[3] != 1 || index.ne[0] < 1 ||
        index.ne[0] > tokens || tokens % index.ne[0] != 0) {
        throw std::invalid_argument(
            "linear_swiglu: adapter_index must be contiguous rank-one I32 whose extent is 1 or an "
            "exact divisor of T");
    }
    bool active = false;
    for (std::int32_t site_index = 0; site_index < kLoraSites; ++site_index) {
        const LoraSite& site = group.sites[site_index];
        if (site.a == nullptr || site.b == nullptr) { continue; }
        active = true;
        if (site.n != output_rows || site.k != input_rows) {
            throw std::invalid_argument("linear_swiglu: LoRA site geometry is unregistered");
        }
        if (!aligned_to(site.a, 16) || !aligned_to(site.b, 16) || site.a_adapter_stride % 16 != 0 ||
            site.b_adapter_stride % 16 != 0 ||
            (group.adapter_count > 1 &&
             (site.a_adapter_stride == 0 || site.b_adapter_stride == 0))) {
            throw std::invalid_argument(
                "linear_swiglu: LoRA planes and adapter strides must be 16-byte aligned");
        }
    }
    return active;
}

} // namespace

std::size_t linear_swiglu_lora_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                        std::int32_t input_rows,
                                                        LinearPolicy policy, std::int32_t lora_rank,
                                                        std::int32_t min_tokens,
                                                        std::int32_t max_tokens) {
    if (qtype != QType::Q4G64_F16S) {
        throw std::invalid_argument("linear_swiglu LoRA workspace: only Q4 has a LoRA form");
    }
    if (!registered_lora_rank(lora_rank)) {
        throw std::invalid_argument("linear_swiglu LoRA workspace: rank must be 8, 16, 32 or 64");
    }
    const std::size_t route = linear_swiglu_workspace_capacity_bytes(
        qtype, gate_up_rows, input_rows, policy, min_tokens, max_tokens);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(shrink_bytes(lora_rank, max_tokens));
    if (route != 0) { (void)layout.alloc_bytes(route); }
    return layout.peak_bytes(1);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream) {
    switch (validate_call(x, gate_up_weight, out, policy)) {
    case SwiGluWeight::Nvfp4:
        detail::nvfp4_linear_swiglu_dispatch(x, gate_up_weight, out, policy, ws, stream);
        return;
    case SwiGluWeight::W8:
        detail::w8_linear_swiglu_dispatch(x, gate_up_weight, out, stream);
        return;
    case SwiGluWeight::Q4:
        detail::q4_linear_swiglu_dispatch(x, gate_up_weight, out, policy, nullptr, ws, stream);
        return;
    }
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, WorkspaceArena& ws,
                   cudaStream_t stream) {
    linear_swiglu(x, gate_up_weight, out, LinearPolicy::A16Only, ws, stream);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, const LinearSwiGluLora& lora,
                   Tensor& out, LinearPolicy policy, WorkspaceArena& ws, cudaStream_t stream) {
    if (validate_call(x, gate_up_weight, out, policy) != SwiGluWeight::Q4) {
        throw std::invalid_argument("linear_swiglu: only the Q4 profile has a LoRA form");
    }
    const std::int32_t tokens = x.ne[1];
    if (!validate_lora(lora, x.ne[0], out.ne[0], tokens)) {
        detail::q4_linear_swiglu_dispatch(x, gate_up_weight, out, policy, nullptr, ws, stream);
        return;
    }

    const LoraGroup& group  = lora.group;
    auto scope              = ws.scope();
    const DeviceSpan shrink = ws.alloc_bytes(shrink_bytes(group.rank, tokens));
    detail::lora_shrink_launch({&x, 1}, group, lora.adapter_index, static_cast<float*>(shrink.data),
                               stream);

    const auto plane = [](const LoraSite& site) {
        return site.a != nullptr && site.b != nullptr ? static_cast<const __nv_bfloat16*>(site.b)
                                                      : nullptr;
    };
    detail::SwiGluLora params;
    params.gate_b        = plane(group.sites[0]);
    params.up_b          = plane(group.sites[1]);
    params.gate_b_stride = static_cast<std::int64_t>(group.sites[0].b_adapter_stride / 2);
    params.up_b_stride   = static_cast<std::int64_t>(group.sites[1].b_adapter_stride / 2);
    params.shrink        = static_cast<const float*>(shrink.data);
    params.adapters      = static_cast<const std::int32_t*>(lora.adapter_index.data);
    params.adapter_span  = lora.adapter_index.ne[0] == 1 ? 0 : tokens / lora.adapter_index.ne[0];
    params.rank          = group.rank;
    params.b_pitch       = group.stored_rank;
    detail::q4_linear_swiglu_dispatch(x, gate_up_weight, out, policy, &params, ws, stream);
}

} // namespace ninfer::ops
