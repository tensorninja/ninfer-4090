#include "ninfer/ops/linear.h"

#include "core/layout.h"
#include "ops/common/lora_expand.h"
#include "ops/linear/bf16/bf16_config.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/w8/w8_dispatch.h"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::Q4G64_F16S:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5G64_F16S:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6G64_F16S:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::W8G32_F16S:
        detail::w8_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16_CTRL:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP32_CTRL:
    case QType::I32_CTRL:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

// The LoRA form's registered problems.
constexpr std::int32_t kVocabulary    = 248320;
constexpr std::int32_t kHidden        = 5120;
constexpr std::int32_t kDraftHeadRows = 131072;
constexpr std::int32_t kDraftHeadMaxT = 8;

constexpr std::array<detail::LoraExpandSiteSpec, 1> kLoraSites{{{kVocabulary, 0}}};

bool is_output_head(QType qtype, std::int32_t n, std::int32_t k) {
    return qtype == QType::W8G32_F16S && n == kVocabulary && k == kHidden;
}

bool is_draft_head(QType qtype, std::int32_t n, std::int32_t k) {
    return qtype == QType::Q4G64_F16S && n == kDraftHeadRows && k == kHidden;
}

void validate_lora_problem(QType qtype, std::int32_t n, std::int32_t k, std::int32_t min_tokens,
                           std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear LoRA: invalid token interval");
    }
    if (is_output_head(qtype, n, k)) { return; }
    if (is_draft_head(qtype, n, k)) {
        if (max_tokens > kDraftHeadMaxT) {
            throw std::invalid_argument("linear LoRA: the draft head registers T 1..8");
        }
        return;
    }
    throw std::invalid_argument("linear LoRA: only the output head [248320,5120] W8 and the draft "
                                "head [131072,5120] Q4 have a LoRA form");
}

void validate_row_map(const Weight& w, const Tensor& b_rows) {
    if (!is_draft_head(w.qtype, w.n, w.k)) {
        if (b_rows.data != nullptr) {
            throw std::invalid_argument("linear LoRA: the output head takes no row map");
        }
        return;
    }
    if (b_rows.dtype != DType::I32 || !b_rows.is_contiguous() || b_rows.data == nullptr ||
        b_rows.ne[0] != w.n || b_rows.ne[1] != 1 || b_rows.ne[2] != 1 || b_rows.ne[3] != 1) {
        throw std::invalid_argument("linear LoRA: the draft head needs a contiguous I32 [N] row "
                                    "map");
    }
}

} // namespace

std::size_t linear_lora_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                 std::int32_t input_rows, std::int32_t lora_rank,
                                                 std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_lora_problem(qtype, output_rows, input_rows, min_tokens, max_tokens);
    if (!detail::lora_expand_registered_rank(lora_rank)) {
        throw std::invalid_argument("linear LoRA workspace: rank must be 8, 16, 32 or 64");
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(detail::lora_expand_shrink_bytes(lora_rank, 1, max_tokens));
    return layout.peak_bytes(1);
}

void linear(const Tensor& x, const Weight& w, const LinearLora& lora, Tensor& out,
            WorkspaceArena& workspace, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    validate_lora_problem(w.qtype, w.n, w.k, x.ne[1], x.ne[1]);
    validate_row_map(w, lora.b_rows);
    if (!detail::validate_lora_expand(lora.group, lora.adapter_index, kLoraSites, x.ne[0], x.ne[1],
                                      "linear")) {
        dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
        return;
    }
    auto scope                      = workspace.scope();
    const detail::LoraExpand params = detail::prepare_lora_expand(x, lora.group, lora.adapter_index,
                                                                  kLoraSites, workspace, stream);
    if (is_output_head(w.qtype, w.n, w.k)) {
        if (w.padded_shape[1] != w.k) {
            throw std::invalid_argument("linear LoRA: the output head must not be K-padded");
        }
        detail::select_w8_vocabulary_lora_launch(x.ne[1])(x, w, out, params, stream);
        return;
    }
    detail::launch_q4_draft_head_lora(x, w, out, params,
                                      static_cast<const std::int32_t*>(lora.b_rows.data), stream);
}

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    switch (qtype) {
    case QType::Q4G64_F16S:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5G64_F16S:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6G64_F16S:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::W8G32_F16S:
        (void)detail::select_w8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_w8_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::BF16_CTRL:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::NVFP4:
        if (!detail::is_nvfp4_linear_problem(output_rows, input_rows) ||
            (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA4)) {
            throw std::invalid_argument("linear workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP32_CTRL:
    case QType::I32_CTRL:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, policy);
    dispatch_linear(x, w, out, policy, &workspace, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
}

} // namespace ninfer::ops
