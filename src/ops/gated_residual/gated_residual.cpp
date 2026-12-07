// ninfer::ops - gated residual wrapper: validation, workspace scope and launcher dispatch.
#include "ninfer/ops/gated_residual.h"

#include "ops/gated_residual/launch.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using detail::GatedResidualParams;
using detail::GatedResidualSource;

constexpr std::int32_t kS  = kGatedResidualStreams;
constexpr std::int32_t kH  = kGatedResidualHidden;
constexpr std::int32_t kHS = kS * kH;
constexpr std::int32_t kR  = kGatedResidualRank;
static_assert(kGatedResidualSyncInts == detail::kSyncInts);

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("gated_residual: " + message);
}

bool aligned(const void* p, std::uintptr_t alignment) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (alignment - 1)) == 0;
}

void require_matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                    const char* label) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != rows || t.ne[1] != cols ||
        t.ne[2] != 1 || t.ne[3] != 1) {
        fail(std::string(label) + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || !aligned(t.data, 16)) {
        fail(std::string(label) + " must be contiguous and 16-byte aligned");
    }
}

struct Span {
    std::uintptr_t begin, end;
};

Span span_of(const Tensor& t) {
    const auto begin = reinterpret_cast<std::uintptr_t>(t.data);
    return {begin, begin + t.bytes()};
}

bool overlap(Span a, Span b) { return a.begin < b.end && b.begin < a.end; }

bool overlap(const Tensor& a, const Tensor& b) {
    return a.data != nullptr && b.data != nullptr && overlap(span_of(a), span_of(b));
}

void require_w8(const Weight& w, std::int32_t n, std::int32_t k, const char* label) {
    if (w.qtype != QType::W8G32_F16S || w.layout != QuantLayout::RowSplit || w.n != n ||
        w.k != k || w.padded_shape[1] != k) {
        fail(std::string(label) + " must be W8G32_F16S row-split [" + std::to_string(n) + "," +
             std::to_string(k) + "]");
    }
    if (!aligned(w.qdata, 16) || !aligned(w.scales, 16)) {
        fail(std::string(label) + " planes must be non-null and 16-byte aligned");
    }
}

void validate_weights(const GatedResidualWeights& w) {
    require_matrix(w.norm, DType::BF16, kHS, 1, "norm");
    require_w8(w.down, kR, kHS, "down");
    require_w8(w.up, kHS, kR, "up");
    if (w.inject.data != nullptr) { require_matrix(w.inject, DType::BF16, kHS, kS, "inject"); }
}

void validate_outputs(const Tensor& x, const Tensor& w, const GatedResidualWeights& weights,
                      std::int32_t tokens) {
    require_matrix(x, DType::BF16, kH, tokens, "x");
    if (weights.inject.data != nullptr) {
        require_matrix(w, DType::FP32, kS, tokens, "w");
        if (overlap(x, w)) { fail("x and w must not overlap"); }
    } else if (w.data != nullptr) {
        fail("w must be empty for the mixer form (no inject matrix)");
    }
}

std::int32_t tokens_of(const Tensor& t) {
    if (t.ne[1] <= 0) { fail("T must be positive"); }
    return t.ne[1];
}

GatedResidualParams make_params(const GatedResidualWeights& weights, float eps,
                                std::int32_t tokens, Tensor& x, Tensor& w,
                                WorkspaceArena& workspace, Tensor& sync) {
    if (sync.data == nullptr || sync.dtype != DType::I32 || sync.ne[0] != kGatedResidualSyncInts ||
        sync.ne[1] != 1 || sync.ne[2] != 1 || sync.ne[3] != 1 || !sync.is_contiguous() ||
        !aligned(sync.data, 4)) {
        fail("sync must be a contiguous I32 [kGatedResidualSyncInts] tensor");
    }
    if (overlap(sync, x) || overlap(sync, w)) { fail("sync must not overlap an output"); }
    if (!(eps > 0.0F) || eps == std::numeric_limits<float>::infinity()) {
        fail("eps must be positive and finite");
    }
    const detail::GatedResidualWorkspaceLayout layout =
        detail::gated_residual_workspace_layout(tokens);
    const DeviceSpan scratch = workspace.alloc_bytes(layout.bytes);
    auto* base               = static_cast<std::uint8_t*>(scratch.data);
    const Span scratch_span{reinterpret_cast<std::uintptr_t>(base),
                            reinterpret_cast<std::uintptr_t>(base) + layout.bytes};
    if (overlap(scratch_span, span_of(x)) || (w.data != nullptr && overlap(scratch_span, span_of(w))) ||
        overlap(scratch_span, span_of(sync))) {
        fail("workspace must not overlap the outputs or sync");
    }

    GatedResidualParams p;
    p.norm        = static_cast<const __nv_bfloat16*>(weights.norm.data);
    p.down_codes  = static_cast<const std::uint8_t*>(weights.down.qdata);
    p.down_scales = static_cast<const std::uint8_t*>(weights.down.scales);
    p.up_codes    = static_cast<const std::uint8_t*>(weights.up.qdata);
    p.up_scales   = static_cast<const std::uint8_t*>(weights.up.scales);
    p.inject      = static_cast<const __nv_bfloat16*>(weights.inject.data);
    p.eps         = eps;
    p.T           = tokens;
    p.x           = static_cast<__nv_bfloat16*>(x.data);
    p.w_out       = static_cast<float*>(w.data);
    p.u           = reinterpret_cast<__nv_bfloat16*>(base + layout.u_offset);
    p.inv         = reinterpret_cast<float*>(base + layout.inv_offset);
    p.part        = reinterpret_cast<float*>(base + layout.part_offset);
    p.sumsq       = reinterpret_cast<float*>(base + layout.sumsq_offset);
    p.sync        = static_cast<int*>(sync.data);
    return p;
}

void require_disjoint_from_inputs(const Tensor& out, const char* label,
                                  std::initializer_list<const Tensor*> inputs) {
    for (const Tensor* input : inputs) {
        if (input != nullptr && overlap(out, *input)) {
            fail(std::string(label) + " must not overlap an input");
        }
    }
}

void validate_combine_inputs(const Tensor& h, const Tensor& y, const Tensor& w_prev,
                             std::int32_t tokens) {
    require_matrix(h, DType::BF16, kHS, tokens, "h");
    require_matrix(y, DType::BF16, kH, tokens, "y");
    require_matrix(w_prev, DType::FP32, kS, tokens, "w_prev");
}

void validate_residual_out(const Tensor& out, const Tensor& h, const Tensor& y,
                           const Tensor& w_prev, std::int32_t tokens) {
    require_matrix(out, DType::BF16, kHS, tokens, "residual_out");
    if (out.data != h.data && overlap(out, h)) {
        fail("residual_out must exactly alias h or be disjoint from it");
    }
    require_disjoint_from_inputs(out, "residual_out", {&y, &w_prev});
}

} // namespace

std::size_t gated_residual_workspace_capacity_bytes(std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("gated_residual workspace: invalid token interval");
    }
    // The partial buffers of both routes depend on the route and K split chosen for T, so the
    // layout is not monotonic in T.
    std::size_t bytes = 0;
    for (std::int32_t tokens = min_tokens; tokens <= max_tokens; ++tokens) {
        bytes = std::max(bytes, detail::gated_residual_workspace_layout(tokens).bytes);
    }
    return bytes;
}

void gated_residual_read(const Tensor& h, const GatedResidualWeights& weights, float eps,
                         Tensor& x, Tensor& w, WorkspaceArena& workspace, Tensor& sync,
                         cudaStream_t stream) {
    const std::int32_t tokens = tokens_of(h);
    validate_weights(weights);
    require_matrix(h, DType::BF16, kHS, tokens, "h");
    validate_outputs(x, w, weights, tokens);
    require_disjoint_from_inputs(x, "x", {&h});
    require_disjoint_from_inputs(w, "w", {&h});
    require_disjoint_from_inputs(sync, "sync", {&h});

    auto scope          = workspace.scope();
    GatedResidualParams p = make_params(weights, eps, tokens, x, w, workspace, sync);
    p.h                 = static_cast<const __nv_bfloat16*>(h.data);
    detail::gated_residual_launch(p, GatedResidualSource::Residual, stream);
}

void gated_residual_combine_read(const Tensor& h, const Tensor& y, const Tensor& w_prev,
                                 const GatedResidualWeights& weights, float eps,
                                 Tensor& residual_out, Tensor& x, Tensor& w,
                                 WorkspaceArena& workspace, Tensor& sync, cudaStream_t stream) {
    const std::int32_t tokens = tokens_of(h);
    validate_weights(weights);
    validate_combine_inputs(h, y, w_prev, tokens);
    validate_outputs(x, w, weights, tokens);
    validate_residual_out(residual_out, h, y, w_prev, tokens);
    require_disjoint_from_inputs(x, "x", {&h, &y, &w_prev, &residual_out});
    require_disjoint_from_inputs(w, "w", {&h, &y, &w_prev, &residual_out});
    require_disjoint_from_inputs(sync, "sync", {&h, &y, &w_prev, &residual_out});

    auto scope          = workspace.scope();
    GatedResidualParams p = make_params(weights, eps, tokens, x, w, workspace, sync);
    p.h                 = static_cast<const __nv_bfloat16*>(h.data);
    p.y                 = static_cast<const __nv_bfloat16*>(y.data);
    p.w_prev            = static_cast<const float*>(w_prev.data);
    p.h_out             = static_cast<__nv_bfloat16*>(residual_out.data);
    detail::gated_residual_launch(p, GatedResidualSource::Combine, stream);
}

void gated_residual_expand_read(const Tensor& e, const GatedResidualWeights& weights, float eps,
                                Tensor& residual_out, Tensor& x, Tensor& w,
                                WorkspaceArena& workspace, Tensor& sync, cudaStream_t stream) {
    const std::int32_t tokens = tokens_of(e);
    validate_weights(weights);
    require_matrix(e, DType::BF16, kH, tokens, "e");
    validate_outputs(x, w, weights, tokens);
    require_matrix(residual_out, DType::BF16, kHS, tokens, "residual_out");
    require_disjoint_from_inputs(residual_out, "residual_out", {&e});
    require_disjoint_from_inputs(x, "x", {&e, &residual_out});
    require_disjoint_from_inputs(w, "w", {&e, &residual_out});
    require_disjoint_from_inputs(sync, "sync", {&e, &residual_out});

    auto scope          = workspace.scope();
    GatedResidualParams p = make_params(weights, eps, tokens, x, w, workspace, sync);
    p.h                 = static_cast<const __nv_bfloat16*>(e.data);
    p.h_out             = static_cast<__nv_bfloat16*>(residual_out.data);
    detail::gated_residual_launch(p, GatedResidualSource::Expand, stream);
}

void gated_residual_combine(const Tensor& h, const Tensor& y, const Tensor& w_prev,
                            Tensor& residual_out, cudaStream_t stream) {
    const std::int32_t tokens = tokens_of(h);
    validate_combine_inputs(h, y, w_prev, tokens);
    validate_residual_out(residual_out, h, y, w_prev, tokens);
    detail::gated_residual_combine_launch(
        static_cast<const __nv_bfloat16*>(h.data), static_cast<const __nv_bfloat16*>(y.data),
        static_cast<const float*>(w_prev.data), static_cast<__nv_bfloat16*>(residual_out.data),
        tokens, stream);
}

} // namespace ninfer::ops
