// ninfer::ops - candidate_path wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/candidate_path.h"

#include "core/layout.h"
#include "ops/launcher/candidate_path.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kChunks = 32;

bool matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t columns) {
    return t.data != nullptr && t.dtype == dtype && t.ne[0] == rows && t.ne[1] == columns &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous();
}

bool aligned16(const Tensor& t) { return (reinterpret_cast<std::uintptr_t>(t.data) & 15U) == 0; }

template <class Allocator>
void allocate_top_k(Allocator& workspace, std::int32_t columns, Tensor& value, Tensor& index) {
    value = workspace.alloc(DType::FP32, {kCandidatePathTopK, kChunks, columns});
    index = workspace.alloc(DType::I32, {kCandidatePathTopK, kChunks, columns});
}

} // namespace

std::size_t top_k_logits_workspace_capacity_bytes(std::int32_t columns) {
    if (columns <= 0) { throw std::invalid_argument("top_k_logits: columns must be positive"); }
    WorkspaceLayoutBuilder layout;
    Tensor value;
    Tensor index;
    allocate_top_k(layout, columns, value, index);
    return layout.peak_bytes(1);
}

void top_k_logits(const Tensor& logits, std::int32_t domain, Tensor& values, Tensor& indices,
                  WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t rows    = logits.ne[0];
    const std::int32_t columns = logits.ne[1];
    if (logits.data == nullptr || logits.dtype != DType::BF16 || rows <= 0 || columns <= 0 ||
        logits.ne[2] != 1 || logits.ne[3] != 1 || logits.nb[0] != 2 ||
        (columns > 1 && logits.nb[1] < 2LL * rows)) {
        throw std::invalid_argument("top_k_logits: logits must be a BF16 [R,C] column view");
    }
    if (domain < kChunks * kCandidatePathTopK || domain > rows) {
        throw std::invalid_argument("top_k_logits: domain must be in [512,R]");
    }
    if (!matrix(values, DType::FP32, kCandidatePathTopK, columns) ||
        !matrix(indices, DType::I32, kCandidatePathTopK, columns)) {
        throw std::invalid_argument("top_k_logits: values/indices must be [16,C]");
    }
    auto scope = workspace.scope();
    Tensor partial_value;
    Tensor partial_index;
    allocate_top_k(workspace, columns, partial_value, partial_index);
    detail::top_k_logits_launch(logits, domain, partial_value, partial_index, values, indices,
                                stream);
}

std::size_t candidate_path_select_workspace_capacity_bytes(std::int32_t columns) {
    if (columns <= 0) {
        throw std::invalid_argument("candidate_path_select: columns must be positive");
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::FP32, {kCandidatePathRank, columns});
    return layout.peak_bytes(1);
}

void candidate_path_select(const Tensor& hidden, const Tensor& weight, const Tensor& values,
                           const Tensor& indices, const Tensor& anchors, const Tensor& predecessor,
                           const Tensor& successor, Tensor& path, WorkspaceArena& workspace,
                           cudaStream_t stream) {
    const std::int32_t width      = hidden.ne[0];
    const std::int32_t positions  = path.ne[0];
    const std::int32_t batch      = path.ne[1];
    const std::int32_t vocabulary = predecessor.ne[1];
    if (width <= 0 || width % 256 != 0 || positions <= 0 || batch <= 0 ||
        !matrix(hidden, DType::BF16, width, positions * batch) || !aligned16(hidden) ||
        !matrix(weight, DType::BF16, width, kCandidatePathRank) || !aligned16(weight)) {
        throw std::invalid_argument("candidate_path_select: hidden/weight shapes are invalid");
    }
    if (!matrix(values, DType::FP32, kCandidatePathTopK, positions * batch) ||
        !matrix(indices, DType::I32, kCandidatePathTopK, positions * batch) ||
        !matrix(anchors, DType::I32, batch, 1) || !matrix(path, DType::I32, positions, batch)) {
        throw std::invalid_argument("candidate_path_select: candidate/anchor/path shapes invalid");
    }
    if (vocabulary <= 0 || !matrix(predecessor, DType::BF16, kCandidatePathRank, vocabulary) ||
        !matrix(successor, DType::BF16, kCandidatePathRank, vocabulary)) {
        throw std::invalid_argument("candidate_path_select: codebooks must be BF16 [V,256]");
    }
    auto scope       = workspace.scope();
    Tensor projected = workspace.alloc(DType::FP32, {kCandidatePathRank, positions * batch});
    detail::candidate_path_select_launch(hidden, weight, values, indices, anchors, predecessor,
                                         successor, projected, path, stream);
}

} // namespace ninfer::ops
