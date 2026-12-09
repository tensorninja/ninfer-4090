#include "ops/qsa_indexer/launch.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void tensor(const Tensor& v, const char* name, DType dtype, int x, int y = 1, int z = 1,
            int alignment = 0) {
    if (!v.data || v.dtype != dtype || x <= 0 || y <= 0 || z <= 0 || v.ne[0] != x || v.ne[1] != y ||
        v.ne[2] != z || v.ne[3] != 1 || !v.is_contiguous() ||
        reinterpret_cast<std::uintptr_t>(v.data) % (alignment ? alignment : dtype_size(dtype))) {
        throw std::invalid_argument(std::string("qsa_indexer: invalid ") + name);
    }
}

void validate(const Tensor& q, const QsaIndexBatch& a) {
    const int t = q.ne[1], b = q.ne[2];
    if (t < 1 || t > 8192 || b < 1 || b > 8) throw std::invalid_argument("qsa_indexer: T/B");
    tensor(q, "q", DType::BF16, 512, t, b, 16);
    tensor(a.keys, "keys", DType::BF16, 128, 16, a.keys.ne[2], 16);
    tensor(a.tables, "tables", DType::I32, a.tables.ne[0], a.tables.ne[1]);
    tensor(a.rows, "rows", DType::I32, b);
    tensor(a.starts, "starts", DType::I32, b);
}

// Reuse a bounded number of score rows rather than materializing T x context.
int chunk(int lanes) { return 256 / lanes; }

int score_stride(int context) {
    const int groups = context / 4;
    return groups <= 512 ? 0 : (groups + 63) / 64 * 64;
}
} // namespace

void qsa_index_prepare(const Tensor& projection, const Tensor& positions, const Tensor& qw,
                       const Tensor& kw, const QsaIndexBatch& batch, const Tensor& slots,
                       Tensor& tails, Tensor& q, cudaStream_t stream) {
    validate(q, batch);
    const int t = q.ne[1], b = q.ne[2];
    tensor(projection, "projection", DType::BF16, 640, t, b);
    tensor(positions, "positions", DType::I32, t * b, 3);
    tensor(qw, "q norm", DType::FP32, 128);
    tensor(kw, "k norm", DType::FP32, 128);
    tensor(slots, "slots", DType::I32, 2, b);
    tensor(tails, "tails", DType::BF16, kQsaTailWords, tails.ne[1]);
    detail::launch_index_prepare(projection, positions, qw, kw, batch, slots, tails, q, stream);
}

void qsa_index_carry(const Tensor& projection, const Tensor& positions, const Tensor& starts,
                     const Tensor& slots, const Tensor& ends, Tensor& tails,
                     cudaStream_t stream) {
    const int t = projection.ne[1], b = projection.ne[2];
    if (t < 1 || t > 8192 || b < 1 || b > 8) throw std::invalid_argument("qsa_indexer: T/B");
    tensor(projection, "projection", DType::BF16, 640, t, b);
    tensor(positions, "positions", DType::I32, t * b, 3);
    tensor(starts, "starts", DType::I32, b);
    tensor(slots, "slots", DType::I32, 2, b);
    tensor(ends, "ends", DType::I32, b);
    tensor(tails, "tails", DType::BF16, kQsaTailWords, tails.ne[1]);
    detail::launch_index_carry(projection, positions, starts, slots, ends, tails, stream);
}

std::size_t qsa_index_select_workspace_capacity_bytes(int lanes, int max_context, int min_tokens,
                                                      int max_tokens) {
    if (lanes < 1 || lanes > 8 || min_tokens < 1 || max_tokens < min_tokens || max_tokens > 8192 ||
        max_context < max_tokens || max_context > 262144)
        throw std::invalid_argument("qsa_index_select: envelope");
    return sizeof(float) * score_stride(max_context) * lanes * std::min(max_tokens, chunk(lanes));
}

void qsa_index_select(const Tensor& q, const QsaIndexBatch& batch, int context, Tensor& ids,
                      Tensor& counts, WorkspaceArena& workspace, cudaStream_t stream) {
    validate(q, batch);
    const int t = q.ne[1], b = q.ne[2];
    tensor(ids, "ids", DType::I32, 512, t, b);
    tensor(counts, "counts", DType::I32, t, b);
    const auto bytes = qsa_index_select_workspace_capacity_bytes(b, context, t, t);
    if ((context + 63) / 64 > batch.tables.ne[0])
        throw std::invalid_argument("qsa_index_select: short table");
    auto scope   = workspace.scope();
    auto* scores = bytes ? static_cast<float*>(workspace.alloc_bytes(bytes).data) : nullptr;
    for (int i = 0; i < t; i += chunk(b))
        detail::launch_index_select(q, batch, i, std::min(t - i, chunk(b)), score_stride(context),
                                    scores, ids, counts, stream);
}

namespace {
void validate_segments(const Tensor& seg, int n, int prefix) {
    if (n < 1 || n > 8192 || seg.ne[1] > n || prefix < 0 || prefix >= 262144)
        throw std::invalid_argument("qsa_indexer: segmented N/prefix");
    tensor(seg, "segments", DType::I32, 2, seg.ne[1]);
}
} // namespace

void qsa_index_prepare_segmented(const Tensor& projection, const Tensor& positions,
                                 const Tensor& qw, const Tensor& kw, const Tensor& seg, int prefix,
                                 const Tensor& tail, Tensor& local, Tensor& q,
                                 cudaStream_t stream) {
    const int n = q.ne[1];
    validate_segments(seg, n, prefix);
    tensor(q, "q", DType::BF16, 512, n, 1, 16);
    tensor(local, "local keys", DType::BF16, 128, n, 1, 16);
    tensor(projection, "projection", DType::BF16, 640, n);
    tensor(positions, "positions", DType::I32, n, 3);
    tensor(qw, "q norm", DType::FP32, 128);
    tensor(kw, "k norm", DType::FP32, 128);
    tensor(tail, "tail", DType::BF16, kQsaTailWords);
    detail::launch_prepare_segmented(projection, positions, qw, kw, seg, prefix, tail, local, q,
                                     stream);
}

std::size_t qsa_index_select_segmented_workspace_capacity_bytes(int context, int lo, int hi) {
    if (context < 1 || context > 262144 || lo < 1 || hi < lo || hi > 8192)
        throw std::invalid_argument("qsa_index_select_segmented: envelope");
    return sizeof(float) * score_stride(context) * std::min(hi, chunk(1));
}

void qsa_index_select_segmented(const Tensor& q, const Tensor& keys, const Tensor& tables,
                                const Tensor& row, const Tensor& seg, int prefix,
                                const Tensor& local, int context, Tensor& ids, Tensor& counts,
                                WorkspaceArena& ws, cudaStream_t stream) {
    const int n = q.ne[1];
    validate_segments(seg, n, prefix);
    tensor(q, "q", DType::BF16, 512, n, 1, 16);
    tensor(local, "local keys", DType::BF16, 128, n, 1, 16);
    tensor(keys, "keys", DType::BF16, 128, 16, keys.ne[2], 16);
    tensor(tables, "tables", DType::I32, tables.ne[0], tables.ne[1]);
    tensor(row, "row", DType::I32, 1);
    tensor(ids, "ids", DType::I32, 512, n);
    tensor(counts, "counts", DType::I32, n);
    if (context <= prefix || tables.ne[0] < (prefix / 4 + 15) / 16)
        throw std::invalid_argument("qsa_index_select_segmented: context/table");
    auto bytes   = qsa_index_select_segmented_workspace_capacity_bytes(context, n, n);
    auto scope   = ws.scope();
    auto* scores = bytes ? static_cast<float*>(ws.alloc_bytes(bytes).data) : nullptr;
    for (int i = 0; i < n; i += chunk(1))
        detail::launch_select_segmented(q, keys, tables, row, seg, prefix, local, i,
                                        std::min(n - i, chunk(1)), score_stride(context), scores,
                                        ids, counts, stream);
}
} // namespace ninfer::ops
