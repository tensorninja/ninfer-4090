// ninfer::ops - embedding_rmsnorm wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/embedding_rmsnorm.h"

#include "ops/launcher/embedding_rmsnorm.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

bool usable(const Tensor& t) { return t.data != nullptr && t.is_contiguous() && aligned16(t.data); }

} // namespace

void embedding_rmsnorm(const Tensor& ids, const Tensor& table, const Tensor& weight, float eps,
                       Tensor& out, cudaStream_t stream) {
    const std::int32_t D = table.ne[0];
    const std::int32_t T = ids.ne[0];
    if (ids.dtype != DType::I32 || T <= 0 || ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
        throw std::invalid_argument("embedding_rmsnorm: ids must be I32 [T] with T > 0");
    }
    if (table.dtype != DType::BF16 || D <= 0 || D % 256 != 0 || D > 8192 || table.ne[1] <= 0 ||
        table.ne[2] != 1 || table.ne[3] != 1) {
        throw std::invalid_argument("embedding_rmsnorm: table must be BF16 [D,V], D % 256 == 0");
    }
    if (weight.dtype != DType::BF16 || weight.ne[0] != D || weight.ne[1] != 1 ||
        weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("embedding_rmsnorm: weight must be BF16 [D]");
    }
    if (out.dtype != DType::BF16 || out.ne[0] != D || out.ne[1] != T || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("embedding_rmsnorm: out must be BF16 [D,T]");
    }
    if (ids.data == nullptr || !ids.is_contiguous() || !usable(table) || !usable(weight) || !usable(out)) {
        throw std::invalid_argument(
            "embedding_rmsnorm: tensors must be non-null and contiguous (table, weight and out "
            "16-byte aligned)");
    }
    if (!(eps > 0.0F)) { throw std::invalid_argument("embedding_rmsnorm: eps must be positive"); }
    detail::embedding_rmsnorm_launch(ids, table, weight, eps, out, stream);
}

} // namespace ninfer::ops
