// ninfer::ops - tanh_softcap wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/softcap.h"

#include "ops/launcher/softcap.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool column_view(const Tensor& t, const Tensor& shape) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.ne[0] == shape.ne[0] &&
           t.ne[1] == shape.ne[1] && t.ne[2] == 1 && t.ne[3] == 1 && t.nb[0] == 4 &&
           (t.ne[1] == 1 || (t.nb[1] % 4 == 0 && t.nb[1] >= static_cast<std::int64_t>(t.ne[0]) * 4)) &&
           (reinterpret_cast<std::uintptr_t>(t.data) & 3U) == 0;
}

} // namespace

void tanh_softcap(const Tensor& x, float cap, Tensor& out, cudaStream_t stream) {
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || !column_view(x, x) || !column_view(out, x)) {
        throw std::invalid_argument("tanh_softcap: x and out must be FP32 [N,B] column views");
    }
    if (!(cap > 0.0F)) { throw std::invalid_argument("tanh_softcap: cap must be positive"); }
    if (x.data == out.data && x.ne[1] > 1 && x.nb[1] != out.nb[1]) {
        throw std::invalid_argument("tanh_softcap: an in-place call must use one layout");
    }
    detail::tanh_softcap_launch(x, cap, out, stream);
}

void scaled_tanh_softcap(const Tensor& x, float multiplier, float cap, Tensor& out,
                         cudaStream_t stream) {
    if (x.dtype != DType::BF16 || out.dtype != DType::FP32 || x.data == nullptr ||
        out.data == nullptr || x.numel() <= 0 || !x.is_contiguous() || !out.is_contiguous() ||
        x.ne[2] != 1 || x.ne[3] != 1 || out.ne[0] != x.ne[0] || out.ne[1] != x.ne[1] ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument(
            "scaled_tanh_softcap: x must be contiguous BF16 [N,B] and out FP32 [N,B]");
    }
    if ((reinterpret_cast<std::uintptr_t>(x.data) & 3U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(out.data) & 7U) != 0) {
        throw std::invalid_argument("scaled_tanh_softcap: x needs 4-byte and out 8-byte alignment");
    }
    if (!(cap > 0.0F) || !std::isfinite(multiplier)) {
        throw std::invalid_argument("scaled_tanh_softcap: cap must be positive, multiplier finite");
    }
    detail::scaled_tanh_softcap_launch(x, multiplier, cap, out, stream);
}

} // namespace ninfer::ops
