// ninfer::ops - tanh_softcap wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/softcap.h"

#include "ops/launcher/softcap.h"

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

} // namespace ninfer::ops
