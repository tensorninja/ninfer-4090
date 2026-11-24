// ninfer::ops - block_dynamic_conv wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/block_dynamic_conv.h"

#include "ops/launcher/block_dynamic_conv.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool aligned16(const Tensor& t) { return (reinterpret_cast<std::uintptr_t>(t.data) & 15U) == 0; }

bool plain_matrix(const Tensor& t, std::int32_t rows, std::int32_t columns) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == rows && t.ne[1] == columns &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous() && aligned16(t);
}

} // namespace

void block_dynamic_conv(const Tensor& x, const Tensor& coefficients, const Tensor& base,
                        std::int32_t block, bool accumulate, Tensor& out, cudaStream_t stream) {
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    if (hidden <= 0 || hidden % 128 != 0 || columns <= 0 || block <= 0 || columns % block != 0) {
        throw std::invalid_argument("block_dynamic_conv: x must be BF16 [H%128==0, block*B]");
    }
    const std::int32_t groups = hidden / 16;
    if (!plain_matrix(x, hidden, columns) || !plain_matrix(out, hidden, columns) ||
        !plain_matrix(base, hidden, 2)) {
        throw std::invalid_argument("block_dynamic_conv: x/out/base must be contiguous BF16");
    }
    if (coefficients.data == nullptr || coefficients.dtype != DType::BF16 ||
        coefficients.ne[0] != 2 * groups || coefficients.ne[1] != columns ||
        coefficients.ne[2] != 1 || coefficients.ne[3] != 1 || coefficients.nb[0] != 2 ||
        (columns > 1 && (coefficients.nb[1] % 2 != 0 || coefficients.nb[1] < 4LL * groups))) {
        throw std::invalid_argument("block_dynamic_conv: coefficients must be a BF16 [2G,C] view");
    }
    if (out.data == x.data || out.data == coefficients.data || out.data == base.data) {
        throw std::invalid_argument("block_dynamic_conv: out must not alias an input");
    }
    detail::block_dynamic_conv_launch(x, coefficients, base, block, accumulate, out, stream);
}

} // namespace ninfer::ops
