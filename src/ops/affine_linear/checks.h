#pragma once

#include "ninfer/ops/affine_linear.h"

#include <stdexcept>

namespace ninfer::ops::affine {

inline void require(bool valid, const char* message) {
    if (!valid) { throw std::invalid_argument(message); }
}

inline void matrix(const Tensor& x, DType dtype, int k, int t, int align = 16) {
    require(x.data && x.dtype == dtype && k > 0 && t > 0 && x.ne[0] == k && x.ne[1] == t &&
                x.ne[2] == 1 && x.ne[3] == 1 && x.is_contiguous() &&
                reinterpret_cast<uintptr_t>(x.data) % align == 0,
            "affine linear: invalid tensor shape, type, stride or alignment");
}

inline void token(const TokenInt8& x, int k, int t) {
    require(k == 4096 || k == 6656 || k == 19968, "token INT8: unsupported input width");
    matrix(x.codes, DType::I8, k, t);
    matrix(x.scales, DType::FP16, t, 1, 2);
    matrix(x.sums, DType::I32, t, k / 256, 4);
}

inline void check_weight(const Weight& w, int k, QType type, QuantLayout layout) {
    const int group = type == QType::Q4G256_F16SO ? 256 : 32;
    require(w.qtype == type && w.layout == layout && w.n > 0 && w.k == k && w.group == group &&
                w.scale_dtype == DType::FP16 && w.qdata && w.scales &&
                reinterpret_cast<uintptr_t>(w.qdata) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(w.scales) % (type == QType::W8G32_F16S ? 8 : 4) == 0,
            "affine linear: incompatible weight format, layout, shape or alignment");
}

} // namespace ninfer::ops::affine
