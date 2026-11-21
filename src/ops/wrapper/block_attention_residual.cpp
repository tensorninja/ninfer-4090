// ninfer::ops - block_attention_residual wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/block_attention_residual.h"

#include "ops/launcher/block_attention_residual.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("block_attention_residual: " + message);
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

void require_matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                    const char* label) {
    if (t.dtype != dtype || t.ne[0] != rows || t.ne[1] != cols || t.ne[2] != 1 || t.ne[3] != 1) {
        fail(std::string(label) + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || !aligned16(t.data)) {
        fail(std::string(label) + " must be contiguous and 16-byte aligned");
    }
}

} // namespace

void block_attention_residual(const Tensor& blocks, const Tensor& last, const Tensor& addend,
                              const Tensor& queries, std::span<const Tensor> norm_weights,
                              float eps, float norm_eps, Tensor& out, cudaStream_t stream) {
    if (last.data == nullptr || queries.data == nullptr || out.data == nullptr) {
        fail("last, queries and out must be non-null");
    }
    const std::int32_t D = last.ne[0];
    const std::int32_t T = last.ne[1];
    if (D <= 0 || D % 256 != 0 || D > 8192) { fail("D must be a positive multiple of 256 <= 8192"); }
    if (T <= 0) { fail("T must be positive"); }
    require_matrix(last, DType::BF16, D, T, "last");
    if (addend.data != nullptr) { require_matrix(addend, DType::BF16, D, T, "addend"); }
    const std::int32_t Q = queries.ne[1];
    if (Q < 1 || Q > 4) { fail("Q must be in [1,4]"); }
    require_matrix(queries, DType::FP32, D, Q, "queries");

    if (blocks.data != nullptr) {
        const std::int32_t n = blocks.ne[2];
        if (blocks.dtype != DType::BF16 || blocks.ne[0] != D || blocks.ne[1] != T || n < 1 ||
            n > 7 || blocks.ne[3] != 1) {
            fail("blocks must be BF16 [D,T,N] with 1 <= N <= 7 (absent for N = 0)");
        }
        const std::int64_t slab = static_cast<std::int64_t>(D) * T * 2;
        if (blocks.nb[0] != 2 || blocks.nb[1] != static_cast<std::int64_t>(D) * 2 ||
            (n > 1 && (blocks.nb[2] < slab || blocks.nb[2] % 16 != 0)) || !aligned16(blocks.data)) {
            fail("every block slab must be a contiguous [D,T] at a 16-byte aligned stride");
        }
    }

    const bool normed = !norm_weights.empty();
    if (normed && norm_weights.size() != static_cast<std::size_t>(Q)) {
        fail("norm_weights must be empty or hold one tensor per query");
    }
    for (const Tensor& w : norm_weights) { require_matrix(w, DType::BF16, D, 1, "norm_weight"); }
    const DType out_dtype = normed ? DType::BF16 : DType::FP32;
    const std::int64_t elt  = normed ? 2 : 4;
    const std::int64_t slab = static_cast<std::int64_t>(D) * T * elt;
    if (out.dtype != out_dtype || out.ne[0] != D || out.ne[1] != T || out.ne[2] != Q ||
        out.ne[3] != 1 || out.nb[0] != elt || out.nb[1] != static_cast<std::int64_t>(D) * elt ||
        (Q > 1 && (out.nb[2] < slab || out.nb[2] % 16 != 0)) || !aligned16(out.data)) {
        fail(std::string("out must be ") + (normed ? "BF16" : "FP32") +
             " [D,T,Q] of contiguous [D,T] slabs at a 16-byte aligned stride");
    }
    if (!(eps > 0.0F) || !(norm_eps >= 0.0F)) {
        fail("eps must be positive and norm_eps non-negative");
    }
    detail::block_attention_residual_launch(blocks, last, addend, queries, norm_weights, eps,
                                            norm_eps, out, stream);
}

} // namespace ninfer::ops
