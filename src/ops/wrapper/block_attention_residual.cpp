// ninfer::ops - block_attention_residual wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/block_attention_residual.h"

#include "ops/launcher/block_attention_residual.h"

#include <array>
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
                    const std::string& label) {
    if (t.dtype != dtype || t.ne[0] != rows || t.ne[1] != cols || t.ne[2] != 1 || t.ne[3] != 1) {
        fail(label + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || !aligned16(t.data)) {
        fail(label + " must be contiguous and 16-byte aligned");
    }
}

// Whether the byte ranges spanned by two strided tensors intersect.
bool overlap(const Tensor& a, const Tensor& b) {
    const auto extent = [](const Tensor& t) {
        std::int64_t span = static_cast<std::int64_t>(dtype_size(t.dtype));
        for (int i = 0; i < 4; ++i) { span += static_cast<std::int64_t>(t.ne[i] - 1) * t.nb[i]; }
        return span;
    };
    const auto a0 = reinterpret_cast<std::intptr_t>(a.data);
    const auto b0 = reinterpret_cast<std::intptr_t>(b.data);
    return a0 < b0 + extent(b) && b0 < a0 + extent(a);
}

void validate_read(const BlockAttentionResidualRead& r, std::int32_t D, std::int32_t T,
                   const std::string& label) {
    if (r.last.data == nullptr || r.queries.data == nullptr || r.out.data == nullptr) {
        fail(label + "last, queries and out must be non-null");
    }
    require_matrix(r.last, DType::BF16, D, T, label + "last");
    if (r.addend.data != nullptr) { require_matrix(r.addend, DType::BF16, D, T, label + "addend"); }
    const std::int32_t Q = r.queries.ne[1];
    if (Q < 1 || Q > 4) { fail(label + "Q must be in [1,4]"); }
    require_matrix(r.queries, DType::FP32, D, Q, label + "queries");

    if (r.blocks.data != nullptr) {
        const std::int32_t n = r.blocks.ne[2];
        if (r.blocks.dtype != DType::BF16 || r.blocks.ne[0] != D || r.blocks.ne[1] != T || n < 1 ||
            n > 7 || r.blocks.ne[3] != 1) {
            fail(label + "blocks must be BF16 [D,T,N] with 1 <= N <= 7 (absent for N = 0)");
        }
        const std::int64_t slab = static_cast<std::int64_t>(D) * T * 2;
        if (r.blocks.nb[0] != 2 || r.blocks.nb[1] != static_cast<std::int64_t>(D) * 2 ||
            (n > 1 && (r.blocks.nb[2] < slab || r.blocks.nb[2] % 16 != 0)) ||
            !aligned16(r.blocks.data)) {
            fail(label + "every block slab must be a contiguous [D,T] at a 16-byte aligned stride");
        }
    }

    const bool normed = !r.norm_weights.empty();
    if (normed && r.norm_weights.size() != static_cast<std::size_t>(Q)) {
        fail(label + "norm_weights must be empty or hold one tensor per query");
    }
    for (const Tensor& w : r.norm_weights) {
        require_matrix(w, DType::BF16, D, 1, label + "norm_weight");
    }
    const DType out_dtype   = normed ? DType::BF16 : DType::FP32;
    const std::int64_t elt  = normed ? 2 : 4;
    const std::int64_t slab = static_cast<std::int64_t>(D) * T * elt;
    const Tensor& out       = r.out;
    if (out.dtype != out_dtype || out.ne[0] != D || out.ne[1] != T || out.ne[2] != Q ||
        out.ne[3] != 1 || out.nb[0] != elt || out.nb[1] != static_cast<std::int64_t>(D) * elt ||
        (Q > 1 && (out.nb[2] < slab || out.nb[2] % 16 != 0)) || !aligned16(out.data)) {
        fail(label + "out must be " + (normed ? "BF16" : "FP32") +
             " [D,T,Q] of contiguous [D,T] slabs at a 16-byte aligned stride");
    }
}

} // namespace

void block_attention_residual(std::span<const BlockAttentionResidualRead> reads, float eps,
                              float norm_eps, cudaStream_t stream) {
    if (reads.empty() || reads.size() > static_cast<std::size_t>(kBlockAttentionResidualMaxReads)) {
        fail("a call holds 1 to " + std::to_string(kBlockAttentionResidualMaxReads) + " reads");
    }
    if (reads[0].last.data == nullptr) { fail("last must be non-null"); }
    const std::int32_t D = reads[0].last.ne[0];
    const std::int32_t T = reads[0].last.ne[1];
    if (D <= 0 || D % 256 != 0 || D > 8192) {
        fail("D must be a positive multiple of 256 <= 8192");
    }
    if (T <= 0) { fail("T must be positive"); }
    for (std::size_t i = 0; i < reads.size(); ++i) {
        validate_read(reads[i], D, T,
                      reads.size() == 1 ? std::string() : "read " + std::to_string(i) + ": ");
    }
    // An out overlaps no input of the call and no other read's out.
    for (std::size_t i = 0; i < reads.size(); ++i) {
        for (std::size_t j = 0; j < reads.size(); ++j) {
            const std::array<const Tensor*, 4> others{&reads[j].blocks, &reads[j].last,
                                                      &reads[j].addend, &reads[j].queries};
            for (const Tensor* other : others) {
                if (other->data != nullptr && overlap(reads[i].out, *other)) {
                    fail("an out must not overlap an input of the call");
                }
            }
            for (const Tensor& w : reads[j].norm_weights) {
                if (overlap(reads[i].out, w)) {
                    fail("an out must not overlap an input of the call");
                }
            }
            if (i != j && overlap(reads[i].out, reads[j].out)) {
                fail("the outs of the call must not overlap");
            }
        }
    }
    if (!(eps > 0.0F) || !(norm_eps >= 0.0F)) {
        fail("eps must be positive and norm_eps non-negative");
    }
    detail::block_attention_residual_launch(reads, eps, norm_eps, stream);
}

void block_attention_residual(const Tensor& blocks, const Tensor& last, const Tensor& addend,
                              const Tensor& queries, std::span<const Tensor> norm_weights,
                              float eps, float norm_eps, Tensor& out, cudaStream_t stream) {
    const std::array<BlockAttentionResidualRead, 1> read{BlockAttentionResidualRead{
        .blocks       = blocks,
        .last         = last,
        .addend       = addend,
        .queries      = queries,
        .norm_weights = norm_weights,
        .out          = out,
    }};
    block_attention_residual(read, eps, norm_eps, stream);
}

} // namespace ninfer::ops
