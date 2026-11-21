// ninfer::ops - loop_message_blend wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/loop_message_blend.h"

#include "ops/launcher/loop_message_blend.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("loop_message_blend: " + message);
}

void require(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2,
             const char* label) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 ||
        t.ne[2] != n2 || t.ne[3] != 1) {
        fail(std::string(label) + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || (reinterpret_cast<std::uintptr_t>(t.data) & 15U) != 0) {
        fail(std::string(label) + " must be contiguous and 16-byte aligned");
    }
}

} // namespace

void loop_message_blend(const Tensor& dest, Tensor& message, const Tensor& down,
                        const Tensor& gain, const Tensor& forget, const Tensor& norm_weight,
                        float pair_eps, float norm_eps, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t R = 64;
    const std::int32_t D     = message.ne[0];
    const std::int32_t T     = message.ne[1];
    const std::int32_t S     = message.ne[2];
    if (D < 384 || D > 2304 || D % 384 != 0) { fail("D must be a multiple of 384 in [384,2304]"); }
    if (T <= 0) { fail("T must be positive"); }
    if (S < 1 || S > 4) { fail("S must be in [1,4]"); }
    require(message, DType::FP32, D, T, S, "message");
    require(dest, DType::FP32, D, T, dest.ne[2] == 1 ? 1 : S, "dest");
    require(down, DType::BF16, 2 * D, R, S, "down");
    require(gain, DType::BF16, R, D, S, "gain");
    require(forget, DType::BF16, R, D, S, "forget");
    if (norm_weight.data == nullptr || norm_weight.dtype != DType::BF16 ||
        norm_weight.ne[0] != D || (norm_weight.ne[1] != 1 && norm_weight.ne[1] != S) ||
        norm_weight.ne[2] != 1 || norm_weight.ne[3] != 1 || !norm_weight.is_contiguous() ||
        (reinterpret_cast<std::uintptr_t>(norm_weight.data) & 3U) != 0) {
        fail("norm_weight must be contiguous BF16 [D,1] or [D,S]");
    }
    require(out, DType::BF16, D, T, S, "out");
    if (!(pair_eps >= 0.0F) || !(norm_eps >= 0.0F)) { fail("eps values must be non-negative"); }
    detail::loop_message_blend_launch(dest, message, down, gain, forget, norm_weight, pair_eps,
                                      norm_eps, out, stream);
}

} // namespace ninfer::ops
