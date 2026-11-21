// ninfer::ops - loop_message_blend wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/loop_message_blend.h"

#include "ops/launcher/loop_message_blend.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("loop_message_blend: " + message);
}

void require(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::uintptr_t align,
             const std::string& label) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != 1 ||
        t.ne[3] != 1) {
        fail(label + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || (reinterpret_cast<std::uintptr_t>(t.data) & (align - 1)) != 0) {
        fail(label + " must be contiguous and " + std::to_string(align) + "-byte aligned");
    }
}

bool overlap(const Tensor& a, const Tensor& b) {
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.data);
    return a0 < b0 + b.bytes() && b0 < a0 + a.bytes();
}

} // namespace

void loop_message_blend(std::span<const LoopMessageBlendStream> streams, float pair_eps,
                        float norm_eps, Tensor& sync, cudaStream_t stream) {
    constexpr std::int32_t R = 64;
    const std::size_t S      = streams.size();
    if (S < 1 || S > static_cast<std::size_t>(kLoopMessageBlendMaxStreams)) {
        fail("the stream count must be in [1,4]");
    }
    const std::int32_t D = streams[0].message.ne[0];
    const std::int32_t T = streams[0].message.ne[1];
    if (D < 384 || D > 2304 || D % 384 != 0) { fail("D must be a multiple of 384 in [384,2304]"); }
    if (T <= 0) { fail("T must be positive"); }
    for (std::size_t i = 0; i < S; ++i) {
        const LoopMessageBlendStream& s = streams[i];
        const std::string at            = " of stream " + std::to_string(i);
        require(s.dest, DType::FP32, D, T, 16, "dest" + at);
        require(s.message, DType::FP32, D, T, 16, "message" + at);
        require(s.down, DType::BF16, 2 * D, R, 16, "down" + at);
        require(s.gain, DType::BF16, R, D, 16, "gain" + at);
        require(s.forget, DType::BF16, R, D, 16, "forget" + at);
        require(s.norm_weight, DType::BF16, D, 1, 4, "norm_weight" + at);
        require(s.out, DType::BF16, D, T, 16, "out" + at);
    }
    // A message or out overlaps no other tensor of the call.
    for (std::size_t i = 0; i < S; ++i) {
        for (const Tensor* written : {&streams[i].message, &streams[i].out}) {
            for (std::size_t j = 0; j < S; ++j) {
                const LoopMessageBlendStream& o = streams[j];
                for (const Tensor* other :
                     {&o.dest, &o.message, &o.down, &o.gain, &o.forget, &o.norm_weight, &o.out}) {
                    if (other != written && overlap(*written, *other)) {
                        fail("message and out of stream " + std::to_string(i) +
                             " must not overlap another tensor of the call");
                    }
                }
            }
        }
    }
    if (!(pair_eps >= 0.0F) || !(norm_eps >= 0.0F)) { fail("eps values must be non-negative"); }
    require(sync, DType::I32, kLoopMessageBlendSyncInts, 1, 4, "sync");
    for (const LoopMessageBlendStream& s : streams) {
        for (const Tensor* other :
             {&s.dest, &s.message, &s.down, &s.gain, &s.forget, &s.norm_weight, &s.out}) {
            if (overlap(sync, *other)) { fail("sync must not overlap another tensor of the call"); }
        }
    }
    detail::loop_message_blend_launch(streams, pair_eps, norm_eps, sync, stream);
}

} // namespace ninfer::ops
