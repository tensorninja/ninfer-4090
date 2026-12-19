#include "ops/linear/bf16/bf16_dispatch.h"

#include "ops/linear/bf16/bf16_config.h"
#include "ops/linear/bf16/bf16_launch.h"
#include "ops/linear/bf16/bf16_projection.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    const bool spatial = (k == 1176 && n == 1536) || (k == 6144 && n == 4096) ||
                         (k == 4096 && n == 6656) || (k == 1200 && n == 1024) ||
                         (k == 1024 && (n == 1024 || n == 4096)) ||
                         (k == 4096 && (n == 1024 || n == 4096 || n == 2304)) ||
                         (k == 6656 && n == 1664); // Muse Glimmer DFlash-2 block convolutions
    const bool text =
        (n == 2304 && (k == 3072 || k == 9216)) ||
        (k == 2304 && (n == 32 || n == 1024 || n == 3072 || n == 9216 || n == 201024));
    if (t > 0 && (spatial || text)) { return bf16_direct_linear; }
    // The Qwen4 Vision tower (patch, QKV, output, fc1, fc2) and merger, one pass per image or video.
    const bool vision = (n == 1152 && (k == 1536 || k == 1152 || k == 4304)) ||
                        (k == 1152 && (n == 3456 || n == 4304)) ||
                        (k == 4608 && (n == 4608 || n == 2048));
    if (t > 0 && vision) { return launch_bf16_mma; }
    const bool supported_problem = (n == 14336 && k == 5120) || (n == 5120 && k == 6144);
    if (!supported_problem || t <= 0) {
        throw std::invalid_argument("bf16 linear: unsupported shape or T");
    }
    if (t == 1) { return launch_bf16_decode; }
    const std::int32_t small_t_end =
        n == 5120 ? kBf16SmallTMaxTokens : kBf16LinearSmallTDispatchEnd;
    if (t <= small_t_end) { return launch_bf16_small_t; }
    return launch_bf16_mma;
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
        return select_bf16_a16_launch(n, k, t);
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        break;
    }
    throw std::invalid_argument("bf16 linear: unsupported policy");
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    const Bf16Launch launch = select_bf16_launch(weight.n, weight.k, x.ne[1], policy);
    launch(x, weight, out, stream);
}

} // namespace ninfer::ops::detail
