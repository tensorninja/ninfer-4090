// ninfer::ops - short_conv wrappers: public api validation and launcher dispatch.
#include "ninfer/ops/short_conv.h"

#include "ops/launcher/short_conv.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kMaxRows    = 8;
constexpr std::int32_t kMaxColumns = 16;

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("short_conv: " + message);
}

bool aligned(const void* p, std::uintptr_t bytes) {
    return (reinterpret_cast<std::uintptr_t>(p) & (bytes - 1)) == 0;
}

// x-like operand: BF16 [rows, tokens] (flattened [rows,W,B] in the snapshot forms) whose token
// columns are a strided view with dense higher dimensions.
void require_columns(const Tensor& t, std::int32_t rows, std::int32_t cols, std::int32_t batch,
                     std::uintptr_t align, const char* label) {
    if (t.data == nullptr || t.dtype != DType::BF16) {
        fail(std::string(label) + " must be non-null BF16");
    }
    if (t.ne[0] != rows || t.ne[1] != cols || t.ne[2] != batch || t.ne[3] != 1) {
        fail(std::string(label) + " has the wrong shape");
    }
    if (t.nb[0] != 2 || t.nb[1] < static_cast<std::int64_t>(rows) * 2 || t.nb[1] % align != 0 ||
        !aligned(t.data, align) || (batch > 1 && t.nb[2] != t.nb[1] * cols)) {
        fail(std::string(label) + " column layout is unsupported");
    }
}

void require_dense(const Tensor& t, DType dtype, std::int32_t a, std::int32_t b, std::int32_t c,
                   const char* label) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != a || t.ne[1] != b || t.ne[2] != c ||
        t.ne[3] != 1 || !t.is_contiguous() || !aligned(t.data, 4)) {
        fail(std::string(label) + " must be a contiguous, 4-byte aligned tensor of the right shape");
    }
}

// Checkpoint-native [C,1,4] static taps: ne = [4,C], the 4 taps of one channel contiguous.
void require_static_weight(const Tensor& weight, std::int32_t C) {
    require_dense(weight, DType::BF16, 4, C, 1, "weight");
    if (!aligned(weight.data, 8)) { fail("weight must be 8-byte aligned"); }
}

void require_epilogue(const Tensor& residual, const Tensor& addend, std::int32_t C,
                      std::int32_t cols, std::int32_t batch) {
    if (residual.data != nullptr && addend.data == nullptr) { fail("residual requires addend"); }
    if (addend.data != nullptr) { require_dense(addend, DType::BF16, C, cols, batch, "addend"); }
    if (residual.data != nullptr) {
        require_dense(residual, DType::BF16, C, cols, batch, "residual");
    }
}

std::int32_t require_dynamic(const Tensor& x, const Tensor& taps, const Tensor& static_taps,
                             std::int32_t cols, std::int32_t batch) {
    const std::int32_t C = x.ne[0];
    if (taps.ne[0] <= 0 || taps.ne[0] % 4 != 0) { fail("taps must have 4H rows"); }
    const std::int32_t H = taps.ne[0] / 4;
    if (C % H != 0 || (C / H) % 2 != 0) { fail("head size C/H must be an even integer"); }
    require_columns(taps, 4 * H, cols, batch, 8, "taps");
    require_dense(static_taps, DType::BF16, C, 4, 1, "static_taps");
    return C / H;
}

void require_sequence(const Tensor& x, const Tensor& state_in, const Tensor& state_out,
                      const Tensor& out) {
    const std::int32_t C = x.ne[0];
    if (C <= 0 || C % 2 != 0) { fail("C must be positive and even"); }
    if (x.ne[1] <= 0) { fail("T must be positive"); }
    require_columns(x, C, x.ne[1], 1, 4, "x");
    require_dense(state_in, DType::BF16, C, 3, 1, "state_in");
    require_dense(state_out, DType::BF16, C, 3, 1, "state_out");
    require_dense(out, DType::BF16, C, x.ne[1], 1, "out");
}

void require_snapshot(const Tensor& x, const Tensor& states, const Tensor& valid_columns,
                      const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                      const Tensor& out) {
    const std::int32_t C = x.ne[0];
    const std::int32_t W = x.ne[1];
    const std::int32_t B = x.ne[2];
    if (C <= 0 || C % 2 != 0) { fail("C must be positive and even"); }
    if (W < 1 || W > kMaxColumns || B < 1 || B > kMaxRows) {
        fail("snapshot requires 1 <= W <= 16 and 1 <= B <= 8");
    }
    require_columns(x, C, W, B, 4, "x");
    if (states.data == nullptr || states.dtype != DType::BF16 || states.ne[0] != C ||
        states.ne[1] != 3 || states.ne[2] < 1 || states.ne[3] != 1 || !states.is_contiguous() ||
        !aligned(states.data, 4)) {
        fail("states must be contiguous BF16 [C,3,Slots]");
    }
    if (valid_columns.data != nullptr) {
        require_dense(valid_columns, DType::I32, B, 1, 1, "valid_columns");
    }
    require_dense(initial_state_slots, DType::I32, B, 1, 1, "initial_state_slots");
    require_dense(snapshot_base_slots, DType::I32, B, 1, 1, "snapshot_base_slots");
    require_dense(out, DType::BF16, C, W, B, "out");
}

} // namespace

void short_conv(const Tensor& x, const Tensor& weight, const Tensor& state_in, Tensor& state_out,
                const Tensor& residual, const Tensor& addend, Tensor& out, cudaStream_t stream) {
    require_sequence(x, state_in, state_out, out);
    require_static_weight(weight, x.ne[0]);
    require_epilogue(residual, addend, x.ne[0], x.ne[1], 1);
    const detail::ShortConvLaunch launch{&x,         &weight,   nullptr, 0,       &residual,
                                         &addend,    &out,      x.ne[1], 1,       &state_in,
                                         &state_out, nullptr,   nullptr, nullptr, nullptr};
    detail::short_conv_sequence_launch(launch, false, stream);
}

void short_conv_snapshot(const Tensor& x, const Tensor& weight, Tensor& states,
                         const Tensor& valid_columns, const Tensor& initial_state_slots,
                         const Tensor& snapshot_base_slots, const Tensor& residual,
                         const Tensor& addend, Tensor& out, cudaStream_t stream) {
    require_snapshot(x, states, valid_columns, initial_state_slots, snapshot_base_slots, out);
    require_static_weight(weight, x.ne[0]);
    require_epilogue(residual, addend, x.ne[0], x.ne[1], x.ne[2]);
    const detail::ShortConvLaunch launch{&x,       &weight,         nullptr,
                                         0,        &residual,       &addend,
                                         &out,     x.ne[1],         x.ne[2],
                                         nullptr,  nullptr,         &states,
                                         &valid_columns, &initial_state_slots, &snapshot_base_slots};
    detail::short_conv_snapshot_launch(launch, false, stream);
}

void dynamic_short_conv(const Tensor& x, const Tensor& taps, const Tensor& static_taps,
                        const Tensor& state_in, Tensor& state_out, Tensor& out,
                        cudaStream_t stream) {
    require_sequence(x, state_in, state_out, out);
    const std::int32_t head_dim = require_dynamic(x, taps, static_taps, x.ne[1], 1);
    const detail::ShortConvLaunch launch{&x,      &static_taps, &taps,   head_dim, nullptr,
                                         nullptr, &out,         x.ne[1], 1,        &state_in,
                                         &state_out, nullptr,   nullptr, nullptr,  nullptr};
    detail::short_conv_sequence_launch(launch, true, stream);
}

void dynamic_short_conv_snapshot(const Tensor& x, const Tensor& taps, const Tensor& static_taps,
                                 Tensor& states, const Tensor& valid_columns,
                                 const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, Tensor& out,
                                 cudaStream_t stream) {
    require_snapshot(x, states, valid_columns, initial_state_slots, snapshot_base_slots, out);
    const std::int32_t head_dim = require_dynamic(x, taps, static_taps, x.ne[1], x.ne[2]);
    const detail::ShortConvLaunch launch{&x,       &static_taps,    &taps,
                                         head_dim, nullptr,         nullptr,
                                         &out,     x.ne[1],         x.ne[2],
                                         nullptr,  nullptr,         &states,
                                         &valid_columns, &initial_state_slots, &snapshot_base_slots};
    detail::short_conv_snapshot_launch(launch, true, stream);
}

} // namespace ninfer::ops
