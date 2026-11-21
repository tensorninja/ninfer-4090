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

// Whether the byte ranges spanned by two strided tensors intersect.
bool overlap(const Tensor& a, const Tensor& b) {
    if (a.data == nullptr || b.data == nullptr) { return false; }
    const auto extent = [](const Tensor& t) {
        std::int64_t span = static_cast<std::int64_t>(dtype_size(t.dtype));
        for (int i = 0; i < 4; ++i) { span += static_cast<std::int64_t>(t.ne[i] - 1) * t.nb[i]; }
        return span;
    };
    const auto a0 = reinterpret_cast<std::intptr_t>(a.data);
    const auto b0 = reinterpret_cast<std::intptr_t>(b.data);
    return a0 < b0 + extent(b) && b0 < a0 + extent(a);
}

// Segmented stream: x [C,N] columns, out [C,N], one read-only [C,3] window.
void require_segmented(const Tensor& x, const Tensor& states, const Tensor& segments,
                       const Tensor& out) {
    const std::int32_t C = x.ne[0];
    const std::int32_t N = x.ne[1];
    if (C <= 0 || C % 2 != 0) { fail("C must be positive and even"); }
    if (N < 1) { fail("N must be positive"); }
    require_columns(x, C, N, 1, 4, "x");
    require_dense(states, DType::BF16, C, 3, 1, "states");
    const std::int32_t S = segments.ne[1];
    if (S < 1 || S > N) { fail("segments must hold 1 to N segments"); }
    require_dense(segments, DType::I32, 2, S, 1, "segments");
    require_dense(out, DType::BF16, C, N, 1, "out");
}

// Validates the streams of a snapshot or segmented call and returns the dynamic head size (0 when
// static). Segmented calls pass `segments` and no slot metadata.
std::int32_t require_snapshot_streams(std::span<const ShortConvSnapshotStream> streams,
                                      const Tensor& valid_columns,
                                      const Tensor& initial_state_slots,
                                      const Tensor& snapshot_base_slots, bool dynamic,
                                      const Tensor& segments = Tensor()) {
    if (streams.empty() ||
        streams.size() > static_cast<std::size_t>(kShortConvSnapshotMaxStreams)) {
        fail("a snapshot call holds 1 to " + std::to_string(kShortConvSnapshotMaxStreams) +
             " streams");
    }
    const Tensor& x0    = streams[0].x;
    std::int32_t head   = 0;
    const bool epilogue = streams[0].addend.data != nullptr;
    for (const ShortConvSnapshotStream& s : streams) {
        if (s.x.ne[0] != x0.ne[0] || s.x.ne[1] != x0.ne[1] || s.x.ne[2] != x0.ne[2]) {
            fail("the streams of a snapshot call must share C, W and B");
        }
        if (segments.data != nullptr) {
            require_segmented(s.x, s.states, segments, s.out);
        } else {
            require_snapshot(s.x, s.states, valid_columns, initial_state_slots, snapshot_base_slots,
                             s.out);
        }
        if (dynamic) {
            if (s.residual.data != nullptr || s.addend.data != nullptr) {
                fail("the dynamic convolution has no residual epilogue");
            }
            const std::int32_t h = require_dynamic(s.x, s.taps, s.weight, s.x.ne[1], s.x.ne[2]);
            if (head != 0 && h != head) { fail("the streams must share the head size"); }
            head = h;
        } else {
            if (s.taps.data != nullptr) { fail("the static convolution takes no taps"); }
            require_static_weight(s.weight, s.x.ne[0]);
            require_epilogue(s.residual, s.addend, s.x.ne[0], s.x.ne[1], s.x.ne[2]);
            if ((s.addend.data != nullptr) != epilogue) {
                fail("either every stream or none has an addend");
            }
        }
    }
    // Written tensors of one stream overlap nothing of another stream.
    for (std::size_t i = 0; i < streams.size(); ++i) {
        for (std::size_t j = 0; j < streams.size(); ++j) {
            if (i == j) { continue; }
            const ShortConvSnapshotStream& o = streams[j];
            for (const Tensor* written : {&streams[i].out, &streams[i].states}) {
                for (const Tensor* other :
                     {&o.x, &o.weight, &o.taps, &o.states, &o.residual, &o.addend, &o.out}) {
                    if (overlap(*written, *other)) {
                        fail("an out or states of one stream overlaps another stream");
                    }
                }
            }
        }
    }
    return head;
}

} // namespace

void short_conv(const Tensor& x, const Tensor& weight, const Tensor& state_in, Tensor& state_out,
                const Tensor& residual, const Tensor& addend, Tensor& out, cudaStream_t stream) {
    require_sequence(x, state_in, state_out, out);
    require_static_weight(weight, x.ne[0]);
    require_epilogue(residual, addend, x.ne[0], x.ne[1], 1);
    const Tensor none;
    const detail::ShortConvLaunch launch{.x         = &x,
                                         .weight    = &weight,
                                         .taps      = &none,
                                         .head_dim  = 0,
                                         .residual  = &residual,
                                         .addend    = &addend,
                                         .out       = &out,
                                         .state_in  = &state_in,
                                         .state_out = &state_out};
    detail::short_conv_sequence_launch(launch, false, stream);
}

void short_conv_snapshot(std::span<const ShortConvSnapshotStream> streams,
                         const Tensor& valid_columns, const Tensor& initial_state_slots,
                         const Tensor& snapshot_base_slots, cudaStream_t stream) {
    require_snapshot_streams(streams, valid_columns, initial_state_slots, snapshot_base_slots,
                             false);
    detail::short_conv_snapshot_launch(streams, 0, valid_columns, initial_state_slots,
                                       snapshot_base_slots, false, stream);
}

void dynamic_short_conv(const Tensor& x, const Tensor& taps, const Tensor& static_taps,
                        const Tensor& state_in, Tensor& state_out, Tensor& out,
                        cudaStream_t stream) {
    require_sequence(x, state_in, state_out, out);
    const std::int32_t head_dim = require_dynamic(x, taps, static_taps, x.ne[1], 1);
    const Tensor none;
    const detail::ShortConvLaunch launch{.x         = &x,
                                         .weight    = &static_taps,
                                         .taps      = &taps,
                                         .head_dim  = head_dim,
                                         .residual  = &none,
                                         .addend    = &none,
                                         .out       = &out,
                                         .state_in  = &state_in,
                                         .state_out = &state_out};
    detail::short_conv_sequence_launch(launch, true, stream);
}

void dynamic_short_conv_snapshot(std::span<const ShortConvSnapshotStream> streams,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, cudaStream_t stream) {
    const std::int32_t head_dim = require_snapshot_streams(
        streams, valid_columns, initial_state_slots, snapshot_base_slots, true);
    detail::short_conv_snapshot_launch(streams, head_dim, valid_columns, initial_state_slots,
                                       snapshot_base_slots, true, stream);
}

void short_conv_segmented(std::span<const ShortConvSnapshotStream> streams, const Tensor& segments,
                          cudaStream_t stream) {
    if (segments.data == nullptr) { fail("segments must be non-null"); }
    require_snapshot_streams(streams, Tensor(), Tensor(), Tensor(), false, segments);
    detail::short_conv_segmented_launch(streams, 0, segments, false, stream);
}

void dynamic_short_conv_segmented(std::span<const ShortConvSnapshotStream> streams,
                                  const Tensor& segments, cudaStream_t stream) {
    if (segments.data == nullptr) { fail("segments must be non-null"); }
    const std::int32_t head_dim =
        require_snapshot_streams(streams, Tensor(), Tensor(), Tensor(), true, segments);
    detail::short_conv_segmented_launch(streams, head_dim, segments, true, stream);
}

} // namespace ninfer::ops
