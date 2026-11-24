#pragma once

// Implements: include/ninfer/ops/short_conv.h
// Match: even C, BF16x2 channel pairs, 4-byte aligned x columns, 8-byte aligned tap columns and
// static weights.
// Every thread owns one channel pair and walks a run of consecutive tokens with the width-3
// window in registers, so each input is read once. The arithmetic of one output depends only on
// its window, weights and taps, never on the run partition, so every form and extent produce the
// same bits for the same token.

#include "ops/common/memory.cuh"
#include "ops/common/segment_table.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kShortConvRun     = 16; // tokens per thread in the sequence forms
inline constexpr int kShortConvThreads = 128;

inline constexpr int kShortConvMaxStreams = 2;

// Per-stream operands; a snapshot launch convolves up to kShortConvMaxStreams streams (grid z).
struct ShortConvStreamArgs {
    const __nv_bfloat16* x;
    std::int64_t x_stride;         // elements between token columns
    const __nv_bfloat16* weight;   // static [4,C] channel-major taps; dynamic [C,4] lag-major
    const __nv_bfloat16* taps;     // dynamic: [4H, tokens]
    std::int64_t taps_stride;      // elements between token columns
    const __nv_bfloat16* residual; // nullable, contiguous [C, tokens]
    const __nv_bfloat16* addend;   // nullable, contiguous [C, tokens]
    __nv_bfloat16* out;            // contiguous [C, tokens]
    __nv_bfloat16* states;         // snapshot forms
};

struct ShortConvArgs {
    ShortConvStreamArgs stream[kShortConvMaxStreams];
    std::int32_t head_dim;
    std::int32_t C;
    std::int32_t T; // tokens per sequence (sequence) or W (snapshot)
    // Sequence forms (stream 0 only).
    const __nv_bfloat16* state_in;
    __nv_bfloat16* state_out;
    bool write_state;
    // Snapshot forms.
    const std::int32_t* valid_columns; // nullable
    const std::int32_t* initial_slots;
    const std::int32_t* base_slots;
    // Segmented forms: (c_s,T_s) pairs; stream states hold the read-only [C,3] window.
    const std::int32_t* segments;
    std::int32_t segment_count;
};

__device__ __forceinline__ float2 sconv_load2(const __nv_bfloat16* p) {
    return __bfloat1622float2(load_vec<__nv_bfloat162>(p));
}

__device__ __forceinline__ void sconv_store2(__nv_bfloat16* p, float a, float b) {
    store_vec(p, __floats2bfloat162_rn(a, b));
}

__device__ __forceinline__ void sconv_store_raw2(__nv_bfloat16* p, __nv_bfloat162 v) { store_vec(p, v); }

struct SconvPairWeights {
    float2 w[4];
};

// Static: checkpoint-native channel-major taps, weight[4c+j] (j = 0 oldest), one 8-byte load per
// channel. Dynamic: lag-major static taps, static_taps[l*C+c] (l = 0 current).
template <bool Dynamic>
__device__ __forceinline__ SconvPairWeights sconv_weights(const ShortConvStreamArgs& a,
                                                          std::int64_t C, int c) {
    SconvPairWeights w;
    if constexpr (Dynamic) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { w.w[j] = sconv_load2(a.weight + j * C + c); }
    } else {
        const uint2 lo = load_vec<uint2>(a.weight + static_cast<std::int64_t>(c) * 4);
        const uint2 hi = load_vec<uint2>(a.weight + static_cast<std::int64_t>(c + 1) * 4);
        const float2 lo01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.x));
        const float2 lo23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.y));
        const float2 hi01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.x));
        const float2 hi23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.y));
        w.w[0] = make_float2(lo01.x, hi01.x);
        w.w[1] = make_float2(lo01.y, hi01.y);
        w.w[2] = make_float2(lo23.x, hi23.x);
        w.w[3] = make_float2(lo23.y, hi23.y);
    }
    return w;
}

// One output of the channel pair. u0,u1,u2 are the window (oldest first), xv the current input.
template <bool Dynamic>
__device__ __forceinline__ float2 sconv_output(const ShortConvStreamArgs& a, int head_dim,
                                               const SconvPairWeights& w, int c, std::int64_t token,
                                               float2 u0, float2 u1, float2 u2, float2 xv) {
    if constexpr (Dynamic) {
        const uint2 raw  = load_vec<uint2>(a.taps + token * a.taps_stride + 4 * (c / head_dim));
        const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        // w.w[l] holds static_taps[c..c+1, l]; l is the backward distance.
        const float t0x = w.w[0].x + d01.x, t0y = w.w[0].y + d01.x;
        const float t1x = w.w[1].x + d01.y, t1y = w.w[1].y + d01.y;
        const float t2x = w.w[2].x + d23.x, t2y = w.w[2].y + d23.x;
        const float t3x = w.w[3].x + d23.y, t3y = w.w[3].y + d23.y;
        float ax = t0x * xv.x;
        float ay = t0y * xv.y;
        ax       = fmaf(t1x, u2.x, ax);
        ay       = fmaf(t1y, u2.y, ay);
        ax       = fmaf(t2x, u1.x, ax);
        ay       = fmaf(t2y, u1.y, ay);
        ax       = fmaf(t3x, u0.x, ax);
        ay       = fmaf(t3y, u0.y, ay);
        constexpr float kInvScale = 1.0F / 3.0F;
        return make_float2((ax + xv.x) * kInvScale, (ay + xv.y) * kInvScale);
    } else {
        float ax = w.w[0].x * u0.x;
        float ay = w.w[0].y * u0.y;
        ax       = fmaf(w.w[1].x, u1.x, ax);
        ay       = fmaf(w.w[1].y, u1.y, ay);
        ax       = fmaf(w.w[2].x, u2.x, ax);
        ay       = fmaf(w.w[2].y, u2.y, ay);
        ax       = fmaf(w.w[3].x, xv.x, ax);
        ay       = fmaf(w.w[3].y, xv.y, ay);
        constexpr float kInvScale = 0.44721359549995793928F; // 1/sqrt(5)
        return make_float2((ax + xv.x) * kInvScale, (ay + xv.y) * kInvScale);
    }
}

// Writes one output column of the pair: plain BF16 y, or the residual update of BF16(y).
template <bool Epilogue>
__device__ __forceinline__ void sconv_write(const ShortConvStreamArgs& a, std::int64_t index,
                                            float2 y) {
    if constexpr (Epilogue) {
        const float2 yb  = __bfloat1622float2(__floats2bfloat162_rn(y.x, y.y));
        float2 acc       = sconv_load2(a.addend + index);
        if (a.residual != nullptr) {
            const float2 r = sconv_load2(a.residual + index);
            acc.x          = r.x + acc.x;
            acc.y          = r.y + acc.y;
        }
        sconv_store2(a.out + index, acc.x + yb.x, acc.y + yb.y);
    } else {
        sconv_store2(a.out + index, y.x, y.y);
    }
}

template <bool Dynamic, bool Epilogue>
__global__
__launch_bounds__(kShortConvThreads) void short_conv_sequence_kernel(ShortConvArgs args) {
    const int c = 2 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= args.C) { return; }
    const ShortConvStreamArgs& a = args.stream[0];
    const std::int32_t t0        = static_cast<std::int32_t>(blockIdx.y) * kShortConvRun;
    const std::int32_t t1        = min(t0 + kShortConvRun, args.T);
    const std::int64_t C         = args.C;

    float2 u[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const std::int32_t src = t0 - 3 + j;
        u[j]                   = src >= 0 ? sconv_load2(a.x + src * a.x_stride + c)
                                          : sconv_load2(args.state_in + (3 + src) * C + c);
    }
    const SconvPairWeights w = sconv_weights<Dynamic>(a, C, c);
    for (std::int32_t t = t0; t < t1; ++t) {
        const float2 xv = sconv_load2(a.x + t * a.x_stride + c);
        const float2 y  = sconv_output<Dynamic>(a, args.head_dim, w, c, t, u[0], u[1], u[2], xv);
        sconv_write<Epilogue>(a, t * C + c, y);
        u[0] = u[1];
        u[1] = u[2];
        u[2] = xv;
    }
    if (args.write_state) {
        // Single-run launch: this thread read its whole old window before writing it.
#pragma unroll
        for (int j = 0; j < 3; ++j) { sconv_store2(args.state_out + j * C + c, u[j].x, u[j].y); }
    }
}

// Multi-run launches (T > run, hence T >= 3) take the new state entirely from x.
__global__ __launch_bounds__(kShortConvThreads) void short_conv_state_kernel(ShortConvArgs args) {
    const int c = 2 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= args.C) { return; }
    const ShortConvStreamArgs& a = args.stream[0];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const std::int64_t src = args.T - 3 + j;
        sconv_store_raw2(args.state_out + j * static_cast<std::int64_t>(args.C) + c,
                         load_vec<__nv_bfloat162>(a.x + src * a.x_stride + c));
    }
}

// Grid (channel-pair blocks, rows, streams).
template <bool Dynamic, bool Epilogue>
__global__ __launch_bounds__(kShortConvThreads) void short_conv_snapshot_kernel(
    const __grid_constant__ ShortConvArgs args) {
    const int c = 2 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= args.C) { return; }
    const ShortConvStreamArgs& a = args.stream[blockIdx.z];
    const int b                  = static_cast<int>(blockIdx.y);
    const std::int32_t W         = args.T;
    const std::int32_t valid     = args.valid_columns != nullptr ? args.valid_columns[b] : W;
    const std::int64_t C         = args.C;
    const std::int64_t slot      = 3 * C;

    const __nv_bfloat16* init = a.states + static_cast<std::int64_t>(args.initial_slots[b]) * slot;
    float2 u[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) { u[j] = sconv_load2(init + j * C + c); }
    const SconvPairWeights w = sconv_weights<Dynamic>(a, C, c);
    __nv_bfloat16* base      = a.states + static_cast<std::int64_t>(args.base_slots[b]) * slot;
    for (std::int32_t col = 0; col < W; ++col) {
        const std::int64_t token = static_cast<std::int64_t>(b) * W + col;
        if (col >= valid) {
            store_vec(a.out + token * C + c, __floats2bfloat162_rn(0.0F, 0.0F));
            continue;
        }
        const float2 xv = sconv_load2(a.x + token * a.x_stride + c);
        const float2 y = sconv_output<Dynamic>(a, args.head_dim, w, c, token, u[0], u[1], u[2], xv);
        sconv_write<Epilogue>(a, token * C + c, y);
        u[0]                = u[1];
        u[1]                = u[2];
        u[2]                = xv;
        __nv_bfloat16* snap = base + col * slot;
#pragma unroll
        for (int j = 0; j < 3; ++j) { sconv_store2(snap + j * C + c, u[j].x, u[j].y); }
    }
}

// Grid (channel-pair blocks, token runs, streams). A run crossing into the next segment restarts
// the window from the committed state, so every output sees only its own segment.
template <bool Dynamic, bool Epilogue>
__global__ __launch_bounds__(kShortConvThreads) void short_conv_segmented_kernel(
    const __grid_constant__ ShortConvArgs args) {
    const int c = 2 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= args.C) { return; }
    const ShortConvStreamArgs& a = args.stream[blockIdx.z];
    const std::int32_t t0        = static_cast<std::int32_t>(blockIdx.y) * kShortConvRun;
    const std::int32_t t1        = min(t0 + kShortConvRun, args.T);
    const std::int64_t C         = args.C;
    std::int32_t s               = segment_containing(args.segments, args.segment_count, t0);
    std::int32_t begin           = __ldg(args.segments + 2 * s);
    std::int32_t end             = begin + __ldg(args.segments + 2 * s + 1);

    float2 u[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const std::int32_t src = t0 - 3 + j;
        u[j]                   = src >= begin ? sconv_load2(a.x + src * a.x_stride + c)
                                              : sconv_load2(a.states + (3 + src - begin) * C + c);
    }
    const SconvPairWeights w = sconv_weights<Dynamic>(a, C, c);
    for (std::int32_t t = t0; t < t1; ++t) {
        if (t == end) {
            ++s;
            end += __ldg(args.segments + 2 * s + 1);
#pragma unroll
            for (int j = 0; j < 3; ++j) { u[j] = sconv_load2(a.states + j * C + c); }
        }
        const float2 xv = sconv_load2(a.x + t * a.x_stride + c);
        const float2 y  = sconv_output<Dynamic>(a, args.head_dim, w, c, t, u[0], u[1], u[2], xv);
        sconv_write<Epilogue>(a, t * C + c, y);
        u[0] = u[1];
        u[1] = u[2];
        u[2] = xv;
    }
}

} // namespace ninfer::ops
