#pragma once
#include "ninfer/targets/inkling2/model_view.h"
#include "core/layout.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/spatial_grid.h"
#include "ninfer/ops/vision_attention.h"
#include <limits>
#include <stdexcept>

namespace ninfer::targets::inkling2 {
namespace vision_detail {
inline int patch_count(int w, int h) {
    if (w <= 0 || h <= 0 || ((w | h) & 1) || int64_t(w) * h >= std::numeric_limits<int>::max())
        throw std::invalid_argument("vision: invalid native grid");
    return w * h;
}

struct Scratch {
    Tensor hidden, norm, q, k, v, wide;
};

template <class Allocator>
Scratch scratch(Allocator& a, int n) {
    auto alloc = [&](int width) { return a.alloc(DType::BF16, {width, n}); };
    return {alloc(1024), alloc(1024), alloc(1024), alloc(1024), alloc(1024), alloc(4096)};
}
} // namespace vision_detail

// Capacity for one image using a fresh 256-byte aligned arena, excludes input/output and weights.
inline size_t vision_workspace_bytes(int w, int h) {
    WorkspaceLayoutBuilder b;
    vision_detail::scratch(b, 1 + vision_detail::patch_count(w, h));
    return b.peak_bytes(256);
}

// patches: normalized BF16 [1200,W*H]; output: BF16 [2304,W*H/4]. Output rows replace only
// 200054 placeholders after text embedding normalization. No CLS or image-start embedding is
// emitted.
template <size_t Layers>
void encode_image(const VisionWeights<Layers>& weights, const Tensor& patches, int w, int h,
                  WorkspaceArena& arena, Tensor& output, cudaStream_t s) {
    const int p = vision_detail::patch_count(w, h), n = p + 1;
    auto scope                         = arena.scope();
    auto [hidden, norm, q, k, v, wide] = vision_detail::scratch(arena, n);
    auto patch_rows                    = hidden.slice(1, 1, p);
    ops::linear(patches, weights.patch_embedding, patch_rows, s);
    ops::raster_position_add(weights.position_embedding, weights.class_embedding,
                             weights.class_position, w, h, hidden, s);
    ops::layer_norm(hidden, weights.pre_norm_weight, weights.pre_norm_bias, 1e-5f, norm, s);
    std::swap(hidden, norm);
    auto qh = q.reshape({64, 16, n}), kh = k.reshape({64, 16, n}), vh = v.reshape({64, 16, n}),
         ah = norm.reshape({64, 16, n});
    for (const auto& l : weights.layers) {
        ops::layer_norm(hidden, l.norm1_weight, l.norm1_bias, 1e-5f, norm, s);
        ops::linear_bias(norm, l.query, l.query_bias, q, s);
        ops::linear_bias(norm, l.key, l.key_bias, k, s);
        ops::linear_bias(norm, l.value, l.value_bias, v, s);
        ops::raster_rope(qh, kh, w, h, s);
        ops::vision_attention(qh, kh, vh, n, ah, s);
        ops::linear_bias(norm, l.out, l.out_bias, q, s);
        ops::layer_scale_residual(q, l.scale1, hidden, s);
        ops::layer_norm(hidden, l.norm2_weight, l.norm2_bias, 1e-5f, norm, s);
        ops::linear_bias(norm, l.fc1, l.fc1_bias, wide, s);
        ops::gelu(wide, ops::GeluMode::Exact, s);
        ops::linear_bias(wide, l.fc2, l.fc2_bias, q, s);
        ops::layer_scale_residual(q, l.scale2, hidden, s);
    }
    auto merged = wide.slice(1, 0, p / 4);
    auto proj   = q.slice(1, 0, p).reshape({4096, p / 4});
    ops::raster_merge_2x2(hidden, w, h, merged, s);
    ops::linear(merged, weights.projection_in, proj, s);
    ops::gelu(proj, ops::GeluMode::Exact, s);
    ops::linear(proj, weights.projection_out, output, s);
}
} // namespace ninfer::targets::inkling2
