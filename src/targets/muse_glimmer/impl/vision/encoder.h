#pragma once

#include "core/device.h"
#include "core/layout.h"
#include "media/muse_glimmer/preprocess.h"
#include "ninfer/ops/affine_linear.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/vision_attention.h"
#include "ninfer/ops/vision_pos_embed.h"
#include "ninfer/ops/vision_window.h"
#include "targets/muse_glimmer/impl/vision/control.h"

#include <stdexcept>

namespace ninfer::targets::muse_glimmer {

template <class Variant>
class VisionEncoder {
    using Config                   = typename Variant::VisionConfig;
    using Model                    = typename Variant::ModelView;
    static constexpr int width     = Config::width;
    static constexpr int hidden    = Variant::TextConfig::hidden;
    static constexpr int ffn_chunk = 4096;

public:
    using Weights                 = typename Model::Vision;
    using Item                    = media::muse_glimmer::Item;
    static constexpr int max_rows = Config::max_image_tokens;

    // Resident weights are *model.vision. For staged weights, call once per lease,
    // then keep the returned views and destination alive through the last encode.
    static Weights upload(const Model& model, DeviceSpan dst, cudaStream_t stream) {
        if (!model.pinned_vision || dst.bytes < model.pinned_vision->size()) {
            throw std::invalid_argument("missing or undersized Vision weight lease");
        }
        auto weights = model.bind_vision(dst);
        CUDA_CHECK(cudaMemcpyAsync(dst.data, model.pinned_vision->data(),
                                   model.pinned_vision->size(), cudaMemcpyHostToDevice, stream));
        return weights;
    }

    // Scratch only. Features survive its scope and may be retained across Text chunks.
    static std::size_t workspace_bytes(int rows = max_rows) {
        if (rows <= 0 || rows > max_rows) {
            throw std::invalid_argument("invalid Vision row envelope");
        }
        WorkspaceLayoutBuilder layout;
        const int patches = 4 * rows;
        // Every partial window is at least 2 by 2 patches.
        (void)state(layout, patches, rows);
        {
            auto scope = layout.scope();
            (void)stem(layout, patches);
        }
        {
            auto scope = layout.scope();
            (void)attention(layout, patches);
            (void)layout.alloc_bytes(
                ops::vision_attention_workspace_capacity_bytes(1, patches, 1, rows));
        }
        {
            auto scope = layout.scope();
            (void)ffn(layout, std::min(patches, ffn_chunk));
        }
        {
            auto scope = layout.scope();
            (void)layout.alloc(DType::BF16, {Config::adapter_input, rows});
        }
        return layout.peak_bytes();
    }

    // Select consecutive complete groups of a single item. Output columns are
    // [group, merged_y, merged_x], starting at group first, with no gaps.
    static void encode(const Weights& weights, const Item& item, int first, int groups,
                       WorkspaceArena& workspace, Tensor& features, cudaStream_t stream) {
        const int area = item.height * item.width;
        if (first < 0 || groups <= 0 || first > int(item.groups.size()) - groups || area <= 0 ||
            ((item.height | item.width) & 1) || groups > max_rows * 4 / area ||
            item.patches.size() != item.groups.size() * area * Config::patch_input) {
            throw std::invalid_argument("invalid Vision temporal group span");
        }
        const int patches = groups * area, rows = patches / 4;
        if (features.dtype != DType::BF16 || !features.data || !features.is_contiguous() ||
            features.ne[0] != hidden || features.ne[1] != rows ||
            features.numel() != hidden * rows) {
            throw std::invalid_argument("invalid Vision feature matrix");
        }
        const vision::Control control(item.height, item.width, groups, Config::position_grid);
        auto lifetime = workspace.scope();
        auto [x, positions, shuffle, cu] =
            state(workspace, patches, static_cast<int>(control.cu.size()) - 1);
        auto copy = [stream](const Tensor& tensor, const void* source) {
            CUDA_CHECK(cudaMemcpyAsync(tensor.data, source, tensor.bytes(), cudaMemcpyHostToDevice,
                                       stream));
        };
        copy(positions, control.positions.data());
        copy(shuffle, control.shuffle.data());
        if (!control.uniform) { copy(cu, control.cu.data()); }
        // The output plane is not live until projection. Use it for normalized BF16
        // activations so a FP32 residual can span all 100 adds without extra scratch.
        static_assert(4 * width <= hidden);
        Tensor h(features.data, DType::BF16, {width, patches});
        constexpr float eps = Config::norm_epsilon;
        {
            auto scope                                      = workspace.scope();
            auto [rgb, order, indices, taps, input, stem_x] = stem(workspace, patches);
            copy(order, control.order.data());
            copy(indices, control.indices.data());
            copy(taps, control.weights.data());
            copy(rgb, item.patches.data() + std::size_t(first) * area * Config::patch_input);
            ops::vision_window_gather(rgb, order, input, stream);
            ops::linear(input, weights.patch_embedding, stem_x, stream);
            ops::vision_pos_embed_add(weights.position_embedding, indices, taps, stem_x, stream);
            ops::layer_norm(stem_x, weights.pre_norm_weight, weights.pre_norm_bias, eps, h, stream);
            const auto& first_layer = weights.layers.front();
            ops::residual_layer_norm(x, h, true, first_layer.norm1_weight, first_layer.norm1_bias,
                                     eps, h, stream);
        }
        for (int i = 0; i < Config::layers; ++i) {
            const auto& layer = weights.layers[i];
            {
                auto scope     = workspace.scope();
                auto [q, k, v] = attention(workspace, patches);
                ops::group32_linear_bias(h, layer.query, layer.query_bias, q, stream);
                ops::group32_linear_bias(h, layer.key, layer.key_bias, k, stream);
                ops::group32_linear_bias(h, layer.value, layer.value_bias, v, stream);
                auto heads = [patches](const Tensor& t) {
                    return t.reshape({Config::head_dim, Config::heads, patches});
                };
                auto qh = heads(q), kh = heads(k), vh = heads(v), out = heads(h);
                ops::rope(positions, Config::head_dim, Config::rope_theta, qh, kh, stream);
                const bool full = std::ranges::binary_search(Config::full_layers, i);
                if (full || control.uniform) {
                    ops::vision_attention(qh, kh, vh, full ? area : control.uniform, out, stream);
                } else {
                    ops::vision_attention(qh, kh, vh, cu, workspace, out, stream);
                }
                ops::group32_linear_bias(h, layer.output, layer.output_bias, q, stream);
                ops::residual_layer_norm(x, q, false, layer.norm2_weight, layer.norm2_bias, eps, h,
                                         stream);
            }
            for (int start = 0; start < patches; start += ffn_chunk) {
                const int n       = std::min(ffn_chunk, patches - start);
                auto scope        = workspace.scope();
                auto [delta, mlp] = ffn(workspace, n);
                Tensor residual(static_cast<float*>(x.data) + start * width, DType::FP32,
                                {width, n});
                Tensor normed(static_cast<std::uint16_t*>(h.data) + start * width, DType::BF16,
                              {width, n});
                ops::group32_linear_bias(normed, layer.fc1, layer.fc1_bias, mlp, stream);
                ops::gelu(mlp, ops::GeluMode::Exact, stream);
                ops::group32_linear_bias(mlp, layer.fc2, layer.fc2_bias, delta, stream);
                // The next layer's first pre-norm, or the tower post-norm on the final add.
                const bool last = i + 1 == Config::layers;
                const auto& gain =
                    last ? weights.post_norm_weight : weights.layers[i + 1].norm1_weight;
                const auto& bias = last ? weights.post_norm_bias : weights.layers[i + 1].norm1_bias;
                ops::residual_layer_norm(residual, delta, false, gain, bias, eps, normed, stream);
            }
        }
        auto merged = workspace.alloc(DType::BF16, {Config::adapter_input, rows});
        ops::vision_window_shuffle(h, shuffle, merged, stream);
        // The residual is dead; its two BF16-sized halves hold the adapter intermediates.
        static_assert(Config::adapter_width <= Config::adapter_input);
        Tensor a(x.data, DType::BF16, {Config::adapter_width, rows});
        Tensor b(static_cast<std::uint16_t*>(x.data) + Config::adapter_width * rows, DType::BF16,
                 {Config::adapter_width, rows});
        ops::linear(merged, weights.adapter_fc1, a, stream);
        ops::gelu(a, ops::GeluMode::Exact, stream);
        ops::linear(a, weights.adapter_fc2, b, stream);
        ops::gelu(b, ops::GeluMode::Exact, stream);
        ops::linear(b, weights.projection, features, stream);
        ops::rmsnorm(features, eps, features, stream);
    }

private:
    struct State {
        Tensor x, positions, shuffle, cu;
    };

    struct Stem {
        Tensor rgb, order, indices, taps, input, x;
    };

    struct Attention {
        Tensor q, k, v;
    };

    struct Ffn {
        Tensor delta, mlp;
    };

    static State state(auto& a, int p, int segments) {
        return {a.alloc(DType::FP32, {width, p}), a.alloc(DType::I32, {p, 2}),
                a.alloc(DType::I32, {4, p / 4}), a.alloc(DType::I32, {segments + 1})};
    }

    static Stem stem(auto& a, int p) {
        return {a.alloc(DType::U8, {Config::patch_input, p}),
                a.alloc(DType::I32, {p}),
                a.alloc(DType::I32, {4, p}),
                a.alloc(DType::FP32, {4, p}),
                a.alloc(DType::BF16, {Config::patch_input, p}),
                a.alloc(DType::BF16, {width, p})};
    }

    static Attention attention(auto& a, int p) {
        return {a.alloc(DType::BF16, {width, p}), a.alloc(DType::BF16, {width, p}),
                a.alloc(DType::BF16, {width, p})};
    }

    static Ffn ffn(auto& a, int p) {
        return {a.alloc(DType::BF16, {width, p}), a.alloc(DType::BF16, {Config::mlp, p})};
    }
};
} // namespace ninfer::targets::muse_glimmer
