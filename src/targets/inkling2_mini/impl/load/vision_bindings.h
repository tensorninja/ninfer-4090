#pragma once
#include "artifact/reader.h"
#include "ninfer/targets/inkling2/model_view.h"

namespace ninfer::targets::inkling2_mini::detail {
template <class Sink, size_t Layers>
void walk_vision(Sink& sink, inkling2::VisionWeights<Layers>& vision) {
    using artifact::NumericFormat;
    const std::string embeddings = "vision/backbone/embeddings/";
    sink.tensor(vision.class_embedding, embeddings + "class_embedding", NumericFormat::BF16,
                {1024});
    sink.tensor(vision.class_position, embeddings + "cls_position_embedding", NumericFormat::BF16,
                {1024});
    sink.weight(vision.patch_embedding, embeddings + "patch_embedding/weight", {1024, 1200});
    sink.tensor(vision.position_embedding, embeddings + "position_embedding", NumericFormat::BF16,
                {1024, 1024});
    sink.tensor(vision.pre_norm_weight, "vision/backbone/ln_pre/weight", NumericFormat::BF16,
                {1024});
    sink.tensor(vision.pre_norm_bias, "vision/backbone/ln_pre/bias", NumericFormat::BF16, {1024});
    for (std::size_t layer = 0; layer < vision.layers.size(); ++layer) {
        const std::string prefix = "vision/backbone/layers/" + std::to_string(layer) + "/";
        inkling2::VisionLayerWeights& target = vision.layers[layer];
        const auto vector = [&](Tensor& slot, std::string_view suffix, std::uint64_t extent) {
            sink.tensor(slot, prefix + std::string(suffix), NumericFormat::BF16, {extent});
        };
        vector(target.norm1_weight, "ln_1/weight", 1024);
        vector(target.norm1_bias, "ln_1/bias", 1024);
        vector(target.norm2_weight, "ln_2/weight", 1024);
        vector(target.norm2_bias, "ln_2/bias", 1024);
        vector(target.scale1, "ls_1/gamma", 1024);
        vector(target.scale2, "ls_2/gamma", 1024);
        sink.weight(target.query, prefix + "self_attn/q_proj/weight", {1024, 1024});
        vector(target.query_bias, "self_attn/q_proj/bias", 1024);
        sink.weight(target.key, prefix + "self_attn/k_proj/weight", {1024, 1024});
        vector(target.key_bias, "self_attn/k_proj/bias", 1024);
        sink.weight(target.value, prefix + "self_attn/v_proj/weight", {1024, 1024});
        vector(target.value_bias, "self_attn/v_proj/bias", 1024);
        sink.weight(target.out, prefix + "self_attn/out_proj/weight", {1024, 1024});
        vector(target.out_bias, "self_attn/out_proj/bias", 1024);
        sink.weight(target.fc1, prefix + "mlp/c_fc/weight", {4096, 1024});
        vector(target.fc1_bias, "mlp/c_fc/bias", 4096);
        sink.weight(target.fc2, prefix + "mlp/c_proj/weight", {1024, 4096});
        vector(target.fc2_bias, "mlp/c_proj/bias", 1024);
    }
    sink.weight(vision.projection_in, "vision/proj_in/weight", {4096, 4096});
    sink.weight(vision.projection_out, "vision/proj_out/weight", {2304, 4096});
}

} // namespace ninfer::targets::inkling2_mini::detail
