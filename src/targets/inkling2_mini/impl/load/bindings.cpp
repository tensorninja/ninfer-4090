#include "targets/inkling2_mini/impl/load/bindings.h"

#include "artifact/typed_binding.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2_mini::detail {
namespace {

using artifact::NumericFormat;
using Shape = std::initializer_list<std::uint64_t>;

constexpr std::string_view kDSparkProbe = "dspark/norm/weight";
constexpr std::string_view kVisionProbe = "vision/proj_out/weight";

DType view_dtype(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return DType::BF16;
    case NumericFormat::FP32:
        return DType::FP32;
    case NumericFormat::E2M1:
    case NumericFormat::UE8M0:
        return DType::U8;
    case NumericFormat::E4M3FN:
        return DType::FP8_E4M3FN;
    default:
        throw std::logic_error("Inkling 2 Mini binds no tensor of this format");
    }
}

// A Tensor views the logical artifact shape reversed (fastest axis first) with unit axes removed;
// an E2M1 plane counts packed bytes, two codes per byte.
Tensor plane_view(void* data, NumericFormat format, Shape logical) {
    std::vector<std::int32_t> ne;
    for (auto it = logical.end(); it != logical.begin();) {
        --it;
        if (*it != 1) { ne.push_back(static_cast<std::int32_t>(*it)); }
    }
    if (ne.empty()) { ne.push_back(1); }
    if (format == NumericFormat::E2M1) { ne.front() /= 2; }
    const DType dtype = view_dtype(format);
    switch (ne.size()) {
    case 1:
        return Tensor(data, dtype, {ne[0]});
    case 2:
        return Tensor(data, dtype, {ne[0], ne[1]});
    case 3:
        return Tensor(data, dtype, {ne[0], ne[1], ne[2]});
    default:
        throw std::logic_error("Inkling 2 Mini binds no tensor of rank above three");
    }
}

// The schema below is walked twice in the same order: once against the Binder, which checks
// every name, format, layout and logical shape and records a handle, and once against the
// materialized artifact, which fills the view from those handles.
class BindSink {
public:
    BindSink(artifact::Binder& binder, artifact::TensorPlacement placement,
             std::vector<artifact::ObjectHandle>* handles)
        : binder_(binder), placement_(placement), handles_(handles) {}

    void tensor(Tensor&, std::string_view name, NumericFormat format, Shape shape) {
        record(artifact::bind_tensor(binder_, name, format, shape, placement_));
    }

    void weight(Weight&, std::string_view name, Shape shape) {
        record(artifact::bind_tensor(binder_, name, NumericFormat::BF16, shape, placement_));
    }

private:
    void record(artifact::ObjectHandle handle) {
        if (handles_ != nullptr) { handles_->push_back(handle); }
    }

    artifact::Binder& binder_;
    artifact::TensorPlacement placement_;
    std::vector<artifact::ObjectHandle>* handles_;
};

class MaterializeSink {
public:
    MaterializeSink(const artifact::MaterializedArtifact& materialized,
                    const std::vector<artifact::ObjectHandle>& handles)
        : materialized_(materialized), handles_(handles) {}

    void tensor(Tensor& slot, std::string_view, NumericFormat format, Shape shape) {
        slot = plane_view(materialized_.device_data(next()), format, shape);
    }

    void weight(Weight& slot, std::string_view, Shape shape) {
        const auto* dims = shape.begin();
        slot             = artifact::materialized_weight(materialized_, next(), NumericFormat::BF16,
                                                         static_cast<std::int32_t>(dims[0]),
                                                         static_cast<std::int32_t>(dims[1]));
    }

    void finish() const {
        if (cursor_ != handles_.size()) {
            throw std::logic_error("Inkling 2 Mini view does not consume its binding plan");
        }
    }

private:
    artifact::ObjectHandle next() {
        if (cursor_ >= handles_.size()) {
            throw std::logic_error("Inkling 2 Mini view exceeds its binding plan");
        }
        return handles_[cursor_++];
    }

    const artifact::MaterializedArtifact& materialized_;
    const std::vector<artifact::ObjectHandle>& handles_;
    std::size_t cursor_ = 0;
};

std::string text_layer(int layer, std::string_view suffix) {
    return "text/layers/" + std::to_string(layer) + "/" + std::string(suffix);
}

template <class Sink>
void walk_projection(Sink& sink, int layer, SlidingProjectionPayload& projection) {
    const auto name = [&](std::string_view suffix) { return text_layer(layer, suffix); };
    sink.weight(projection.query, name("attn/wq_du/weight"), {3072, 2304});
    sink.weight(projection.key, name("attn/wk_dv/weight"), {1024, 2304});
    sink.weight(projection.value, name("attn/wv_dv/weight"), {1024, 2304});
    sink.weight(projection.relative, name("attn/wr_du/weight"), {384, 2304});
    sink.weight(projection.gate, name("attn/gate_attn/weight"), {3072, 2304});
    sink.weight(projection.sink, name("attn/attn_sink_proj/weight"), {24, 2304});
    sink.weight(projection.output, name("attn/wo_ud/weight"), {2304, 3072});
}

template <class Sink>
void walk_geometry(Sink& sink, int layer, inkling2::AttentionGeometryWeights& geometry) {
    const auto name = [&](std::string_view suffix) { return text_layer(layer, suffix); };
    sink.tensor(geometry.query_clip_scale, name("attn/q_l2_clip/scale"), NumericFormat::BF16,
                {24, 128});
    sink.tensor(geometry.relative_clip_scale, name("attn/rel_l2_clip/scale"), NumericFormat::BF16,
                {24, 16});
    sink.tensor(geometry.relative_profile, name("attn/rel_logits_proj/proj"), NumericFormat::BF16,
                {16, 1024});
}

template <class Sink>
void walk_sublayers(Sink& sink, int layer, inkling2::SublayerWeights& sublayers) {
    const auto name = [&](std::string_view suffix) { return text_layer(layer, suffix); };
    sink.tensor(sublayers.attention_conv, name("attn_sconv/weight"), NumericFormat::BF16,
                {2304, 1, 4});
    sink.tensor(sublayers.mlp_norm, name("mlp_norm/weight"), NumericFormat::BF16, {2304});
    sink.tensor(sublayers.mlp_conv, name("mlp_sconv/weight"), NumericFormat::BF16, {2304, 1, 4});
}

template <class Sink>
void walk_expert_bank(Sink& sink, int layer, std::string_view projection, std::uint64_t k,
                      ExpertCodec codec, ExpertPlanes& planes) {
    const std::string prefix = text_layer(layer, "mlp/experts/") + std::string(projection);
    if (codec == ExpertCodec::Nvfp4) {
        sink.tensor(planes.codes, prefix + "_weight", NumericFormat::E2M1, {128, 2304, k});
        sink.tensor(planes.scales, prefix + "_weight_scale", NumericFormat::E4M3FN,
                    {128, 2304, k / 16});
        sink.tensor(planes.amax, prefix + "_weight_amax", NumericFormat::FP32, {128});
        sink.tensor(planes.denominator, prefix + "_weight_outer_scale_denominator",
                    NumericFormat::FP32, {1});
    } else {
        sink.tensor(planes.codes, prefix + "_weight", NumericFormat::E4M3FN, {128, 2304, k});
        sink.tensor(planes.scales, prefix + "_weight_scale", NumericFormat::UE8M0,
                    {128, 2304, k / 32});
    }
}

template <class Sink>
void walk_post_mixer(Sink& sink, int layer, PostMixerPayload& post_mixer) {
    post_mixer.codec = TextConfig::nvfp4_experts(layer) ? ExpertCodec::Nvfp4 : ExpertCodec::Mxfp8;
    sink.tensor(post_mixer.router_weight, text_layer(layer, "mlp/gate/weight"), NumericFormat::BF16,
                {128, 2304});
    sink.tensor(post_mixer.router_bias, text_layer(layer, "mlp/gate/bias"), NumericFormat::FP32,
                {128});
    walk_expert_bank(sink, layer, "w13", 2304, post_mixer.codec, post_mixer.gate_up);
    walk_expert_bank(sink, layer, "w2", 1152, post_mixer.codec, post_mixer.down);
}

template <class Sink>
void walk_controller(Sink& sink, int layer, LoopControllerPayload& controller) {
    static constexpr std::array<std::string_view, TextConfig::loop_streams> kStreams{"attn", "k",
                                                                                     "v", "mlp"};
    for (std::size_t stream = 0; stream < kStreams.size(); ++stream) {
        const std::string prefix =
            text_layer(layer, "controllers/") + std::string(kStreams[stream]) + "/";
        ControllerStream& target = controller.streams[stream];
        sink.tensor(target.down, prefix + "down_weight", NumericFormat::BF16, {64, 4608});
        sink.tensor(target.forget, prefix + "forget_weight", NumericFormat::BF16, {2304, 64});
        sink.tensor(target.gain, prefix + "gain_weight", NumericFormat::BF16, {2304, 64});
    }
}

template <class Sink>
void walk_text(Sink& sink, RuntimeModelView& view) {
    sink.tensor(view.embedding, "text/embed/weight", NumericFormat::BF16, {201024, 2304});
    sink.tensor(view.embedding_norm, "text/embed_norm/weight", NumericFormat::BF16, {2304});

    for (int layer = 0; layer < TextConfig::layers; ++layer) {
        const auto name = [&](std::string_view suffix) { return text_layer(layer, suffix); };
        if (TextConfig::is_global(layer)) {
            auto& target =
                view.global.at(static_cast<std::size_t>(TextConfig::global_index(layer)));
            sink.tensor(target.query_input_norm, name("q_input_norm/weight"), NumericFormat::BF16,
                        {2304});
            sink.tensor(target.key_input_norm, name("k_input_norm/weight"), NumericFormat::BF16,
                        {2304});
            sink.tensor(target.value_input_norm, name("v_input_norm/weight"), NumericFormat::BF16,
                        {2304});
            walk_projection(sink, layer, target.projection.common);
            sink.weight(target.projection.key_taps, name("attn/k_sconv/weight_proj"), {32, 2304});
            sink.weight(target.projection.value_taps, name("attn/v_sconv/weight_proj"), {32, 2304});
            walk_geometry(sink, layer, target.geometry);
            sink.tensor(target.key_conv_static_taps, name("attn/k_sconv/static_w"),
                        NumericFormat::BF16, {4, 1024});
            sink.tensor(target.value_conv_static_taps, name("attn/v_sconv/static_w"),
                        NumericFormat::BF16, {4, 1024});
            walk_sublayers(sink, layer, target.sublayers);
            walk_post_mixer(sink, layer, target.post_mixer);
        } else {
            auto& target =
                view.sliding.at(static_cast<std::size_t>(TextConfig::sliding_index(layer)));
            sink.tensor(target.attention_norm, name("attn_norm/weight"), NumericFormat::BF16,
                        {2304});
            walk_projection(sink, layer, target.projection);
            walk_geometry(sink, layer, target.geometry);
            sink.tensor(target.key_conv, name("attn/k_sconv/weight"), NumericFormat::BF16,
                        {1024, 1, 4});
            sink.tensor(target.value_conv, name("attn/v_sconv/weight"), NumericFormat::BF16,
                        {1024, 1, 4});
            walk_sublayers(sink, layer, target.sublayers);
            walk_post_mixer(sink, layer, target.post_mixer);
        }
    }
    for (int layer = TextConfig::core_begin; layer < TextConfig::core_end; ++layer) {
        walk_controller(
            sink, layer,
            view.controllers.at(static_cast<std::size_t>(layer - TextConfig::core_begin)));
    }

    for (std::size_t index = 0; index < view.queries.attention.size(); ++index) {
        const std::string name = "text/attn_res/attn_queries/" + std::to_string(index);
        if (TextConfig::is_global(static_cast<int>(index) + 1)) {
            sink.tensor(view.queries.attention[index], name, NumericFormat::FP32, {3, 2304});
        } else {
            sink.tensor(view.queries.attention[index], name, NumericFormat::FP32, {2304});
        }
    }
    for (std::size_t index = 0; index < view.queries.mlp.size(); ++index) {
        sink.tensor(view.queries.mlp[index], "text/attn_res/mlp_queries/" + std::to_string(index),
                    NumericFormat::FP32, {2304});
    }
    sink.tensor(view.queries.output, "text/attn_res/output_query", NumericFormat::FP32, {2304});
    sink.tensor(view.queries.cross_pass, "text/middle_cycle_cross_pass_queries",
                NumericFormat::FP32, {24, 2304});
    sink.tensor(view.queries.cross_pass_kv, "text/middle_cycle_cross_pass_kv_queries",
                NumericFormat::FP32, {24, 2304});

    sink.tensor(view.final_norm, "text/norm/weight", NumericFormat::BF16, {2304});
    sink.weight(view.unembed, "text/unembed/weight", {201024, 2304});
}

template <class Sink>
void walk_dspark(Sink& sink, RuntimeModelView::DSpark& dspark) {
    sink.tensor(dspark.fuse, "dspark/fuse_weight", NumericFormat::BF16, {4, 4});
    sink.tensor(dspark.mask_embed, "dspark/mask_embed", NumericFormat::BF16, {2304});
    sink.tensor(dspark.norm, "dspark/norm/weight", NumericFormat::BF16, {2304});
    for (std::size_t layer = 0; layer < dspark.layers.size(); ++layer) {
        const std::string prefix             = "dspark/layers/" + std::to_string(layer) + "/";
        inkling2::DSparkLayerWeights& target = dspark.layers[layer];
        sink.tensor(target.input_norm, prefix + "input_layernorm/weight", NumericFormat::BF16,
                    {2304});
        sink.tensor(target.context_norm, prefix + "dflare_norm/weight", NumericFormat::BF16,
                    {2304});
        sink.tensor(target.post_attention_norm, prefix + "post_attention_layernorm/weight",
                    NumericFormat::BF16, {2304});
        sink.tensor(target.query_norm, prefix + "self_attn/q_norm/weight", NumericFormat::BF16,
                    {128});
        sink.tensor(target.key_norm, prefix + "self_attn/k_norm/weight", NumericFormat::BF16,
                    {128});
        sink.tensor(target.context_key_norm, prefix + "self_attn/k_norm_ctx/weight",
                    NumericFormat::BF16, {128});
        sink.weight(target.query, prefix + "self_attn/q_proj/weight", {3072, 2304});
        sink.weight(target.key, prefix + "self_attn/k_proj/weight", {1024, 2304});
        sink.weight(target.value, prefix + "self_attn/v_proj/weight", {1024, 2304});
        sink.weight(target.context_key, prefix + "self_attn/k_proj_ctx/weight", {1024, 2304});
        sink.weight(target.context_value, prefix + "self_attn/v_proj_ctx/weight", {1024, 2304});
        sink.weight(target.output, prefix + "self_attn/o_proj/weight", {2304, 3072});
        sink.weight(target.gate, prefix + "mlp/gate_proj/weight", {9216, 2304});
        sink.weight(target.up, prefix + "mlp/up_proj/weight", {9216, 2304});
        sink.weight(target.down, prefix + "mlp/down_proj/weight", {2304, 9216});
    }
    sink.tensor(dspark.markov_norm, "dspark/markov_head/dflare_norm/weight", NumericFormat::BF16,
                {2304});
    sink.weight(dspark.markov_embedding, "dspark/markov_head/markov_w1/weight", {201024, 256});
    sink.weight(dspark.rnn_projection, "dspark/markov_head/rnn_proj/weight", {768, 5120});
    sink.tensor(dspark.rnn_bias, "dspark/markov_head/rnn_proj/bias", NumericFormat::BF16, {768});
    sink.weight(dspark.hidden_out, "dspark/markov_head/hidden_out/weight", {2304, 256});
    sink.tensor(dspark.hidden_out_bias, "dspark/markov_head/hidden_out/bias", NumericFormat::BF16,
                {2304});
}

template <class Sink>
void walk_vision(Sink& sink, RuntimeModelView::Vision& vision) {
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

// An optional region is all or nothing: a probe object decides presence, and the walk then
// requires every other object of the region. A present region the startup features disable is
// validated and never uploaded.
template <class Region, class Walk>
bool bind_region(artifact::Binder& binder, std::string_view probe, bool enabled,
                 std::string_view region, std::vector<artifact::ObjectHandle>& handles, Walk walk) {
    const bool present = binder.has_object(probe);
    if (enabled && !present) {
        throw artifact::ArtifactError(std::string(region) +
                                      " was requested but this artifact has no " +
                                      std::string(region) + " region");
    }
    if (present) {
        auto scratch = std::make_unique<Region>();
        BindSink sink(binder,
                      enabled ? artifact::TensorPlacement::Device
                              : artifact::TensorPlacement::ValidateOnly,
                      enabled ? &handles : nullptr);
        walk(sink, *scratch);
    }
    return present;
}

} // namespace

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, inkling2::StartupFeatures features) {
    ArtifactLoadPlan load_plan;
    BindingPlan& out = load_plan.bindings;
    out.frontend     = inkling2::bind_frontend_resources(binder);
    out.features     = features;

    {
        auto scratch = std::make_unique<RuntimeModelView>();
        BindSink sink(binder, artifact::TensorPlacement::Device, &out.device_objects);
        walk_text(sink, *scratch);
    }
    out.artifact_has_dspark = bind_region<RuntimeModelView::DSpark>(
        binder, kDSparkProbe, features.dspark, "DSpark", out.device_objects,
        [](BindSink& sink, RuntimeModelView::DSpark& region) { walk_dspark(sink, region); });
    out.artifact_has_vision = bind_region<RuntimeModelView::Vision>(
        binder, kVisionProbe, features.vision, "Vision", out.device_objects,
        [](BindSink& sink, RuntimeModelView::Vision& region) { walk_vision(sink, region); });

    load_plan.materialization = binder.finish();
    return load_plan;
}

LoadedModelData::LoadedModelData(const BindingPlan& plan,
                                 artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)) {
    frontend  = inkling2::take_frontend_resources(backing, plan.frontend);
    tokenizer = std::make_shared<const inkling2::frontend_internal::Tokenizer>(
        inkling2::frontend_internal::TokenizerResources{
            .tokenizer_json         = frontend.tokenizer_json,
            .tokenizer_config_json  = frontend.tokenizer_config_json,
            .generation_config_json = frontend.generation_config_json,
        });
    if (tokenizer->vocab_size() != static_cast<std::size_t>(TextConfig::token_domain)) {
        throw artifact::ArtifactError(
            "Inkling 2 Mini tokenizer has " + std::to_string(tokenizer->vocab_size()) +
            " tokens; the model's token domain is " + std::to_string(TextConfig::token_domain));
    }
    if (std::ranges::find(tokenizer->eos_token_ids(), TextConfig::eos_token) ==
        tokenizer->eos_token_ids().end()) {
        throw artifact::ArtifactError("Inkling 2 Mini generation config does not stop at token " +
                                      std::to_string(TextConfig::eos_token));
    }
    runtime.weights_arena = &backing.device_arena();
    runtime.features      = plan.features;
    artifact_has_dspark   = plan.artifact_has_dspark;
    artifact_has_vision   = plan.artifact_has_vision;
    device_objects        = plan.device_objects.size();

    MaterializeSink sink(backing, plan.device_objects);
    walk_text(sink, runtime);
    if (plan.features.dspark) { walk_dspark(sink, runtime.dspark.emplace()); }
    if (plan.features.vision) { walk_vision(sink, runtime.vision.emplace()); }
    sink.finish();
}

} // namespace ninfer::targets::inkling2_mini::detail
