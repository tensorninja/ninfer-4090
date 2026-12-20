#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"

#include "artifact/typed_binding.h"
#include "runtime/lora/bank.h" // complete Bank for ~LoadedModelData

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {
namespace {

using artifact::NumericFormat;
using artifact::StorageLayout;
using artifact::TensorPlacement;
using Shape = std::initializer_list<std::uint64_t>;

constexpr auto kQ4   = NumericFormat::Q4G256_F16SO;
constexpr auto kQ4V  = NumericFormat::Q4G32_F16SM;
constexpr auto kW8   = NumericFormat::W8G32_F16S;
constexpr auto kBF16 = NumericFormat::BF16;

constexpr std::uint64_t kHidden       = TextConfig::hidden;
constexpr std::uint64_t kIntermediate = TextConfig::intermediate;
constexpr std::uint64_t kVocabulary   = TextConfig::vocab_rows;
constexpr std::uint64_t kWidth        = VisionConfig::width;

// A BF16 Tensor views the logical artifact shape reversed (fastest axis first).
Tensor bf16_view(void* data, Shape logical) {
    std::vector<std::int32_t> ne;
    for (auto it = logical.end(); it != logical.begin();) {
        --it;
        ne.push_back(static_cast<std::int32_t>(*it));
    }
    switch (ne.size()) {
    case 1:
        return Tensor(data, DType::BF16, {ne[0]});
    case 2:
        return Tensor(data, DType::BF16, {ne[0], ne[1]});
    case 3:
        return Tensor(data, DType::BF16, {ne[0], ne[1], ne[2]});
    default:
        throw std::logic_error("Muse Glimmer binds no BF16 tensor of rank above three");
    }
}

// The schema below is walked twice in the same order: once against the Binder, which checks
// every name, format, layout and logical shape and records a handle, and once against the
// materialized artifact, which fills the view from those handles.
class BindSink {
public:
    BindSink(artifact::Binder& binder, TensorPlacement placement,
             std::vector<artifact::ObjectHandle>* handles)
        : binder_(binder), placement_(placement), handles_(handles) {}

    void tensor(Tensor&, std::string_view name, Shape shape) {
        record(artifact::bind_tensor(binder_, name, kBF16, shape, placement_));
    }

    void weight(Weight&, std::string_view name, NumericFormat format, Shape shape) {
        record(artifact::bind_tensor(binder_, name, format, shape, placement_));
    }

private:
    void record(artifact::ObjectHandle handle) {
        if (handles_ != nullptr) { handles_->push_back(handle); }
    }

    artifact::Binder& binder_;
    TensorPlacement placement_;
    std::vector<artifact::ObjectHandle>* handles_;
};

class MaterializeSink {
public:
    MaterializeSink(const artifact::MaterializedArtifact& materialized,
                    const std::vector<artifact::ObjectHandle>& handles)
        : materialized_(materialized), handles_(handles) {}

    void tensor(Tensor& slot, std::string_view, Shape shape) {
        slot = bf16_view(materialized_.device_data(next()), shape);
    }

    void weight(Weight& slot, std::string_view, NumericFormat format, Shape shape) {
        const auto* dims = shape.begin();
        slot             = artifact::materialized_weight(materialized_, next(), format,
                                                         static_cast<std::int32_t>(dims[0]),
                                                         static_cast<std::int32_t>(dims[1]));
    }

    void finish() const {
        if (cursor_ != handles_.size()) {
            throw std::logic_error("Muse Glimmer view does not consume its binding plan");
        }
    }

private:
    artifact::ObjectHandle next() {
        if (cursor_ >= handles_.size()) {
            throw std::logic_error("Muse Glimmer view exceeds its binding plan");
        }
        return handles_[cursor_++];
    }

    const artifact::MaterializedArtifact& materialized_;
    const std::vector<artifact::ObjectHandle>& handles_;
    std::size_t cursor_ = 0;
};

std::string layer_name(std::string_view region, int layer, std::string_view suffix) {
    return std::string(region) + "/layers/" + std::to_string(layer) + "/" + std::string(suffix);
}

template <class Sink>
void walk_text(Sink& sink, RuntimeModelView& view) {
    for (int layer = 0; layer < TextConfig::layers; ++layer) {
        const auto name = [&](std::string_view suffix) {
            return layer_name("text", layer, suffix);
        };
        auto& target =
            TextConfig::is_global(layer)
                ? view.global.at(static_cast<std::size_t>(TextConfig::global_index(layer)))
                : view.sliding.at(static_cast<std::size_t>(TextConfig::sliding_index(layer)));
        constexpr std::uint64_t q  = TextConfig::query_size;
        constexpr std::uint64_t kv = TextConfig::kv_size;
        sink.tensor(target.input_norm, name("input_norm"), {kHidden});
        sink.weight(target.attention.query, name("attention/query"), kQ4, {q, kHidden});
        sink.weight(target.attention.key, name("attention/key"), kQ4, {kv, kHidden});
        sink.weight(target.attention.value, name("attention/value"), kQ4, {kv, kHidden});
        sink.weight(target.attention.gate, name("attention/gate"), kQ4, {q, kHidden});
        sink.weight(target.attention.output, name("attention/output"), kQ4, {kHidden, q});
        sink.tensor(target.post_attention_norm, name("post_attention_norm"), {kHidden});
        sink.tensor(target.pre_feedforward_norm, name("pre_feedforward_norm"), {kHidden});
        sink.weight(target.feed_forward.gate, name("mlp/gate"), kQ4, {kIntermediate, kHidden});
        sink.weight(target.feed_forward.up, name("mlp/up"), kQ4, {kIntermediate, kHidden});
        sink.weight(target.feed_forward.down, name("mlp/down"), kQ4, {kHidden, kIntermediate});
        sink.tensor(target.post_feedforward_norm, name("post_feedforward_norm"), {kHidden});
    }
    sink.tensor(view.final_norm, "text/final_norm", {kHidden});
    sink.weight(view.output_head, "text/output_head", kQ4, {kVocabulary, kHidden});
}

template <class Sink>
void walk_assistant(Sink& sink, RuntimeModelView::Assistant& assistant) {
    using A                      = AssistantConfig;
    constexpr std::uint64_t q    = A::query_size;
    constexpr std::uint64_t kv   = A::kv_size;
    constexpr std::uint64_t conv = A::conv_projection;
    constexpr std::uint64_t rank = A::selector_rank;
    constexpr std::uint64_t head = A::head_dim;
    constexpr std::uint64_t taps = A::taps;
    sink.weight(assistant.feature_projection, "assistant/feature_projection", kQ4,
                {kHidden, taps * kHidden});
    sink.tensor(assistant.context_norm, "assistant/context_norm", {kHidden});
    for (int layer = 0; layer < A::layers; ++layer) {
        const auto name = [&](std::string_view suffix) {
            return layer_name("assistant", layer, suffix);
        };
        auto& target = assistant.layers.at(static_cast<std::size_t>(layer));
        sink.tensor(target.input_norm, name("input_norm"), {kHidden});
        sink.weight(target.attention_convolution_projection,
                    name("attention_convolution/projection"), kBF16, {conv, kHidden});
        sink.tensor(target.attention_convolution_base, name("attention_convolution/base"),
                    {2, 2, kHidden});
        sink.weight(target.projection.query, name("attention/query"), kQ4, {q, kHidden});
        sink.weight(target.projection.key, name("attention/key"), kQ4, {kv, kHidden});
        sink.weight(target.projection.value, name("attention/value"), kQ4, {kv, kHidden});
        sink.tensor(target.query_norm, name("attention/query_norm"), {head});
        sink.tensor(target.key_norm, name("attention/key_norm"), {head});
        sink.weight(target.projection.output, name("attention/output"), kQ4, {kHidden, q});
        sink.tensor(target.post_attention_norm, name("post_attention_norm"), {kHidden});
        sink.weight(target.mlp_convolution_projection, name("mlp_convolution/projection"), kBF16,
                    {conv, kHidden});
        sink.tensor(target.mlp_convolution_base, name("mlp_convolution/base"), {2, 2, kHidden});
        sink.weight(target.projection.gate, name("mlp/gate"), kQ4, {kIntermediate, kHidden});
        sink.weight(target.projection.up, name("mlp/up"), kQ4, {kIntermediate, kHidden});
        sink.weight(target.projection.down, name("mlp/down"), kQ4, {kHidden, kIntermediate});
    }
    sink.tensor(assistant.final_norm, "assistant/final_norm", {kHidden});
    sink.weight(assistant.selector_hidden_projection, "assistant/selector/hidden_projection", kBF16,
                {rank, kHidden});
    sink.tensor(assistant.selector_predecessor_codebook, "assistant/selector/predecessor_codebook",
                {kVocabulary, rank});
    sink.tensor(assistant.selector_successor_codebook, "assistant/selector/successor_codebook",
                {kVocabulary, rank});
}

template <class Sink>
void walk_vision(Sink& sink, RuntimeModelView::Vision& vision) {
    using V                       = VisionConfig;
    constexpr std::uint64_t mlp   = V::mlp;
    constexpr std::uint64_t patch = V::patch_input;
    constexpr std::uint64_t grid  = V::position_grid * V::position_grid;
    sink.weight(vision.patch_embedding, "vision/patch_embedding", kBF16, {kWidth, patch});
    sink.tensor(vision.position_embedding, "vision/position_embedding", {grid, kWidth});
    sink.tensor(vision.pre_norm_weight, "vision/pre_norm/weight", {kWidth});
    sink.tensor(vision.pre_norm_bias, "vision/pre_norm/bias", {kWidth});
    for (int layer = 0; layer < V::layers; ++layer) {
        const auto name = [&](std::string_view suffix) {
            return layer_name("vision", layer, suffix);
        };
        auto& target = vision.layers.at(static_cast<std::size_t>(layer));
        sink.tensor(target.norm1_weight, name("norm1/weight"), {kWidth});
        sink.tensor(target.norm1_bias, name("norm1/bias"), {kWidth});
        sink.weight(target.query, name("attention/query"), kQ4V, {kWidth, kWidth});
        sink.tensor(target.query_bias, name("attention/query_bias"), {kWidth});
        sink.weight(target.key, name("attention/key"), kQ4V, {kWidth, kWidth});
        sink.tensor(target.key_bias, name("attention/key_bias"), {kWidth});
        sink.weight(target.value, name("attention/value"), kW8, {kWidth, kWidth});
        sink.tensor(target.value_bias, name("attention/value_bias"), {kWidth});
        sink.weight(target.output, name("attention/output"), kQ4V, {kWidth, kWidth});
        sink.tensor(target.output_bias, name("attention/output_bias"), {kWidth});
        sink.tensor(target.norm2_weight, name("norm2/weight"), {kWidth});
        sink.tensor(target.norm2_bias, name("norm2/bias"), {kWidth});
        sink.weight(target.fc1, name("mlp/fc1"), kQ4V, {mlp, kWidth});
        sink.tensor(target.fc1_bias, name("mlp/fc1_bias"), {mlp});
        sink.weight(target.fc2, name("mlp/fc2"), kW8, {kWidth, mlp});
        sink.tensor(target.fc2_bias, name("mlp/fc2_bias"), {kWidth});
    }
    sink.tensor(vision.post_norm_weight, "vision/post_norm/weight", {kWidth});
    sink.tensor(vision.post_norm_bias, "vision/post_norm/bias", {kWidth});
    constexpr std::uint64_t adapter = V::adapter_width;
    sink.weight(vision.adapter_fc1, "vision/adapter/fc1", kBF16, {adapter, V::adapter_input});
    sink.weight(vision.adapter_fc2, "vision/adapter/fc2", kBF16, {adapter, adapter});
    sink.weight(vision.projection, "vision/projection", kBF16, {kHidden, adapter});
}

// An optional region is all or nothing: a probe object decides presence, and the walk then
// requires every other object of the region. A present region the startup features disable is
// validated and never uploaded.
template <class Region, class Walk>
bool bind_region(artifact::Binder& binder, std::string_view probe, bool enabled,
                 std::string_view region, std::vector<artifact::ObjectHandle>& handles, Walk walk,
                 TensorPlacement placement) {
    const bool present = binder.has_object(probe);
    if (enabled && !present) {
        throw artifact::ArtifactError(std::string(region) +
                                      " was requested but this artifact has no " +
                                      std::string(region) + " region");
    }
    if (present) {
        auto scratch = std::make_unique<Region>();
        BindSink sink(binder, enabled ? placement : TensorPlacement::ValidateOnly,
                      enabled ? &handles : nullptr);
        walk(sink, *scratch);
    }
    return present;
}

FrontendResourcePlan bind_frontend(artifact::Binder& binder) {
    return {
        .tokenizer_json = artifact::bind_raw_resource(binder, "frontend/tokenizer.json"),
        .tokenizer_config_json =
            artifact::bind_raw_resource(binder, "frontend/tokenizer_config.json"),
        .chat_template_jinja = artifact::bind_raw_resource(binder, "frontend/chat_template.jinja"),
        .generation_config_json =
            artifact::bind_raw_resource(binder, "frontend/generation_config.json"),
        .processor_config_json =
            artifact::bind_raw_resource(binder, "frontend/processor_config.json"),
    };
}

std::string take_string(artifact::MaterializedArtifact& materialized,
                        artifact::ObjectHandle handle) {
    const std::vector<std::byte> bytes = materialized.take_resource_bytes(handle);
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

} // namespace

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, muse_glimmer::StartupFeatures features) {
    if (features.dynamic_vision && !features.vision) {
        throw std::invalid_argument("dynamic Vision requires Vision");
    }
    ArtifactLoadPlan load_plan;
    BindingPlan& out = load_plan.bindings;
    out.frontend     = bind_frontend(binder);
    out.features     = features;
    {
        auto scratch = std::make_unique<RuntimeModelView>();
        BindSink sink(binder, TensorPlacement::Device, &out.device_objects);
        walk_text(sink, *scratch);
    }
    out.artifact_has_assistant = bind_region<RuntimeModelView::Assistant>(
        binder, Package::assistant_probe, features.assistant, "the DFlash-2 assistant",
        out.assistant_objects,
        [](BindSink& sink, RuntimeModelView::Assistant& region) { walk_assistant(sink, region); },
        TensorPlacement::Device);
    out.artifact_has_vision = bind_region<RuntimeModelView::Vision>(
        binder, Package::vision_probe, features.vision, "Vision", out.vision_objects,
        [](BindSink& sink, RuntimeModelView::Vision& region) { walk_vision(sink, region); },
        features.dynamic_vision ? TensorPlacement::PinnedHost : TensorPlacement::Device);
    // The token table is gathered row by row in place over PCIe.
    out.embedding = artifact::bind_tensor(binder, "text/embedding", kQ4, StorageLayout::AffineRowV1,
                                          {kVocabulary, kHidden}, TensorPlacement::MappedHost);
    load_plan.materialization                = binder.finish();
    load_plan.materialization.expose_weights = true;
    return load_plan;
}

LoadedModelData::LoadedModelData(const BindingPlan& plan,
                                 artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)) {
    frontend = FrontendResourceBytes{
        .tokenizer_json         = take_string(backing, plan.frontend.tokenizer_json),
        .tokenizer_config_json  = take_string(backing, plan.frontend.tokenizer_config_json),
        .chat_template_jinja    = take_string(backing, plan.frontend.chat_template_jinja),
        .generation_config_json = take_string(backing, plan.frontend.generation_config_json),
        .processor_config_json  = take_string(backing, plan.frontend.processor_config_json),
    };
    runtime.weights_arena  = &backing.device_arena();
    runtime.features       = plan.features;
    artifact_has_assistant = plan.artifact_has_assistant;
    artifact_has_vision    = plan.artifact_has_vision;
    device_objects         = plan.device_objects.size() + plan.assistant_objects.size() +
                     (plan.features.dynamic_vision ? 0 : plan.vision_objects.size());

    runtime.embedding = artifact::materialized_weight(
        backing, plan.embedding, kQ4, StorageLayout::AffineRowV1,
        static_cast<std::int32_t>(kVocabulary), static_cast<std::int32_t>(kHidden));
    {
        MaterializeSink sink(backing, plan.device_objects);
        walk_text(sink, runtime);
        sink.finish();
    }
    if (plan.features.assistant) {
        MaterializeSink sink(backing, plan.assistant_objects);
        walk_assistant(sink, runtime.assistant.emplace());
        sink.finish();
    }
    if (plan.features.vision) {
        if (plan.features.dynamic_vision) {
            runtime.pinned_vision  = backing.pinned_tensors();
            runtime.vision_source  = &backing;
            runtime.vision_objects = plan.vision_objects;
        } else {
            MaterializeSink sink(backing, plan.vision_objects);
            walk_vision(sink, runtime.vision.emplace());
            sink.finish();
        }
    }
}

LoadedModelData::~LoadedModelData() = default;

RuntimeModelView::Vision RuntimeModelView::bind_vision(DeviceSpan dst) const {
    if (vision_source == nullptr) { throw std::logic_error("Vision is not staged in host memory"); }
    const auto views = vision_source->pinned_views(dst);
    Vision weights;
    MaterializeSink sink(views, vision_objects);
    walk_vision(sink, weights);
    sink.finish();
    return weights;
}

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
