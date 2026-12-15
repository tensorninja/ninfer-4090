#include "targets/qwen4_35b_a3b/impl/load/bindings.h"

#include "artifact/typed_binding.h"
#include "runtime/lora/bank.h" // complete Bank for ~LoadedModelData
#include "targets/qwen_vl/vision_weights.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::targets::qwen4_35b_a3b::detail {
namespace {

using artifact::NumericFormat;
using artifact::TensorPlacement;

// Qwen4 stores Vision at checkpoint BF16: any stored Vision quantization moves video answers past
// the runtime limit (qwen4-35b-a3b-artifact.md Section 14.5). Other formats refuse the artifact.
constexpr qwen_vl::VisionFormats kVisionFormats{
    .patch_embedding = NumericFormat::BF16,
    .block_input     = NumericFormat::BF16,
    .block_output    = NumericFormat::BF16,
    .merger          = NumericFormat::BF16,
};

GatedResidualPlan bind_gated_residual(artifact::Binder& binder, const std::string& prefix,
                                      bool inject, TensorPlacement placement) {
    const auto bind = [&](std::string_view suffix, NumericFormat format,
                          std::initializer_list<std::uint64_t> shape) {
        return artifact::bind_tensor(binder, prefix + std::string(suffix), format, shape,
                                     placement);
    };
    GatedResidualPlan out{
        .norm = bind("norm", NumericFormat::BF16, {8192}),
        .down = bind("down", NumericFormat::W8G32_F16S, {256, 8192}),
        .up   = bind("up", NumericFormat::W8G32_F16S, {8192, 256}),
    };
    if (inject) { out.inject = bind("inject", NumericFormat::BF16, {4, 8192}); }
    return out;
}

// `releasable` moves the routed experts of a device-resident layer to ReleasableDevice.
MoePlan bind_moe(artifact::Binder& binder, const std::string& prefix, TensorPlacement placement,
                 bool releasable) {
    const TensorPlacement experts = releasable && placement == TensorPlacement::Device
                                        ? TensorPlacement::ReleasableDevice
                                        : placement;

    const auto bind = [&](std::string_view suffix, NumericFormat format,
                          std::initializer_list<std::uint64_t> shape, TensorPlacement where) {
        return artifact::bind_tensor(binder, prefix + std::string(suffix), format, shape, where);
    };
    return MoePlan{
        .router_shared_gate =
            bind("router_shared_gate", NumericFormat::BF16, {257, 2048}, placement),
        .routed_gate_up =
            bind("routed_gate_up", NumericFormat::NL4B256_F16S, {262144, 2048}, experts),
        .routed_down = bind("routed_down", NumericFormat::Q5G64_F16S, {524288, 512}, experts),
        .shared_gate_up =
            bind("shared_gate_up", NumericFormat::W8G32_F16S, {1024, 2048}, placement),
        .shared_down = bind("shared_down", NumericFormat::W8G32_F16S, {2048, 512}, placement),
    };
}

QsaPlan bind_qsa(artifact::Binder& binder, const std::string& prefix, TensorPlacement placement) {
    const auto bind = [&](std::string_view suffix, NumericFormat format,
                          std::initializer_list<std::uint64_t> shape) {
        return artifact::bind_tensor(binder, prefix + std::string(suffix), format, shape,
                                     placement);
    };
    return QsaPlan{
        .query_key_gate_value_index =
            bind("query_key_gate_value_index", NumericFormat::W8G32_F16S, {9856, 2048}),
        .query_norm       = bind("query_norm", NumericFormat::BF16, {256}),
        .key_norm         = bind("key_norm", NumericFormat::BF16, {256}),
        .index_query_norm = bind("index_query_norm", NumericFormat::FP32, {128}),
        .index_key_norm   = bind("index_key_norm", NumericFormat::FP32, {128}),
        .output           = bind("output", NumericFormat::W8G32_F16S, {2048, 4096}),
    };
}

ops::GatedResidualWeights load_gated_residual(const artifact::MaterializedArtifact& backing,
                                              const GatedResidualPlan& plan, bool inject) {
    ops::GatedResidualWeights out{
        .norm = artifact::materialized_tensor(backing, plan.norm, NumericFormat::BF16, {8192}),
        .down = artifact::materialized_weight(backing, plan.down, NumericFormat::W8G32_F16S, 256,
                                              8192),
        .up = artifact::materialized_weight(backing, plan.up, NumericFormat::W8G32_F16S, 8192, 256),
    };
    if (inject) {
        // Stored [4,8192]: inject row k is the contiguous column k of the logical [HS,S].
        out.inject =
            artifact::materialized_tensor(backing, plan.inject, NumericFormat::BF16, {8192, 4});
    }
    return out;
}

SparseMoePayload load_moe(const artifact::MaterializedArtifact& backing, const MoePlan& plan) {
    return SparseMoePayload{
        .op = {
            .router_shared_gate = artifact::materialized_weight(
                backing, plan.router_shared_gate, NumericFormat::BF16, 257, 2048),
            .routed_gate_up = artifact::materialized_weight(
                backing, plan.routed_gate_up, NumericFormat::NL4B256_F16S, 262144, 2048),
            .routed_down = artifact::materialized_weight(backing, plan.routed_down,
                                                         NumericFormat::Q5G64_F16S, 524288, 512),
            .shared_gate_up = artifact::materialized_weight(
                backing, plan.shared_gate_up, NumericFormat::W8G32_F16S, 1024, 2048),
            .shared_down = artifact::materialized_weight(backing, plan.shared_down,
                                                         NumericFormat::W8G32_F16S, 2048, 512),
        }};
}

RuntimeModelView::QsaLayer load_qsa_layer(const artifact::MaterializedArtifact& backing,
                                          const GatedResidualPlan& attention_hc,
                                          const QsaPlan& attention, const GatedResidualPlan& moe_hc,
                                          const MoePlan& moe) {
    RuntimeModelView::QsaLayer out;
    out.attention_hc    = load_gated_residual(backing, attention_hc, true);
    const Weight parent = artifact::materialized_weight(
        backing, attention.query_key_gate_value_index, NumericFormat::W8G32_F16S, 9856, 2048);
    out.projection.query_key_gate_value =
        artifact::weight_row_view(parent, 0, TextConfig::qkgv_rows);
    out.projection.index =
        artifact::weight_row_view(parent, TextConfig::qkgv_rows, TextConfig::index_rows);
    out.query_norm = artifact::materialized_tensor(backing, attention.query_norm,
                                                   NumericFormat::BF16, {256});
    out.key_norm =
        artifact::materialized_tensor(backing, attention.key_norm, NumericFormat::BF16, {256});
    out.index_query_norm = artifact::materialized_tensor(backing, attention.index_query_norm,
                                                         NumericFormat::FP32, {128});
    out.index_key_norm   = artifact::materialized_tensor(backing, attention.index_key_norm,
                                                         NumericFormat::FP32, {128});
    out.output = artifact::materialized_weight(backing, attention.output, NumericFormat::W8G32_F16S,
                                               2048, 4096);
    out.moe_hc     = load_gated_residual(backing, moe_hc, true);
    out.post_mixer = load_moe(backing, moe);
    return out;
}

QType table_qtype(NumericFormat format) {
    switch (format) {
    case NumericFormat::Q4G64_F16S: return QType::Q4G64_F16S;
    case NumericFormat::W8G32_F16S: return QType::W8G32_F16S;
    default: break;
    }
    throw artifact::ArtifactError("Qwen4 PLE table format must be Q4G64_F16S or W8G32_F16S");
}

std::size_t table_record_bytes(NumericFormat format) {
    return format == NumericFormat::Q4G64_F16S ? 68U : 136U;
}

qwen_vl::VisionWeights materialize_vision(const artifact::MaterializedArtifact& views,
                                          const VisionBindingPlan& plan) {
    qwen_vl::VisionWeights vision;
    vision.common          = qwen_vl::materialize_vision_common(views, plan.backbone,
                                                                plan.merger_input, plan.merger_norm);
    vision.merger_fc2      = artifact::materialized_weight(views, plan.merger_fc2,
                                                           kVisionFormats.merger, 2048, 4608);
    vision.merger_fc2_bias = artifact::materialized_tensor(views, plan.merger_fc2_bias,
                                                           NumericFormat::BF16, {2048});
    return vision;
}

} // namespace

qwen_vl::VisionWeights RuntimeModelView::bind_vision(DeviceSpan dst) const {
    return materialize_vision(vision_source->pinned_views(dst), vision_binding);
}

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, qwen4::StartupFeatures features,
                               bool releasable_experts) {
    ArtifactLoadPlan load_plan;
    BindingPlan& out    = load_plan.bindings;
    out.frontend        = qwen4::bind_frontend_resources(binder);
    out.features        = features;
    out.token_embedding = artifact::bind_device_tensor(binder, "text/token_embedding",
                                                       NumericFormat::W8G32_F16S, {248320, 2048});

    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        if (layer == TextConfig::ple_layer) {
            const auto bind = [&](std::string_view name, NumericFormat format,
                                  std::initializer_list<std::uint64_t> shape) {
                return artifact::bind_device_tensor(binder, name, format, shape);
            };
            out.ple.key_projection =
                bind("text/ple/key_projection", NumericFormat::W8G32_F16S, {8192, 2048});
            out.ple.value_projection =
                bind("text/ple/value_projection", NumericFormat::W8G32_F16S, {2048, 2048});
            out.ple.key_norm    = bind("text/ple/key_norm", NumericFormat::BF16, {8192});
            out.ple.query_norm  = bind("text/ple/query_norm", NumericFormat::BF16, {8192});
            out.ple.conv_norm   = bind("text/ple/conv_norm", NumericFormat::BF16, {8192});
            out.ple.convolution = bind("text/ple/convolution", NumericFormat::BF16, {4, 8192});
        }
        TextLayerPlan& target    = out.text_layers[layer];
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.qsa               = is_qsa_layer(static_cast<int>(layer));
        target.attention_hc =
            bind_gated_residual(binder, prefix + "attention_hc/", true, TensorPlacement::Device);
        if (target.qsa) {
            target.attention = bind_qsa(binder, prefix + "attention/", TensorPlacement::Device);
        } else {
            const auto bind = [&](std::string_view suffix, NumericFormat format,
                                  std::initializer_list<std::uint64_t> shape) {
                return artifact::bind_device_tensor(binder, prefix + "gdn/" + std::string(suffix),
                                                    format, shape);
            };
            target.gdn = GdnPlan{
                .a_log          = bind("a_log", NumericFormat::FP32, {32}),
                .dt_bias        = bind("dt_bias", NumericFormat::FP32, {32}),
                .convolution    = bind("convolution", NumericFormat::BF16, {4, 8192}),
                .a_b_projection = bind("a_b_projection", NumericFormat::BF16, {64, 2048}),
                .query_key_value_z =
                    bind("query_key_value_z", NumericFormat::W8G32_F16S, {12288, 2048}),
                .norm   = bind("norm", NumericFormat::BF16, {128}),
                .output = bind("output", NumericFormat::W8G32_F16S, {2048, 4096}),
            };
        }
        target.moe_hc =
            bind_gated_residual(binder, prefix + "moe_hc/", true, TensorPlacement::Device);
        target.moe = bind_moe(binder, prefix + "moe/", TensorPlacement::Device, releasable_experts);
    }

    out.final_mixer =
        bind_gated_residual(binder, "text/final_mixer/", false, TensorPlacement::Device);
    out.output_head = artifact::bind_device_tensor(binder, "text/output_head",
                                                   NumericFormat::Q6G64_F16S, {248320, 2048});

    // MTP: placed only when the Program drafts with it.
    {
        const TensorPlacement placement = features.mtp_drafts != 0 ? TensorPlacement::Device
                                                                   : TensorPlacement::ValidateOnly;
        const auto bind = [&](std::string_view name, NumericFormat format,
                              std::initializer_list<std::uint64_t> shape) {
            return artifact::bind_tensor(binder, name, format, shape, placement);
        };
        out.mtp = MtpPlan{
            .embedding_norm = bind("mtp/embedding_norm", NumericFormat::BF16, {2048}),
            .hidden_norm    = bind("mtp/hidden_norm", NumericFormat::BF16, {8192}),
            .embedding_projection =
                bind("mtp/embedding_projection", NumericFormat::W8G32_F16S, {2048, 2048}),
            .hidden_projection =
                bind("mtp/hidden_projection", NumericFormat::W8G32_F16S, {2048, 2048}),
            .attention_hc = bind_gated_residual(binder, "mtp/layer/attention_hc/", true, placement),
            .attention    = bind_qsa(binder, "mtp/layer/attention/", placement),
            .moe_hc       = bind_gated_residual(binder, "mtp/layer/moe_hc/", true, placement),
            .moe          = bind_moe(binder, "mtp/layer/moe/", placement, releasable_experts),
            .final_mixer  = bind_gated_residual(binder, "mtp/final_mixer/", false, placement),
        };
    }

    // Vision: the Qwen3.6 tower and merger at Qwen4's storage, merging into the 2048-wide Text.
    {
        const TensorPlacement placement = features.dynamic_vision ? TensorPlacement::PinnedHost
                                          : features.vision       ? TensorPlacement::Device
                                                                  : TensorPlacement::ValidateOnly;
        VisionBindingPlan& vision = out.vision;
        vision.backbone     = qwen_vl::bind_vision_backbone(binder, placement, kVisionFormats);
        vision.merger_input = qwen_vl::bind_vision_merger_input(binder, placement, kVisionFormats);
        vision.merger_fc2   = artifact::bind_tensor(binder, "vision/merger/fc2",
                                                    kVisionFormats.merger, {2048, 4608}, placement);
        vision.merger_fc2_bias = artifact::bind_tensor(binder, "vision/merger/fc2_bias",
                                                       NumericFormat::BF16, {2048}, placement);
        vision.merger_norm     = qwen_vl::bind_vision_merger_norm(binder, placement);
    }

    // The n-gram table is the last object; it is read in place over PCIe.
    out.ple.table_format = binder.tensor_format("text/ple/table");
    (void)table_qtype(out.ple.table_format);
    out.ple.table =
        artifact::bind_row_record_table(binder, "text/ple/table", out.ple.table_format,
                                        TextConfig::ple_table_rows, TensorPlacement::MappedHost);

    load_plan.materialization = binder.finish();
    load_plan.materialization.expose_weights = true;
    return load_plan;
}

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)) {
    frontend = qwen4::take_frontend_resources(backing, plan.frontend);

    runtime.weights_arena   = &backing.device_arena();
    runtime.features        = plan.features;
    runtime.token_embedding = artifact::materialized_weight(backing, plan.token_embedding,
                                                            NumericFormat::W8G32_F16S, 248320, 2048);

    std::size_t qsa_index = 0;
    std::size_t gdn_index = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        const TextLayerPlan& source = plan.text_layers[layer];
        if (source.qsa) {
            runtime.qsa_layers.at(qsa_index++) = load_qsa_layer(
                backing, source.attention_hc, source.attention, source.moe_hc, source.moe);
        } else {
            auto& target        = runtime.gdn_layers.at(gdn_index++);
            target.attention_hc = load_gated_residual(backing, source.attention_hc, true);
            target.projection.a_log =
                artifact::materialized_tensor(backing, source.gdn.a_log, NumericFormat::FP32, {32});
            target.projection.dt_bias = artifact::materialized_tensor(backing, source.gdn.dt_bias,
                                                                      NumericFormat::FP32, {32});
            target.projection.a_b_projection = artifact::materialized_weight(
                backing, source.gdn.a_b_projection, NumericFormat::BF16, 64, 2048);
            target.projection.query_key_value_z = artifact::materialized_weight(
                backing, source.gdn.query_key_value_z, NumericFormat::W8G32_F16S, 12288, 2048);
            target.convolution = artifact::materialized_tensor(backing, source.gdn.convolution,
                                                               NumericFormat::BF16, {8192, 4});
            target.norm =
                artifact::materialized_tensor(backing, source.gdn.norm, NumericFormat::BF16, {128});
            target.output     = artifact::materialized_weight(backing, source.gdn.output,
                                                              NumericFormat::W8G32_F16S, 2048, 4096);
            target.moe_hc     = load_gated_residual(backing, source.moe_hc, true);
            target.post_mixer = load_moe(backing, source.moe);
        }
    }
    if (qsa_index != kQsaLayers || gdn_index != kGdnLayers) {
        throw std::logic_error("Qwen4 Text topology binding is incomplete");
    }

    auto& ple          = runtime.ple;
    ple.key_projection = artifact::materialized_weight(backing, plan.ple.key_projection,
                                                       NumericFormat::W8G32_F16S, 8192, 2048);
    ple.value_projection = artifact::materialized_weight(backing, plan.ple.value_projection,
                                                         NumericFormat::W8G32_F16S, 2048, 2048);
    ple.mix.norm_key =
        artifact::materialized_tensor(backing, plan.ple.key_norm, NumericFormat::BF16, {8192});
    ple.mix.norm_query =
        artifact::materialized_tensor(backing, plan.ple.query_norm, NumericFormat::BF16, {8192});
    ple.mix.norm_conv =
        artifact::materialized_tensor(backing, plan.ple.conv_norm, NumericFormat::BF16, {8192});
    ple.mix.conv    = artifact::materialized_tensor(backing, plan.ple.convolution,
                                                    NumericFormat::BF16, {8192, 4});
    ple.mix.epsilon = TextConfig::rms_epsilon;
    ple.table       = ops::PleRowTable{
              .records = backing.device_data(plan.ple.table),
              .bytes   = table_record_bytes(plan.ple.table_format) *
                       static_cast<std::size_t>(TextConfig::ple_table_rows),
              .rows   = TextConfig::ple_table_rows,
              .format = table_qtype(plan.ple.table_format),
    };

    runtime.final_mixer = load_gated_residual(backing, plan.final_mixer, false);
    runtime.output_head = artifact::materialized_weight(backing, plan.output_head,
                                                        NumericFormat::Q6G64_F16S, 248320, 2048);

    if (plan.features.mtp_drafts != 0) {
        const MtpPlan& source = plan.mtp;
        auto& mtp             = runtime.mtp;
        mtp.embedding_norm    = artifact::materialized_tensor(backing, source.embedding_norm,
                                                              NumericFormat::BF16, {2048});
        mtp.hidden_norm       = artifact::materialized_tensor(backing, source.hidden_norm,
                                                              NumericFormat::BF16, {8192});
        mtp.embedding_projection = artifact::materialized_weight(
            backing, source.embedding_projection, NumericFormat::W8G32_F16S, 2048, 2048);
        mtp.hidden_projection = artifact::materialized_weight(
            backing, source.hidden_projection, NumericFormat::W8G32_F16S, 2048, 2048);
        mtp.layer = load_qsa_layer(backing, source.attention_hc, source.attention, source.moe_hc,
                                   source.moe);
        mtp.final_mixer = load_gated_residual(backing, source.final_mixer, false);
    }

    if (plan.features.dynamic_vision) {
        runtime.pinned_vision  = backing.pinned_tensors();
        runtime.vision_source  = &backing;
        runtime.vision_binding = plan.vision;
    } else if (plan.features.vision) {
        runtime.vision = materialize_vision(backing, plan.vision);
    }
}

LoadedModelData::~LoadedModelData() = default;

} // namespace ninfer::targets::qwen4_35b_a3b::detail
