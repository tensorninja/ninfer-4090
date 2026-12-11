#include "targets/qwen3_8_27b/impl/load/lora_bindings.h"

#include <ninfer/targets/qwen3_8/decision.h>
#include <ninfer/targets/qwen3_8/embedding.h>

#include "targets/qwen3_8_27b/impl/config.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8_27b::detail {
namespace {

constexpr std::int32_t kHidden          = 5120;
constexpr std::int32_t kQuerySize       = 6144;
constexpr std::int32_t kKeyValueSize    = 1024;
constexpr std::int32_t kAttentionValues = 6144;
constexpr std::int32_t kGdnValues       = 6144;
constexpr std::int32_t kGdnChannels     = 10240;
constexpr std::int32_t kGdnHeads        = 48;
constexpr std::int32_t kIntermediate    = 17408;
constexpr std::int32_t kVocabulary      = 248320;
static_assert(DecisionConfig::hidden == kHidden);

// Site indices of one layer in the site table. A site a profile cannot serve is absent.
struct MlpSites {
    std::optional<std::size_t> gate;
    std::optional<std::size_t> up;
    std::size_t down = 0;
};

struct FullLayerSites {
    std::size_t query  = 0;
    std::size_t gate   = 0;
    std::size_t key    = 0;
    std::size_t value  = 0;
    std::size_t output = 0;
    MlpSites mlp;
};

struct GdnLayerSites {
    std::optional<std::size_t> query_key_value;
    std::optional<std::size_t> z;
    std::optional<std::size_t> a;
    std::optional<std::size_t> b;
    std::size_t output = 0;
    MlpSites mlp;
};

struct QwenSiteTable {
    runtime::lora::SiteTable table;
    std::array<FullLayerSites, kFullAttentionLayers> full{};
    std::array<GdnLayerSites, kGdnLayers> gdn{};
    std::optional<std::size_t> output_head;
    std::optional<std::size_t> token_embedding;
    // The objects of the sites this profile does not serve.
    std::vector<runtime::lora::UnservedObject> unserved;
};

std::string layer_prefix(std::size_t layer) { return "text/layers/" + std::to_string(layer) + "/"; }

bool is_full_layer(std::size_t layer) { return layer >= 3 && (layer - 3) % 4 == 0; }

// Layers 3, 7, 11, ... are full attention; every other layer is Gated DeltaNet. Within a layer
// the sites follow the projection order, and `query` and `gate` form one group: the attention
// parent stores them as row selections of one module sharing one lora_a, so an adapter carries
// both or neither. The GDN input-projection sites follow every layer's original sites, the MLP gate
// and up sites follow those, and the GDN control sites a and b come last, so the slab appends each
// addition after the sites it already held. Only the groupwise-int profile registers the three
// additions, because its split GDN parents, Q4 gate/up and BF16 control projection take the
// correction. The NVFP4 fused parents have no LoRA form, and that profile does not register the
// control sites either. The vocabulary sites, output_head then token_embedding, come after every
// layer's sites; both registered profiles bind W8 endpoints, whose Linear and Embedding take the
// correction, so both serve them. A Q6 endpoint has no LoRA form.
QwenSiteTable build_site_table(bool groupwise_int, bool w8_endpoints) {
    QwenSiteTable out;
    runtime::lora::SiteTable& table = out.table;
    const auto group                = [&](std::string label) {
        table.groups.push_back(std::move(label));
        return static_cast<std::uint32_t>(table.groups.size() - 1);
    };
    const auto site = [&](std::string a, std::string b, std::int32_t columns, std::int32_t rows,
                          std::uint32_t in_group) {
        table.sites.push_back(runtime::lora::SiteSpec{.a       = std::move(a),
                                                      .b       = std::move(b),
                                                      .rows    = rows,
                                                      .columns = columns,
                                                      .experts = 0,
                                                      .group   = in_group});
        return table.sites.size() - 1;
    };
    const auto pair = [&](const std::string& path, std::int32_t columns, std::int32_t rows) {
        return site(path + "/lora_a", path + "/lora_b", columns, rows, group(path));
    };
    std::size_t full_index = 0;
    std::size_t gdn_index  = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        const std::string prefix = layer_prefix(layer);
        if (is_full_layer(layer)) {
            FullLayerSites& sites          = out.full[full_index++];
            const std::uint32_t query_gate = group(prefix + "attention/query_gate");
            const std::string shared_a     = prefix + "attention/query_gate/lora_a";
            sites.query =
                site(shared_a, prefix + "attention/query/lora_b", kHidden, kQuerySize, query_gate);
            sites.gate =
                site(shared_a, prefix + "attention/gate/lora_b", kHidden, kQuerySize, query_gate);
            sites.key    = pair(prefix + "attention/key", kHidden, kKeyValueSize);
            sites.value  = pair(prefix + "attention/value", kHidden, kKeyValueSize);
            sites.output   = pair(prefix + "attention/output", kAttentionValues, kHidden);
            sites.mlp.down = pair(prefix + "mlp/down", kIntermediate, kHidden);
        } else {
            GdnLayerSites& sites = out.gdn[gdn_index++];
            sites.output         = pair(prefix + "gdn/output", kGdnValues, kHidden);
            sites.mlp.down       = pair(prefix + "mlp/down", kIntermediate, kHidden);
        }
    }
    const auto unserved = [&](const std::string& prefix, std::initializer_list<const char*> paths,
                              const char* reason) {
        for (const char* path : paths) {
            for (const char* factor : {"/lora_a", "/lora_b"}) {
                out.unserved.push_back(runtime::lora::UnservedObject{.name = prefix + path + factor,
                                                                     .reason = reason});
            }
        }
    };
    gdn_index = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        if (is_full_layer(layer)) { continue; }
        GdnLayerSites& sites     = out.gdn[gdn_index++];
        const std::string prefix = layer_prefix(layer);
        if (groupwise_int) {
            sites.query_key_value = pair(prefix + "gdn/query_key_value", kHidden, kGdnChannels);
            sites.z               = pair(prefix + "gdn/z", kHidden, kGdnValues);
            continue;
        }
        unserved(prefix, {"gdn/query_key_value", "gdn/z"},
                 "the NVFP4 GDN input projection has no LoRA form; convert this adapter without "
                 "in_proj_qkv and in_proj_z, or serve it on the groupwise-int artifact");
    }
    full_index = 0;
    gdn_index  = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        MlpSites& sites =
            is_full_layer(layer) ? out.full[full_index++].mlp : out.gdn[gdn_index++].mlp;
        const std::string prefix = layer_prefix(layer);
        if (groupwise_int) {
            sites.gate = pair(prefix + "mlp/gate", kHidden, kIntermediate);
            sites.up   = pair(prefix + "mlp/up", kHidden, kIntermediate);
            continue;
        }
        unserved(prefix, {"mlp/gate", "mlp/up"},
                 "the NVFP4 gate/up projection has no LoRA form; convert this adapter without "
                 "gate_proj and up_proj, or serve it on the groupwise-int artifact");
    }
    gdn_index = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        if (is_full_layer(layer)) { continue; }
        GdnLayerSites& sites     = out.gdn[gdn_index++];
        const std::string prefix = layer_prefix(layer);
        if (groupwise_int) {
            sites.a = pair(prefix + "gdn/a", kHidden, kGdnHeads);
            sites.b = pair(prefix + "gdn/b", kHidden, kGdnHeads);
            continue;
        }
        unserved(prefix, {"gdn/a", "gdn/b"},
                 "the NVFP4 profile does not serve the GDN control sites; convert this adapter "
                 "without in_proj_a and in_proj_b, or serve it on the groupwise-int artifact");
    }
    if (w8_endpoints) {
        out.output_head     = pair("text/output_head", kHidden, kVocabulary);
        out.token_embedding = pair("text/token_embedding", kVocabulary, kHidden);
    } else {
        unserved("text/", {"output_head", "token_embedding"},
                 "Q6 vocabulary endpoints have no LoRA form; convert this adapter without lm_head "
                 "and embed_tokens");
    }
    return out;
}

const QwenSiteTable& site_table(WeightsProfile weights_profile) {
    static const QwenSiteTable split    = build_site_table(true, true);
    static const QwenSiteTable split_q6 = build_site_table(true, false);
    static const QwenSiteTable nvfp4    = build_site_table(false, true);
    switch (weights_profile) {
    case WeightsProfile::GroupwiseInt:
        return split_q6;
    case WeightsProfile::GroupwiseIntW8Endpoints:
        return split;
    case WeightsProfile::Nvfp4:
        return nvfp4;
    }
    throw std::invalid_argument("qwen3_8_27b: invalid weights profile");
}

runtime::lora::SiteWeights optional_site(runtime::lora::Bank& bank,
                                         std::optional<std::size_t> index) {
    return index ? bank.site(*index) : runtime::lora::SiteWeights{};
}

qwen3_8::LoraMlpWeights bind_mlp(runtime::lora::Bank& bank, const MlpSites& sites) {
    return qwen3_8::LoraMlpWeights{.gate = optional_site(bank, sites.gate),
                                   .up   = optional_site(bank, sites.up),
                                   .down = bank.site(sites.down)};
}

} // namespace

runtime::lora::PoolSpec lora_pool_spec(WeightsProfile weights_profile) {
    const QwenSiteTable& table = site_table(weights_profile);
    return runtime::lora::PoolSpec{
        .model_id = std::string(Package::model_id),
        .sites    = table.table,
        .unserved = table.unserved,
        .decision = runtime::lora::DecisionHeadSpec{.hidden      = DecisionConfig::hidden,
                                                    .pointer_dim = DecisionConfig::pointer_dim,
                                                    .readout     = "final_norm",
                                                    .delimiters = qwen3_8::kDecisionDelimiterNames},
        .embedding =
            runtime::lora::EmbeddingHeadSpec{.hidden        = EmbeddingConfig::hidden,
                                             .max_dim       = EmbeddingConfig::max_dim,
                                             .readout       = "final_norm",
                                             .pooling_token = qwen3_8::kEmbeddingPoolingToken},
    };
}

RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank, WeightsProfile weights_profile) {
    const QwenSiteTable& table = site_table(weights_profile);
    RuntimeModelView::Lora view;
    static_cast<runtime::lora::BankView&>(view) = bank.view();
    for (std::size_t index = 0; index < kFullAttentionLayers; ++index) {
        const FullLayerSites& sites         = table.full[index];
        qwen3_8::LoraFullLayerWeights& full = view.full_layers[index];
        full.query                          = bank.site(sites.query);
        full.gate                           = bank.site(sites.gate);
        full.key                            = bank.site(sites.key);
        full.value                          = bank.site(sites.value);
        full.output                         = bank.site(sites.output);
        full.mlp                            = bind_mlp(bank, sites.mlp);
    }
    for (std::size_t index = 0; index < kGdnLayers; ++index) {
        const GdnLayerSites& sites        = table.gdn[index];
        qwen3_8::LoraGdnLayerWeights& gdn = view.gdn_layers[index];
        gdn.query_key_value               = optional_site(bank, sites.query_key_value);
        gdn.z                             = optional_site(bank, sites.z);
        gdn.a                             = optional_site(bank, sites.a);
        gdn.b                             = optional_site(bank, sites.b);
        gdn.output                        = bank.site(sites.output);
        gdn.mlp                           = bind_mlp(bank, sites.mlp);
    }
    view.output_head     = optional_site(bank, table.output_head);
    view.token_embedding = optional_site(bank, table.token_embedding);
    return view;
}

} // namespace ninfer::targets::qwen3_8_27b::detail
