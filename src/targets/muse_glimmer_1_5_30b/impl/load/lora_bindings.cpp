#include "targets/muse_glimmer_1_5_30b/impl/load/lora_bindings.h"

#include "targets/muse_glimmer_1_5_30b/impl/config.h"
#include <ninfer/targets/muse_glimmer/embedding.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {
namespace {

constexpr std::int32_t kHidden       = TextConfig::hidden;
constexpr std::int32_t kIntermediate = TextConfig::intermediate;
constexpr std::int32_t kQuerySize    = TextConfig::query_size;
constexpr std::int32_t kKeyValueSize = TextConfig::kv_size;
constexpr std::size_t kLayers        = TextConfig::layers;

// Positions of one layer's sites in the site table.
struct LayerSites {
    std::size_t query    = 0;
    std::size_t key      = 0;
    std::size_t value    = 0;
    std::size_t gate     = 0;
    std::size_t output   = 0;
    std::size_t mlp_gate = 0;
    std::size_t mlp_up   = 0;
    std::size_t mlp_down = 0;
};

struct MuseSiteTable {
    runtime::lora::SiteTable table;
    std::array<LayerSites, kLayers> layers{};
};

// The site order is a format contract shared with the converter's SITE_SPECS
// (tools/convert/muse_glimmer_1_5_30b/lora_inventory.py): layer-major, and inside every layer
//
//   attention/query, attention/key, attention/value, attention/gate, attention/output,
//   mlp/gate, mlp/up, mlp/down.
//
// Slab offsets follow site order, so a site added later is appended after every layer's current
// sites rather than inserted. Every site is its own group per layer.
MuseSiteTable build_site_table() {
    MuseSiteTable out;
    runtime::lora::SiteTable& table = out.table;
    const auto site = [&](const std::string& path, std::int32_t columns, std::int32_t rows) {
        table.groups.push_back(path);
        table.sites.push_back(
            runtime::lora::SiteSpec{.a       = path + "/lora_a",
                                    .b       = path + "/lora_b",
                                    .rows    = rows,
                                    .columns = columns,
                                    .experts = 0,
                                    .group = static_cast<std::uint32_t>(table.groups.size() - 1)});
        return table.sites.size() - 1;
    };
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        LayerSites& sites        = out.layers[layer];
        sites.query              = site(prefix + "attention/query", kHidden, kQuerySize);
        sites.key                = site(prefix + "attention/key", kHidden, kKeyValueSize);
        sites.value              = site(prefix + "attention/value", kHidden, kKeyValueSize);
        sites.gate               = site(prefix + "attention/gate", kHidden, kQuerySize);
        sites.output             = site(prefix + "attention/output", kQuerySize, kHidden);
        sites.mlp_gate           = site(prefix + "mlp/gate", kHidden, kIntermediate);
        sites.mlp_up             = site(prefix + "mlp/up", kHidden, kIntermediate);
        sites.mlp_down           = site(prefix + "mlp/down", kIntermediate, kHidden);
    }
    return out;
}

const MuseSiteTable& site_table(WeightsProfile weights_profile) {
    static const MuseSiteTable int4 = build_site_table();
    switch (weights_profile) {
    case WeightsProfile::Int4:
        return int4;
    }
    throw std::invalid_argument("muse_glimmer_1_5_30b: invalid weights profile");
}

} // namespace

runtime::lora::PoolSpec lora_pool_spec(WeightsProfile weights_profile) {
    return runtime::lora::PoolSpec{
        .model_id = std::string(Package::model_id),
        .sites    = site_table(weights_profile).table,
        .unserved = {},
        .decision =
            runtime::lora::DecisionHeadSpec{.hidden      = DecisionConfig::hidden,
                                            .pointer_dim = DecisionConfig::pointer_dim,
                                            .readout     = muse_glimmer::kDecisionReadout,
                                            .delimiters  = muse_glimmer::kDecisionDelimiterNames},
        .embedding = runtime::lora::EmbeddingHeadSpec{.hidden  = EmbeddingConfig::hidden,
                                                      .max_dim = EmbeddingConfig::max_dim,
                                                      .readout = muse_glimmer::kEmbeddingReadout,
                                                      .pooling_token =
                                                          muse_glimmer::kEmbeddingPoolingToken}};
}

RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank, WeightsProfile weights_profile) {
    const MuseSiteTable& table = site_table(weights_profile);
    RuntimeModelView::Lora view;
    static_cast<runtime::lora::BankView&>(view) = bank.view();
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const LayerSites& sites            = table.layers[layer];
        muse_glimmer::LoraLayerWeights& to = view.layers[layer];
        to.query                           = bank.site(sites.query);
        to.key                             = bank.site(sites.key);
        to.value                           = bank.site(sites.value);
        to.gate                            = bank.site(sites.gate);
        to.output                          = bank.site(sites.output);
        to.mlp_gate                        = bank.site(sites.mlp_gate);
        to.mlp_up                          = bank.site(sites.mlp_up);
        to.mlp_down                        = bank.site(sites.mlp_down);
    }
    return view;
}

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
