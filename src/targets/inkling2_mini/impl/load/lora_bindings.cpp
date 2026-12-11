#include "targets/inkling2_mini/impl/load/lora_bindings.h"

#include <ninfer/targets/inkling2/decision.h>
#include <ninfer/targets/inkling2/embedding.h>

#include "targets/inkling2_mini/impl/config.h"

#include <array>
#include <cstddef>
#include <string>
#include <utility>

namespace ninfer::targets::inkling2_mini::detail {
namespace {

using Text = TextConfig;

// Site indices of one stored layer in the site table.
struct LayerSites {
    std::size_t query    = 0;
    std::size_t relative = 0;
    std::size_t gate     = 0;
    std::size_t sink     = 0;
    std::size_t key      = 0;
    std::size_t value    = 0;
    std::size_t output   = 0;
    std::size_t gate_up  = 0;
    std::size_t down     = 0;
};

struct InklingSiteTable {
    runtime::lora::SiteTable table;
    std::array<LayerSites, Text::layers> layers{};
};

// Every stored layer carries the same nine sites in projection order, each its own inventory
// group: no two modules share a factor.
InklingSiteTable build_site_table() {
    InklingSiteTable out;
    runtime::lora::SiteTable& table = out.table;
    const auto pair = [&](const std::string& path, std::int32_t columns, std::int32_t rows,
                          std::int32_t experts) {
        table.groups.push_back(path);
        table.sites.push_back(
            runtime::lora::SiteSpec{.a       = path + "/lora_a",
                                    .b       = path + "/lora_b",
                                    .rows    = rows,
                                    .columns = columns,
                                    .experts = experts,
                                    .group = static_cast<std::uint32_t>(table.groups.size() - 1)});
        return table.sites.size() - 1;
    };
    for (std::size_t layer = 0; layer < Text::layers; ++layer) {
        const std::string attn = "text/layers/" + std::to_string(layer) + "/attn/";
        const std::string mlp  = "text/layers/" + std::to_string(layer) + "/mlp/experts/";
        LayerSites& sites      = out.layers[layer];
        sites.query            = pair(attn + "wq_du", Text::hidden, Text::query_size, 0);
        sites.relative         = pair(attn + "wr_du", Text::hidden, Text::relative_size, 0);
        sites.gate             = pair(attn + "gate_attn", Text::hidden, Text::query_size, 0);
        sites.sink             = pair(attn + "attn_sink_proj", Text::hidden, Text::query_heads, 0);
        sites.key              = pair(attn + "wk_dv", Text::hidden, Text::kv_size, 0);
        sites.value            = pair(attn + "wv_dv", Text::hidden, Text::kv_size, 0);
        sites.output           = pair(attn + "wo_ud", Text::query_size, Text::hidden, 0);
        sites.gate_up =
            pair(mlp + "w13_weight", Text::hidden, 2 * Text::expert_intermediate, Text::experts);
        sites.down =
            pair(mlp + "w2_weight", Text::expert_intermediate, Text::hidden, Text::experts);
    }
    return out;
}

const InklingSiteTable& site_table() {
    static const InklingSiteTable table = build_site_table();
    return table;
}

} // namespace

runtime::lora::PoolSpec lora_pool_spec() {
    return runtime::lora::PoolSpec{
        .model_id = std::string(Package::model_id),
        .sites    = site_table().table,
        .decision =
            runtime::lora::DecisionHeadSpec{.hidden      = DecisionConfig::hidden,
                                            .pointer_dim = DecisionConfig::pointer_dim,
                                            .readout     = "final_norm",
                                            .delimiters  = inkling2::kDecisionDelimiterNames},
        .embedding =
            runtime::lora::EmbeddingHeadSpec{.hidden        = EmbeddingConfig::hidden,
                                             .max_dim       = EmbeddingConfig::max_dim,
                                             .readout       = "final_norm",
                                             .pooling_token = inkling2::kEmbeddingPoolingToken},
    };
}

RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank) {
    const InklingSiteTable& table = site_table();
    RuntimeModelView::Lora view;
    static_cast<runtime::lora::BankView&>(view) = bank.view();
    for (std::size_t layer = 0; layer < Text::layers; ++layer) {
        const LayerSites& sites         = table.layers[layer];
        inkling2::LoraLayerWeights& out = view.layers[layer];
        out.query                       = bank.site(sites.query);
        out.relative                    = bank.site(sites.relative);
        out.gate                        = bank.site(sites.gate);
        out.sink                        = bank.site(sites.sink);
        out.key                         = bank.site(sites.key);
        out.value                       = bank.site(sites.value);
        out.output                      = bank.site(sites.output);
        out.gate_up                     = bank.site(sites.gate_up);
        out.down                        = bank.site(sites.down);
    }
    return view;
}

} // namespace ninfer::targets::inkling2_mini::detail
