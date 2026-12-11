#include "targets/qwen4_35b_a3b/impl/load/lora_bindings.h"

#include "targets/qwen4_35b_a3b/impl/config.h"
#include <ninfer/targets/qwen4/embedding.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4_35b_a3b::detail {
namespace {

constexpr std::int32_t kHidden          = TextConfig::hidden;
constexpr std::int32_t kQuerySize       = TextConfig::query_size;
constexpr std::int32_t kKeyValueSize    = TextConfig::kv_size;
constexpr std::int32_t kGdnChannels     = TextConfig::conv_dim;
constexpr std::int32_t kGdnValues       = TextConfig::value_dim;
constexpr std::int32_t kGdnHeads        = TextConfig::gdn_v_heads;
constexpr std::int32_t kSharedExpert    = TextConfig::expert_width;

struct SharedExpertSites {
    std::size_t gate = 0;
    std::size_t up   = 0;
    std::size_t down = 0;
};

struct QsaLayerSites {
    std::size_t query  = 0;
    std::size_t gate   = 0;
    std::size_t key    = 0;
    std::size_t value  = 0;
    std::size_t output = 0;
    SharedExpertSites shared_expert;
};

struct GdnLayerSites {
    std::size_t query_key_value = 0;
    std::size_t z               = 0;
    std::size_t a               = 0;
    std::size_t b               = 0;
    std::size_t output          = 0;
    SharedExpertSites shared_expert;
};

struct Qwen4SiteTable {
    runtime::lora::SiteTable table;
    std::array<QsaLayerSites, kQsaLayers> qsa{};
    std::array<GdnLayerSites, kGdnLayers> gdn{};
};

std::string layer_prefix(std::size_t layer) { return "text/layers/" + std::to_string(layer) + "/"; }

// The site order is a format contract shared with the converter's SITE_SPECS
// (tools/convert/qwen4_35b_a3b/lora_inventory.py): layer-major, and inside a layer
//
//   QSA layers (3, 7, ..., 39): attention/query, attention/gate, attention/key,
//                               attention/value, attention/output,
//   GDN layers (the other 30):  gdn/query_key_value, gdn/z, gdn/a, gdn/b, gdn/output,
//   every layer:                moe/shared_gate, moe/shared_up, moe/shared_down.
//
// Slab offsets follow site order, so a site added later is appended after every layer's current
// sites rather than inserted. `query` and `gate` form one group: they are row selections of the
// one q_proj module (the converter de-interleaves its per-head [query | gate] rows) sharing one
// lora_a, so an adapter carries both or neither. Every other site is its own group per layer.
Qwen4SiteTable build_site_table() {
    Qwen4SiteTable out;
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
    const auto shared_expert = [&](const std::string& prefix) {
        return SharedExpertSites{.gate = pair(prefix + "moe/shared_gate", kHidden, kSharedExpert),
                                 .up   = pair(prefix + "moe/shared_up", kHidden, kSharedExpert),
                                 .down = pair(prefix + "moe/shared_down", kSharedExpert, kHidden)};
    };
    std::size_t qsa_index = 0;
    std::size_t gdn_index = 0;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        const std::string prefix = layer_prefix(layer);
        if (is_qsa_layer(static_cast<int>(layer))) {
            QsaLayerSites& sites           = out.qsa[qsa_index++];
            const std::uint32_t query_gate = group(prefix + "attention/query_gate");
            const std::string shared_a     = prefix + "attention/query_gate/lora_a";
            sites.query =
                site(shared_a, prefix + "attention/query/lora_b", kHidden, kQuerySize, query_gate);
            sites.gate =
                site(shared_a, prefix + "attention/gate/lora_b", kHidden, kQuerySize, query_gate);
            sites.key           = pair(prefix + "attention/key", kHidden, kKeyValueSize);
            sites.value         = pair(prefix + "attention/value", kHidden, kKeyValueSize);
            sites.output        = pair(prefix + "attention/output", kQuerySize, kHidden);
            sites.shared_expert = shared_expert(prefix);
        } else {
            GdnLayerSites& sites = out.gdn[gdn_index++];
            sites.query_key_value = pair(prefix + "gdn/query_key_value", kHidden, kGdnChannels);
            sites.z               = pair(prefix + "gdn/z", kHidden, kGdnValues);
            sites.a               = pair(prefix + "gdn/a", kHidden, kGdnHeads);
            sites.b               = pair(prefix + "gdn/b", kHidden, kGdnHeads);
            sites.output          = pair(prefix + "gdn/output", kGdnValues, kHidden);
            sites.shared_expert   = shared_expert(prefix);
        }
    }
    if (qsa_index != kQsaLayers || gdn_index != kGdnLayers) {
        throw std::logic_error("qwen4_35b_a3b: LoRA site table layer count mismatch");
    }
    return out;
}

const Qwen4SiteTable& site_table(WeightsProfile weights_profile) {
    static const Qwen4SiteTable groupwise_int = build_site_table();
    switch (weights_profile) {
    case WeightsProfile::GroupwiseInt:
        return groupwise_int;
    }
    throw std::invalid_argument("qwen4_35b_a3b: invalid weights profile");
}

qwen4::LoraSharedExpertWeights bind_shared_expert(runtime::lora::Bank& bank,
                                           const SharedExpertSites& sites) {
    return qwen4::LoraSharedExpertWeights{.gate = bank.site(sites.gate),
                                   .up   = bank.site(sites.up),
                                   .down = bank.site(sites.down)};
}

} // namespace

runtime::lora::PoolSpec lora_pool_spec(WeightsProfile weights_profile) {
    return runtime::lora::PoolSpec{
        .model_id = std::string(Package::model_id),
        .sites    = site_table(weights_profile).table,
        .unserved = {},
        .decision = runtime::lora::DecisionHeadSpec{.hidden      = DecisionConfig::hidden,
                                                    .pointer_dim = DecisionConfig::pointer_dim,
                                                    .readout     = qwen4::kDecisionReadout,
                                                    .delimiters = qwen4::kDecisionDelimiterNames},
        .embedding =
            runtime::lora::EmbeddingHeadSpec{.hidden        = EmbeddingConfig::hidden,
                                             .max_dim       = EmbeddingConfig::max_dim,
                                             .readout       = qwen4::kEmbeddingReadout,
                                             .pooling_token = qwen4::kEmbeddingPoolingToken}};
}

RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank, WeightsProfile weights_profile) {
    const Qwen4SiteTable& table = site_table(weights_profile);
    RuntimeModelView::Lora view;
    static_cast<runtime::lora::BankView&>(view) = bank.view();
    for (std::size_t index = 0; index < kQsaLayers; ++index) {
        const QsaLayerSites& sites = table.qsa[index];
        qwen4::LoraQsaLayerWeights& qsa = view.qsa_layers[index];
        qsa.query                  = bank.site(sites.query);
        qsa.gate                   = bank.site(sites.gate);
        qsa.key                    = bank.site(sites.key);
        qsa.value                  = bank.site(sites.value);
        qsa.output                 = bank.site(sites.output);
        qsa.shared_expert          = bind_shared_expert(bank, sites.shared_expert);
    }
    for (std::size_t index = 0; index < kGdnLayers; ++index) {
        const GdnLayerSites& sites = table.gdn[index];
        qwen4::LoraGdnLayerWeights& gdn = view.gdn_layers[index];
        gdn.query_key_value        = bank.site(sites.query_key_value);
        gdn.z                      = bank.site(sites.z);
        gdn.a                      = bank.site(sites.a);
        gdn.b                      = bank.site(sites.b);
        gdn.output                 = bank.site(sites.output);
        gdn.shared_expert          = bind_shared_expert(bank, sites.shared_expert);
    }
    return view;
}

} // namespace ninfer::targets::qwen4_35b_a3b::detail
