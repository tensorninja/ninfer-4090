#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/sparse_moe.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b::detail {
namespace {

// Every Qwen4 Text projection runs A16 in both phases: the registered W8/BF16 problems have no
// qualified A8 route, so Prefill admits nothing coarser than Verify.
constexpr ops::LinearPolicy kPolicy = ops::LinearPolicy::A16Only;

void validate_token_interval(std::int32_t first, std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("invalid Qwen4 leaf token interval");
    }
}

// Adds `lora`'s corrections of `x` to the materialized outputs, one destination per site.
template <std::size_t Sites>
void add_corrections(const Tensor& x, const ops::LoraGroup& lora, const Tensor& adapter_index,
                     const std::array<Tensor*, Sites>& destinations, WorkspaceArena& workspace,
                     cudaStream_t stream) {
    if (lora.site_count == 0) { return; }
    if (lora.site_count != static_cast<std::int32_t>(Sites)) {
        throw std::invalid_argument("Qwen4 LoRA leaf: the group does not carry the leaf's sites");
    }
    ops::lora_delta_add(x, lora, adapter_index, destinations, workspace, stream);
}

} // namespace

void Variant::qsa_projection(const Tensor& x, const AttentionProjectionWeights& weights,
                             Tensor& query, Tensor& gate, Tensor& key, Tensor& value, Tensor& index,
                             qwen4::TextPhase, WorkspaceArena& workspace, cudaStream_t stream) {
    ops::attn_input_proj(x, weights.query_key_gate_value, query, gate, key, value, kPolicy,
                         workspace, stream);
    ops::linear(x, weights.index, index, kPolicy, workspace, stream);
}

void Variant::attention_output_projection(const Tensor& attention, const Weight& weight, Tensor& y,
                                          qwen4::TextPhase, WorkspaceArena& workspace,
                                          cudaStream_t stream) {
    ops::linear(attention, weight, y, kPolicy, workspace, stream);
}

void Variant::gdn_input_projection(const Tensor& x, const GdnProjectionWeights& weights,
                                   Tensor& qkv, Tensor& z, Tensor& g, Tensor& beta,
                                   qwen4::TextPhase, WorkspaceArena& workspace,
                                   cudaStream_t stream) {
    ops::gdn_input_proj(x, weights.query_key_value_z, qkv, z, kPolicy, workspace, stream);
    ops::gdn_gating_proj(x, weights.a_b_projection, weights.a_log, weights.dt_bias, workspace, g,
                         beta, stream);
}

void Variant::gdn_output_projection(const Tensor& normalized, const Weight& weight, Tensor& y,
                                    qwen4::TextPhase, WorkspaceArena& workspace,
                                    cudaStream_t stream) {
    ops::linear(normalized, weight, y, kPolicy, workspace, stream);
}

void Variant::post_mixer(const Tensor& x, const PostMixerWeights& weights, Tensor& y,
                         qwen4::TextPhase, WorkspaceArena& workspace, cudaStream_t stream,
                         std::uint32_t* route_counts, std::int32_t* host_ids) {
    ops::sparse_moe(x, weights.op, ops::SparseMoeEpilogue::Write, y, workspace, stream,
                    route_counts, host_ids);
}

void Variant::qsa_projection_lora(const Tensor& x, const AttentionProjectionWeights& weights,
                                  const ops::LoraGroup& lora, const Tensor& adapter_index,
                                  Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                  Tensor& index, qwen4::TextPhase phase, WorkspaceArena& workspace,
                                  cudaStream_t stream) {
    qsa_projection(x, weights, query, gate, key, value, index, phase, workspace, stream);
    add_corrections<4>(x, lora, adapter_index, {&query, &gate, &key, &value}, workspace, stream);
}

void Variant::attention_output_projection_lora(const Tensor& attention, const Weight& weight,
                                               const ops::LoraGroup& lora,
                                               const Tensor& adapter_index, Tensor& y,
                                               qwen4::TextPhase phase, WorkspaceArena& workspace,
                                               cudaStream_t stream) {
    attention_output_projection(attention, weight, y, phase, workspace, stream);
    add_corrections<1>(attention, lora, adapter_index, {&y}, workspace, stream);
}

void Variant::gdn_input_projection_lora(const Tensor& x, const GdnProjectionWeights& weights,
                                        const ops::LoraGroup& input, const ops::LoraGroup& control,
                                        const Tensor& adapter_index, Tensor& qkv, Tensor& z,
                                        Tensor& g, Tensor& beta, qwen4::TextPhase,
                                        WorkspaceArena& workspace, cudaStream_t stream) {
    ops::gdn_input_proj(x, weights.query_key_value_z, qkv, z, kPolicy, workspace, stream);
    add_corrections<2>(x, input, adapter_index, {&qkv, &z}, workspace, stream);
    if (control.site_count == 0) {
        ops::gdn_gating_proj(x, weights.a_b_projection, weights.a_log, weights.dt_bias, workspace,
                             g, beta, stream);
    } else {
        ops::gdn_gating_proj(x, weights.a_b_projection,
                             ops::GdnGatingLora{.group = control, .adapter_index = adapter_index},
                             weights.a_log, weights.dt_bias, workspace, g, beta, stream);
    }
}

void Variant::gdn_output_projection_lora(const Tensor& normalized, const Weight& weight,
                                         const ops::LoraGroup& lora, const Tensor& adapter_index,
                                         Tensor& y, qwen4::TextPhase phase,
                                         WorkspaceArena& workspace, cudaStream_t stream) {
    gdn_output_projection(normalized, weight, y, phase, workspace, stream);
    add_corrections<1>(normalized, lora, adapter_index, {&y}, workspace, stream);
}

void Variant::post_mixer_lora(const Tensor& x, const PostMixerWeights& weights,
                              const ops::LoraGroup& shared_expert, const Tensor& adapter_index,
                              Tensor& y, qwen4::TextPhase, WorkspaceArena& workspace,
                              cudaStream_t stream, std::uint32_t* route_counts,
                              std::int32_t* host_ids) {
    ops::sparse_moe(x, weights.op, ops::SparseMoeSharedLora{shared_expert, adapter_index},
                    ops::SparseMoeEpilogue::Write, y, workspace, stream, route_counts, host_ids);
}

std::size_t Variant::qsa_projection_workspace_capacity_bytes(qwen4::TextPhase, std::int32_t first,
                                                             std::int32_t last) {
    validate_token_interval(first, last);
    return std::max(ops::attn_input_proj_workspace_capacity_bytes(
                        QType::W8G32_F16S, TextConfig::qkgv_rows, TextConfig::hidden, kPolicy,
                        first, last),
                    ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, TextConfig::index_rows,
                                                         TextConfig::hidden, kPolicy, first, last));
}

std::size_t Variant::attention_output_projection_workspace_capacity_bytes(qwen4::TextPhase,
                                                                          std::int32_t first,
                                                                          std::int32_t last) {
    validate_token_interval(first, last);
    return ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, TextConfig::hidden,
                                                TextConfig::query_size, kPolicy, first, last);
}

std::size_t Variant::gdn_input_projection_workspace_capacity_bytes(qwen4::TextPhase,
                                                                   std::int32_t first,
                                                                   std::int32_t last) {
    validate_token_interval(first, last);
    return std::max(ops::gdn_input_proj_workspace_capacity_bytes(QType::W8G32_F16S,
                                                                 TextConfig::qkvz_rows,
                                                                 TextConfig::hidden, kPolicy,
                                                                 first, last),
                    ops::gdn_gating_proj_workspace_capacity_bytes(TextConfig::gdn_v_heads,
                                                                  TextConfig::hidden, first, last));
}

std::size_t Variant::gdn_output_projection_workspace_capacity_bytes(qwen4::TextPhase,
                                                                    std::int32_t first,
                                                                    std::int32_t last) {
    validate_token_interval(first, last);
    return ops::linear_workspace_capacity_bytes(QType::W8G32_F16S, TextConfig::hidden,
                                                TextConfig::value_dim, kPolicy, first, last);
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(qwen4::TextPhase, std::int32_t first,
                                                         std::int32_t last) {
    validate_token_interval(first, last);
    return ops::sparse_moe_workspace_capacity_bytes(QType::NL4B256_F16S, QType::Q5G64_F16S, first,
                                                    last);
}

// Each LoRA leaf runs its uncorrected leaf, then its corrections in a separate workspace scope.
std::size_t Variant::qsa_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                                  std::int32_t rank,
                                                                  std::int32_t first,
                                                                  std::int32_t last) {
    return std::max(qsa_projection_workspace_capacity_bytes(phase, first, last),
                    ops::lora_delta_add_workspace_capacity_bytes(rank, 4, first, last));
}

std::size_t Variant::attention_output_projection_lora_workspace_capacity_bytes(
    qwen4::TextPhase phase, std::int32_t rank, std::int32_t first, std::int32_t last) {
    return std::max(attention_output_projection_workspace_capacity_bytes(phase, first, last),
                    ops::lora_delta_add_workspace_capacity_bytes(rank, 1, first, last));
}

std::size_t Variant::gdn_input_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                                        std::int32_t rank,
                                                                        std::int32_t first,
                                                                        std::int32_t last) {
    return std::max({gdn_input_projection_workspace_capacity_bytes(phase, first, last),
                     ops::lora_delta_add_workspace_capacity_bytes(rank, 2, first, last),
                     ops::gdn_gating_proj_lora_workspace_capacity_bytes(
                         TextConfig::gdn_v_heads, TextConfig::hidden, rank, first, last)});
}

std::size_t Variant::gdn_output_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                                         std::int32_t rank,
                                                                         std::int32_t first,
                                                                         std::int32_t last) {
    return std::max(gdn_output_projection_workspace_capacity_bytes(phase, first, last),
                    ops::lora_delta_add_workspace_capacity_bytes(rank, 1, first, last));
}

std::size_t Variant::post_mixer_lora_workspace_capacity_bytes(qwen4::TextPhase, std::int32_t rank,
                                                              std::int32_t first,
                                                              std::int32_t last) {
    validate_token_interval(first, last);
    return ops::sparse_moe_lora_workspace_capacity_bytes(QType::NL4B256_F16S, QType::Q5G64_F16S,
                                                         rank, first, last);
}

} // namespace ninfer::targets::qwen4_35b_a3b::detail
