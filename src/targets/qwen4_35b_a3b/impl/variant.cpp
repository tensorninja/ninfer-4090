#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/sparse_moe.h"

#include <algorithm>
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
                         std::uint32_t* route_counts) {
    ops::sparse_moe(x, weights.op, ops::SparseMoeEpilogue::Write, y, workspace, stream,
                    route_counts);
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

} // namespace ninfer::targets::qwen4_35b_a3b::detail
