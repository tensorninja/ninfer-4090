#pragma once

#include <ninfer/targets/qwen4/runtime.h>

#include "core/arena.h"
#include "ninfer/ops/lora.h"
#include "targets/qwen4_35b_a3b/impl/config.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::qwen4_35b_a3b::detail {

// The package's compile-time Variant of the Qwen4 family runtime: its configuration, populated
// model view and its three leaf families over the package's private payloads. Every leaf writes
// its sublayer output y (BF16 [hidden,T]); the family owns the hyper-connection read and combine.
struct Variant {
    using WeightsProfile             = detail::WeightsProfile;
    using TextConfig                 = detail::TextConfig;
    using ModelView                  = detail::RuntimeModelView;
    using AttentionProjectionWeights = detail::AttentionProjectionPayload;
    using GdnProjectionWeights       = detail::GdnProjectionPayload;
    using PostMixerWeights           = detail::SparseMoePayload;
    using DecisionConfig             = detail::DecisionConfig;

    static constexpr float attention_scale             = kAttentionScale;
    static constexpr float gdn_scale                   = kGdnScale;
    static constexpr std::uint32_t maximum_context     = kQualifiedContext;
    // Decision adapters of the LoRA pool (impl/load/lora_bindings.cpp) serve System One decisions.
    static constexpr bool supports_decisions           = true;
    // The registered LoRA site table is impl/load/lora_bindings.cpp.
    static constexpr bool supports_lora                = true;

    // rk2v4-e8 fails the runtime quality gate (docs/maintainer/qwen4-35b-a3b-artifact.md §14);
    // fq4g32 is not registered for this package.
    [[nodiscard]] static constexpr bool qualified_kv_storage(KvCacheStorage storage) noexcept {
        return storage != KvCacheStorage::RK2V4E8 && storage != KvCacheStorage::FractionalQ4Group32;
    }

    // Leaf 1, attention projection: BF16 x [hidden,T] to query/gate [4096,T], key/value [512,T]
    // and the indexer's projection [640,T] (four query heads, then the raw key).
    static void qsa_projection(const Tensor& x, const AttentionProjectionWeights& weights,
                               Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                               Tensor& index, qwen4::TextPhase phase, WorkspaceArena& workspace,
                               cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight, Tensor& y,
                                            qwen4::TextPhase phase, WorkspaceArena& workspace,
                                            cudaStream_t stream);
    // Leaf 1 with the registered corrections. `lora` holds the query, gate, key and value sites in
    // that order (query and gate read one A plane), or the one output site; any may be inactive.
    // The W8 parents have no fused form, so each correction is added to its materialized BF16
    // output with ops::lora_delta_add after the projection. The indexer projection is no site.
    // `adapter_index` routes columns as ops::lora_delta_add does; a negative entry leaves its
    // columns bit-identical to the uncorrected leaf.
    static void qsa_projection_lora(const Tensor& x, const AttentionProjectionWeights& weights,
                                    const ops::LoraGroup& lora, const Tensor& adapter_index,
                                    Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                    Tensor& index, qwen4::TextPhase phase,
                                    WorkspaceArena& workspace, cudaStream_t stream);
    static void attention_output_projection_lora(const Tensor& attention, const Weight& weight,
                                                 const ops::LoraGroup& lora,
                                                 const Tensor& adapter_index, Tensor& y,
                                                 qwen4::TextPhase phase,
                                                 WorkspaceArena& workspace, cudaStream_t stream);

    // Leaf 2, GDN projection/control: x to the raw convolution input qkv [8192,T], the output
    // gate z [4096,T], and FP32 g/beta [32,T].
    static void gdn_input_projection(const Tensor& x, const GdnProjectionWeights& weights,
                                     Tensor& qkv, Tensor& z, Tensor& g, Tensor& beta,
                                     qwen4::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void gdn_output_projection(const Tensor& normalized, const Weight& weight, Tensor& y,
                                      qwen4::TextPhase phase, WorkspaceArena& workspace,
                                      cudaStream_t stream);
    // Leaf 2 with the registered corrections. `input` holds the qkv and z sites, added to the
    // materialized projection with ops::lora_delta_add before the family's convolution reads qkv;
    // `control` holds the a and b sites, added in FP32 inside gdn_gating_proj's LoRA form before
    // softplus and sigmoid. Either group may be empty (site_count zero).
    static void gdn_input_projection_lora(const Tensor& x, const GdnProjectionWeights& weights,
                                          const ops::LoraGroup& input,
                                          const ops::LoraGroup& control,
                                          const Tensor& adapter_index, Tensor& qkv, Tensor& z,
                                          Tensor& g, Tensor& beta, qwen4::TextPhase phase,
                                          WorkspaceArena& workspace, cudaStream_t stream);
    // gdn_output_projection with the registered output site, as attention_output_projection_lora.
    static void gdn_output_projection_lora(const Tensor& normalized, const Weight& weight,
                                           const ops::LoraGroup& lora, const Tensor& adapter_index,
                                           Tensor& y, qwen4::TextPhase phase,
                                           WorkspaceArena& workspace, cudaStream_t stream);

    // Leaf 3, post-mixer: router, routed experts and the sigmoid-gated shared expert, written to
    // y. A non-null `route_counts` (device U32 [256]) counts every token's selected experts.
    static void post_mixer(const Tensor& x, const PostMixerWeights& weights, Tensor& y,
                           qwen4::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream,
                           std::uint32_t* route_counts, std::int32_t* host_ids = nullptr);
    // Leaf 3 with the shared expert's registered corrections: `shared_expert` holds the gate, up
    // and down sites in that order (any may be inactive), applied by sparse_moe's LoRA form - gate
    // and up before SwiGLU, down before the sigmoid shared gate. Routed experts and the router
    // take no correction.
    static void post_mixer_lora(const Tensor& x, const PostMixerWeights& weights,
                                const ops::LoraGroup& shared_expert, const Tensor& adapter_index,
                                Tensor& y, qwen4::TextPhase phase, WorkspaceArena& workspace,
                                cudaStream_t stream, std::uint32_t* route_counts,
                                std::int32_t* host_ids = nullptr);

    [[nodiscard]] static std::size_t qsa_projection_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                                             std::int32_t first,
                                                                             std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_output_projection_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                         std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_input_projection_workspace_capacity_bytes(qwen4::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_output_projection_workspace_capacity_bytes(qwen4::TextPhase phase, std::int32_t first,
                                                   std::int32_t last);
    [[nodiscard]] static std::size_t post_mixer_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                                         std::int32_t first,
                                                                         std::int32_t last);

    // Capacities of the LoRA leaves for every T in [first, last] at leading rank `rank`; each
    // covers the uncorrected leaf, which a call without an active site takes.
    [[nodiscard]] static std::size_t
    qsa_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase, std::int32_t rank,
                                                 std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_output_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase,
                                                              std::int32_t rank, std::int32_t first,
                                                              std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_input_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase, std::int32_t rank,
                                                       std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_output_projection_lora_workspace_capacity_bytes(qwen4::TextPhase phase, std::int32_t rank,
                                                        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    post_mixer_lora_workspace_capacity_bytes(qwen4::TextPhase phase, std::int32_t rank,
                                             std::int32_t first, std::int32_t last);
};

} // namespace ninfer::targets::qwen4_35b_a3b::detail
