#pragma once

#include <ninfer/targets/qwen4/runtime.h>

#include "core/arena.h"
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

    static constexpr float attention_scale             = kAttentionScale;
    static constexpr float gdn_scale                   = kGdnScale;
    static constexpr std::uint32_t maximum_context     = kQualifiedContext;
    static constexpr bool supports_decisions           = false;
    static constexpr bool supports_lora                = false;

    // rk2v4-e8 fails the runtime quality gate (docs/maintainer/qwen4-35b-a3b-artifact.md §14).
    [[nodiscard]] static constexpr bool qualified_kv_storage(KvCacheStorage storage) noexcept {
        return storage != KvCacheStorage::RK2V4E8;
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

    // Leaf 2, GDN projection/control: x to the raw convolution input qkv [8192,T], the output
    // gate z [4096,T], and FP32 g/beta [32,T].
    static void gdn_input_projection(const Tensor& x, const GdnProjectionWeights& weights,
                                     Tensor& qkv, Tensor& z, Tensor& g, Tensor& beta,
                                     qwen4::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void gdn_output_projection(const Tensor& normalized, const Weight& weight, Tensor& y,
                                      qwen4::TextPhase phase, WorkspaceArena& workspace,
                                      cudaStream_t stream);

    // Leaf 3, post-mixer: router, routed experts and the sigmoid-gated shared expert, written to
    // y. A non-null `route_counts` (device U32 [256]) counts every token's selected experts.
    static void post_mixer(const Tensor& x, const PostMixerWeights& weights, Tensor& y,
                           qwen4::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream,
                           std::uint32_t* route_counts);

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
};

} // namespace ninfer::targets::qwen4_35b_a3b::detail
