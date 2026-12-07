#pragma once

#include <ninfer/targets/inkling2/leaf_calls.h>

#include "core/arena.h"
#include "targets/inkling2_mini/impl/load/bindings.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <span>

namespace ninfer::targets::inkling2_mini::detail {

// The package's compile-time Variant of the Inkling2 family runtime: its configuration, populated
// model view and the three leaf families (leaves.cpp), all over the package's private payloads.
struct Variant : LeafTypes {
    using ModelView = RuntimeModelView;

    static constexpr bool supports_decisions = true;

    static void project_attention(const SlidingProjectionPayload& weights, const Tensor& q_input,
                                  const Tensor& k_input, const Tensor& v_input,
                                  inkling2::AttentionProjections& out, cudaStream_t stream);
    static void project_attention(const GlobalProjectionPayload& weights, const Tensor& q_input,
                                  const Tensor& k_input, const Tensor& v_input,
                                  inkling2::AttentionProjections& out, cudaStream_t stream);
    // BF16 [query_size,T] gated attention output to BF16 [hidden,T].
    static void project_output(const SlidingProjectionPayload& weights, const Tensor& attention,
                               Tensor& out, cudaStream_t stream);
    static void project_output(const GlobalProjectionPayload& weights, const Tensor& attention,
                               Tensor& out, cudaStream_t stream);
    // L2 prefetches of the weights the two projections stream, for the family's decode schedule.
    static void prefetch_attention_input(const SlidingProjectionPayload& weights,
                                         cudaStream_t stream);
    static void prefetch_attention_input(const GlobalProjectionPayload& weights,
                                         cudaStream_t stream);
    static void prefetch_attention_output(const SlidingProjectionPayload& weights,
                                          cudaStream_t stream);
    static void prefetch_attention_output(const GlobalProjectionPayload& weights,
                                          cudaStream_t stream);

    static void blend(const LoopControllerPayload& weights,
                      std::span<const inkling2::ControllerStreamCall> streams, Tensor& sync,
                      cudaStream_t stream);

    // Router plus block-scaled experts: BF16 [hidden,T] to BF16 [hidden,T], with the routed expert
    // LoRA of `lora` when present. `lora_rank` zero sizes the call without LoRA. A non-null
    // `route_counts` (device U32 [experts]) counts every token's selected experts.
    [[nodiscard]] static std::size_t post_mixer_workspace_bytes(int max_tokens, int lora_rank);
    static void post_mixer(const PostMixerPayload& weights, const Tensor& x, Tensor& out,
                           const inkling2::ExpertLoraCall* lora, std::uint32_t* route_counts,
                           WorkspaceArena& workspace, cudaStream_t stream);
};

} // namespace ninfer::targets::inkling2_mini::detail
