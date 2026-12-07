#pragma once

// The Qwen-VL Vision encoder: the backbone and patch merger over one prompt item, producing BF16
// [OutHidden, merged tokens] embeddings, and the prefill session that encodes a prompt's items as
// its chunks reach them. OutHidden is the text hidden size of the family that consumes them.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "runtime/contract/transient_region.h"
#include "targets/qwen_vl/prompt.h"
#include "targets/qwen_vl/vision_control.h"
#include "targets/qwen_vl/vision_weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::qwen_vl {

struct VisionItemView {
    std::span<const float> patches;
    const VisionItemControl* control = nullptr;
};

template <int OutHidden>
class VisionEncoder {
public:
    static constexpr int out_hidden = OutHidden;

    VisionEncoder(DeviceContext& device, const VisionWeights& vision);

    [[nodiscard]] static std::size_t output_transient_bytes(std::size_t merged_tokens);
    [[nodiscard]] static std::size_t workspace_bytes(const VisionItemControl& item);
    [[nodiscard]] static std::size_t workspace_capacity_bytes(std::uint32_t max_merged_tokens,
                                                              std::uint32_t max_segments);
    void encode(const VisionItemView& item, Tensor& output, WorkspaceArena& workspace) const;

private:
    struct BlockW {
        const Tensor* norm1_weight    = nullptr;
        const Tensor* norm1_bias      = nullptr;
        const Weight* qkv             = nullptr;
        const Tensor* qkv_bias        = nullptr;
        const Weight* projection      = nullptr;
        const Tensor* projection_bias = nullptr;
        const Tensor* norm2_weight    = nullptr;
        const Tensor* norm2_bias      = nullptr;
        const Weight* fc1             = nullptr;
        const Tensor* fc1_bias        = nullptr;
        const Weight* fc2             = nullptr;
        const Tensor* fc2_bias        = nullptr;
    };

    struct MergerW {
        const Tensor* norm_weight = nullptr;
        const Tensor* norm_bias   = nullptr;
        const Weight* fc1         = nullptr;
        const Tensor* fc1_bias    = nullptr;
        const Weight* fc2         = nullptr;
        const Tensor* fc2_bias    = nullptr;
    };

    DeviceContext& ctx_;
    const Weight* patch_embed_      = nullptr;
    const Tensor* patch_embed_bias_ = nullptr;
    const Tensor* position_embed_   = nullptr;
    std::array<BlockW, VisionBackboneConfig::layers> blocks_{};
    MergerW merger_{};
};

// The prompt tokens [begin, end) that consume Vision item `item_index`'s embeddings.
struct VisionUseSpan {
    std::uint32_t begin      = 0;
    std::uint32_t end        = 0;
    std::uint32_t item_index = 0;
};

struct VisionPrefillPlan {
    std::shared_ptr<const VisionControl> control;
    std::vector<VisionUseSpan> uses;
};

struct VisionChunk {
    std::int32_t length              = 0;
    const VisionItemControl* control = nullptr;
    Tensor embeddings;
};

template <int OutHidden>
class VisionPrefillSession {
public:
    VisionPrefillSession(DeviceContext& device, const VisionWeights& vision,
                         WorkspaceArena& workspace, PromptData& prompt,
                         const VisionPrefillPlan& plan, runtime::TransientRegion transient);

    // The next prefill chunk from `begin`: at most `nominal_length` tokens, cut so it overlaps at
    // most one item's run, whose embeddings it encodes into the output transient on first use.
    [[nodiscard]] VisionChunk prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length);
    [[nodiscard]] bool release_consumed_media_payload() noexcept;
    [[nodiscard]] double elapsed_seconds() const;

private:
    DeviceContext& device_;
    WorkspaceArena& workspace_;
    PromptData& prompt_;
    const VisionPrefillPlan& plan_;
    runtime::TransientRegion transient_;
    VisionEncoder<OutHidden> encoder_;
    std::optional<std::uint32_t> active_item_;
    std::uint32_t final_item_ = 0;
    bool final_item_encoded_  = false;
    bool payload_released_    = false;
    std::vector<CudaEventTimer> timers_;
};

// The Qwen3.8-27B and Qwen3.6-35B-A3B text widths.
extern template class VisionEncoder<5120>;
extern template class VisionEncoder<2048>;
extern template class VisionPrefillSession<5120>;
extern template class VisionPrefillSession<2048>;

} // namespace ninfer::targets::qwen_vl
