#include "ops/launcher/lora_delta.h"

#include "core/device.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/lora_delta.cuh"

namespace ninfer::ops::detail {
namespace {
template <int Rank>
void launch(const LoraLaunchParams& p, int rows, int tokens, bool packed, cudaStream_t stream) {
    constexpr int rows_per_cta = kExpandThreads / (Rank / 4);
    for_each_token_slice(tokens, 1, [&](int first, int count) {
        const dim3 down(Rank, count, p.site_count),
            up((rows - 1) / rows_per_cta + 1, count, p.site_count);
        if (tokens >= 16) {
            const dim3 grid(1, (count + kShrinkTokens - 1) / kShrinkTokens, p.site_count);
            const dim3 block(kShrinkThreads, kShrinkTokens);
            if (packed)
                lora_shrink_tile<Rank, true><<<grid, block, 0, stream>>>(p, first, first + count);
            else
                lora_shrink_tile<Rank, false><<<grid, block, 0, stream>>>(p, first, first + count);
        } else if (packed)
            lora_shrink<Rank, true><<<down, kShrinkThreads, 0, stream>>>(p, first);
        else
            lora_shrink<Rank, false><<<down, kShrinkThreads, 0, stream>>>(p, first);
        CUDA_CHECK(cudaGetLastError());
        if (packed)
            lora_expand<Rank, true><<<up, kExpandThreads, 0, stream>>>(p, first);
        else
            lora_expand<Rank, false><<<up, kExpandThreads, 0, stream>>>(p, first);
        CUDA_CHECK(cudaGetLastError());
    });
}
} // namespace

void lora_delta_add_launch(std::span<const Tensor> inputs, const LoraGroup& group,
                           const Tensor& adapter_index, std::span<Tensor* const> destinations,
                           float* temp, cudaStream_t stream) {
    const int tokens = inputs.front().ne[1];
    LoraLaunchParams p{};
    p.adapters       = static_cast<const int*>(adapter_index.data);
    p.adapter_stride = adapter_index.ne[0] == 1 ? 0 : tokens / adapter_index.ne[0];
    p.site_count     = group.site_count;
    p.temp           = temp;
    p.b_row          = group.stored_rank;
    int rows         = 0;
    bool packed      = true;
    for (int i = 0; i < p.site_count; ++i) {
        const auto& s = group.sites[i];
        if (!s.a || !s.b) continue;
        const auto* x = inputs[inputs.size() == 1 ? 0 : i].data;
        p.sites[i]    = {static_cast<const __nv_bfloat16*>(x),
                         static_cast<const __nv_bfloat16*>(s.a),
                         static_cast<const __nv_bfloat16*>(s.b),
                         static_cast<__nv_bfloat16*>(destinations[i]->data),
                         static_cast<std::int64_t>(s.a_adapter_stride / 2),
                         static_cast<std::int64_t>(s.b_adapter_stride / 2),
                         s.n,
                         s.k};
        rows          = std::max(rows, s.n);
        packed &= s.k % 8 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
                  reinterpret_cast<std::uintptr_t>(s.a) % 16 == 0 &&
                  reinterpret_cast<std::uintptr_t>(s.b) % 8 == 0 &&
                  (group.adapter_count == 1 ||
                   (s.a_adapter_stride % 16 == 0 && s.b_adapter_stride % 8 == 0));
    }
    switch (group.rank) {
    case 8:
        return launch<8>(p, rows, tokens, packed, stream);
    case 16:
        return launch<16>(p, rows, tokens, packed, stream);
    case 32:
        return launch<32>(p, rows, tokens, packed, stream);
    case 64:
        return launch<64>(p, rows, tokens, packed, stream);
    default:
        throw std::invalid_argument("lora_delta_add: unregistered bank rank");
    }
}
} // namespace ninfer::ops::detail
