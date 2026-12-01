#include "ops/launcher/lora_delta.h"

#include "core/device.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/lora_delta.cuh"

namespace ninfer::ops::detail {
namespace {

struct Plan {
    LoraLaunchParams params{};
    int rows             = 0;
    int active           = 0; // sites with both planes
    std::int64_t columns = 0; // sum of the active sites' K
    bool packed          = true;
};

Plan make_plan(std::span<const Tensor> inputs, const LoraGroup& group, const Tensor& adapter_index,
               std::span<Tensor* const> destinations, float* temp) {
    const int tokens = inputs.front().ne[1];
    Plan plan;
    LoraLaunchParams& p = plan.params;
    p.adapters          = static_cast<const int*>(adapter_index.data);
    p.adapter_stride    = adapter_index.ne[0] == 1 ? 0 : tokens / adapter_index.ne[0];
    p.site_count        = group.site_count;
    p.temp              = temp;
    p.b_row             = group.stored_rank;
    for (int i = 0; i < p.site_count; ++i) {
        const auto& s = group.sites[i];
        if (!s.a || !s.b) continue;
        const auto* x = inputs[inputs.size() == 1 ? 0 : i].data;
        auto* destination =
            destinations.empty() ? nullptr : static_cast<__nv_bfloat16*>(destinations[i]->data);
        p.sites[i] = {static_cast<const __nv_bfloat16*>(x),
                      static_cast<const __nv_bfloat16*>(s.a),
                      static_cast<const __nv_bfloat16*>(s.b),
                      destination,
                      static_cast<std::int64_t>(s.a_adapter_stride / 2),
                      static_cast<std::int64_t>(s.b_adapter_stride / 2),
                      s.n,
                      s.k};
        plan.rows  = std::max(plan.rows, s.n);
        ++plan.active;
        plan.columns += s.k;
        plan.packed &= s.k % 8 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
                       reinterpret_cast<std::uintptr_t>(s.a) % 16 == 0 &&
                       reinterpret_cast<std::uintptr_t>(s.b) % 8 == 0 &&
                       (group.adapter_count == 1 ||
                        (s.a_adapter_stride % 16 == 0 && s.b_adapter_stride % 8 == 0));
    }
    return plan;
}

template <int Rank, int Groups, int Warps>
void shrink_block(const LoraLaunchParams& p, int first, int count, cudaStream_t stream) {
    using Shape = ShrinkBlockShape<Rank, Groups, Warps>;
    const dim3 grid((count + Shape::columns - 1) / Shape::columns, Shape::grid_ranks, p.site_count);
    lora_shrink_block<Rank, Groups, Warps>
        <<<grid, Shape::threads, 0, stream>>>(p, first, first + count);
}

// Every kernel evaluates the same reduction tree, so the choice below changes only the speed. The
// narrow kernel suits little work and unaligned planes. The blocked kernel covers fewer K-lane
// groups per warp, and so more warps, while the call has few outputs, and widens its CTA tile as
// they grow to cut the L2 traffic that limits it.
template <int Rank>
void shrink(const Plan& plan, int tokens, int first, int count, cudaStream_t stream) {
    const LoraLaunchParams& p  = plan.params;
    const std::int64_t outputs = static_cast<std::int64_t>(tokens) * Rank * plan.active;
    if (!plan.packed || static_cast<std::int64_t>(tokens) * Rank * plan.columns <= 1024 * 5120) {
        const dim3 down(Rank, count, p.site_count);
        if (plan.packed)
            lora_shrink<Rank, true><<<down, kShrinkThreads, 0, stream>>>(p, first);
        else
            lora_shrink<Rank, false><<<down, kShrinkThreads, 0, stream>>>(p, first);
    } else if (outputs <= 8192) {
        shrink_block<Rank, 1, 8>(p, first, count, stream);
    } else if (outputs <= 16384) {
        shrink_block<Rank, 2, 8>(p, first, count, stream);
    } else if (outputs <= 32768) {
        shrink_block<Rank, 4, 8>(p, first, count, stream);
    } else {
        shrink_block<Rank, 8, 16>(p, first, count, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int Rank>
void launch(const Plan& plan, int tokens, bool expand, cudaStream_t stream) {
    constexpr int rows_per_cta = kExpandThreads / (Rank / 4);
    const LoraLaunchParams& p  = plan.params;
    for_each_token_slice(tokens, 1, [&](int first, int count) {
        shrink<Rank>(plan, tokens, first, count, stream);
        if (!expand) return;
        const dim3 up((plan.rows - 1) / rows_per_cta + 1, count, p.site_count);
        if (plan.packed)
            lora_expand<Rank, true><<<up, kExpandThreads, 0, stream>>>(p, first);
        else
            lora_expand<Rank, false><<<up, kExpandThreads, 0, stream>>>(p, first);
        CUDA_CHECK(cudaGetLastError());
    });
}

void dispatch(const Plan& plan, int rank, int tokens, bool expand, cudaStream_t stream) {
    switch (rank) {
    case 8:
        return launch<8>(plan, tokens, expand, stream);
    case 16:
        return launch<16>(plan, tokens, expand, stream);
    case 32:
        return launch<32>(plan, tokens, expand, stream);
    case 64:
        return launch<64>(plan, tokens, expand, stream);
    default:
        throw std::invalid_argument("lora_delta_add: unregistered bank rank");
    }
}

} // namespace

void lora_delta_add_launch(std::span<const Tensor> inputs, const LoraGroup& group,
                           const Tensor& adapter_index, std::span<Tensor* const> destinations,
                           float* temp, cudaStream_t stream) {
    const Plan plan = make_plan(inputs, group, adapter_index, destinations, temp);
    dispatch(plan, group.rank, inputs.front().ne[1], true, stream);
}

void lora_shrink_launch(std::span<const Tensor> inputs, const LoraGroup& group,
                        const Tensor& adapter_index, float* temp, cudaStream_t stream) {
    const Plan plan = make_plan(inputs, group, adapter_index, {}, temp);
    dispatch(plan, group.rank, inputs.front().ne[1], false, stream);
}

} // namespace ninfer::ops::detail
