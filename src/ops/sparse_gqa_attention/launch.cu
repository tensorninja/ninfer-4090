// ninfer::ops - sparse_gqa_attention plan, append, union and merge launchers.
#include "ops/sparse_gqa_attention/kernels.cuh"

#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kListEntries   = sparse_gqa::kMaxGroups + 1; // selection plus tail group
constexpr std::int32_t kMaximumSplits       = 128;
constexpr std::int32_t kMinimumSplitEntries = 32;
constexpr int kUnionSmemLimit               = 96 * 1024;

std::int32_t div_up_i32(std::int32_t a, std::int32_t b) { return (a + b - 1) / b; }

std::int32_t multiprocessor_count() {
    static const std::int32_t count = [] {
        int device = 0;
        int value  = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        return value;
    }();
    return count;
}

} // namespace

SparseGqaPlan sparse_gqa_plan(std::int32_t batch_size, std::int32_t width) {
    SparseGqaPlan plan;
    if (width == 1) {
        plan.queries_per_tile = 1;
        plan.direct           = true;
        plan.entry_capacity   = kListEntries;
    } else {
        plan.queries_per_tile = width <= 2 ? 2 : (width <= 4 ? 4 : 8);
        plan.direct           = false;
        plan.entry_capacity   = plan.queries_per_tile * kListEntries;
    }
    plan.tiles_per_row = div_up_i32(width, plan.queries_per_tile);
    // Split the entry lists until the grid covers one wave (one CTA per SM fits its shared
    // memory), keeping at least kMinimumSplitEntries entries per split so the cp.async pipeline
    // and the merge stay amortized. Each split's share is a whole number of eight-entry stages.
    const std::int32_t ctas   = batch_size * plan.tiles_per_row * sparse_gqa::kKVHeads;
    const std::int32_t target = std::clamp(multiprocessor_count() / ctas, 1, kMaximumSplits);
    const std::int32_t entries = std::max(
        kMinimumSplitEntries,
        div_up_i32(div_up_i32(plan.entry_capacity, target), sparse_gqa::kStageEntries) *
            sparse_gqa::kStageEntries);
    plan.splits = div_up_i32(plan.entry_capacity, entries);
    return plan;
}

// Convert branch rows once, in the same basis as the FP16 cache-side MMA. This
// is not a cache append: do not quantize the branch or touch a shared page.
template <bool Rotate>
__global__ void local_operands(const __nv_bfloat16* k, const __nv_bfloat16* v, __half* ko,
                               __half* vo) {
    int64_t i = int64_t(blockIdx.x) * 512 + (threadIdx.x / 32) * 64 + threadIdx.x % 32;
    float k0 = k[i], k1 = k[i + 32], v0 = v[i], v1 = v[i + 32];
    if constexpr (Rotate) {
        gqa_kv_hadamard64(k0, k1);
        gqa_kv_hadamard64(v0, v1);
    }
    ko[i]      = __float2half(k0);
    ko[i + 32] = __float2half(k1);
    vo[i]      = __float2half(v0);
    vo[i + 32] = __float2half(v1);
}

void sparse_gqa_branch_launch(SparseGqaCodec codec, SparseGqaBranch args, const Tensor& k,
                              const Tensor& v, cudaStream_t stream) {
    if (codec != SparseGqaCodec::Bf16) {
        auto pack = [&]<bool Rotate>() {
            local_operands<Rotate><<<args.width, 256, 0, stream>>>(
                (const __nv_bfloat16*)k.data, (const __nv_bfloat16*)v.data, (__half*)args.local_k,
                (__half*)args.local_v);
        };
        if (codec == SparseGqaCodec::Int8)
            pack.template operator()<false>();
        else
            pack.template operator()<true>();
        CUDA_CHECK(cudaGetLastError());
    }
    auto launch = [&]<SparseGqaCodec C>() {
        constexpr int bytes = sparse_gqa::attention_smem_bytes<C, 1>();
        auto* kernel        = sparse_gqa::sgqa_attention_kernel<C, 1, SparseGqaBranch>;
        static const auto attr =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        CUDA_CHECK(attr);
        kernel<<<dim3(args.width, 2), sparse_gqa::kThreads, bytes, stream>>>(args, args.width, 1,
                                                                             0);
        CUDA_CHECK(cudaGetLastError());
    };
    switch (codec) {
    case SparseGqaCodec::Bf16:
        launch.template operator()<SparseGqaCodec::Bf16>();
        break;
    case SparseGqaCodec::Int8:
        launch.template operator()<SparseGqaCodec::Int8>();
        break;
    case SparseGqaCodec::Rk8v4:
        launch.template operator()<SparseGqaCodec::Rk8v4>();
        break;
    case SparseGqaCodec::Rk4v4:
        launch.template operator()<SparseGqaCodec::Rk4v4>();
        break;
    case SparseGqaCodec::Rk2v4E8:
        launch.template operator()<SparseGqaCodec::Rk2v4E8>();
        break;
    }
}

void sparse_gqa_append_launch(const Tensor& k, const Tensor& v, const SparseGqaArguments& args,
                              PagedKVBatchLayerView cache, SparseGqaCodec codec,
                              cudaStream_t stream) {
    const std::int64_t threads =
        static_cast<std::int64_t>(args.width) * args.batch * sparse_gqa::kKVHeads * 4 * 32;
    const dim3 grid(static_cast<unsigned>((threads + sparse_gqa::kThreads - 1) / sparse_gqa::kThreads));
    const auto* kp = static_cast<const __nv_bfloat16*>(k.data);
    const auto* vp = static_cast<const __nv_bfloat16*>(v.data);
    const auto launch = [&]<SparseGqaCodec C>() {
        sparse_gqa::sgqa_append_kernel<C><<<grid, sparse_gqa::kThreads, 0, stream>>>(
            kp, vp, args, cache.k_pages.data, cache.v_pages.data, cache.k_scale_pages.data,
            cache.v_scale_pages.data);
    };
    switch (codec) {
    case SparseGqaCodec::Bf16: launch.template operator()<SparseGqaCodec::Bf16>(); break;
    case SparseGqaCodec::Int8: launch.template operator()<SparseGqaCodec::Int8>(); break;
    case SparseGqaCodec::Rk8v4: launch.template operator()<SparseGqaCodec::Rk8v4>(); break;
    case SparseGqaCodec::Rk4v4: launch.template operator()<SparseGqaCodec::Rk4v4>(); break;
    case SparseGqaCodec::Rk2v4E8: launch.template operator()<SparseGqaCodec::Rk2v4E8>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void sparse_gqa_union_launch(const SparseGqaPlan& plan, const SparseGqaArguments& args,
                             std::int32_t group_capacity, cudaStream_t stream) {
    const int words = group_capacity / 32 + 1;
    const int bytes = words * 8 + plan.entry_capacity * 4;
    if (bytes > kUnionSmemLimit) {
        throw std::invalid_argument("sparse_gqa_attention: KV row capacity exceeds the union limit");
    }
    const auto launch = [&]<int Qt>() {
        auto* kernel = sparse_gqa::sgqa_union_kernel<Qt>;
        static const cudaError_t attribute = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kUnionSmemLimit);
        CUDA_CHECK(attribute);
        kernel<<<plan.tiles_per_row * args.batch, 256, bytes, stream>>>(
            args, plan.tiles_per_row, plan.entry_capacity, words);
        CUDA_CHECK(cudaGetLastError());
    };
    switch (plan.queries_per_tile) {
    case 2: launch.template operator()<2>(); break;
    case 4: launch.template operator()<4>(); break;
    default: launch.template operator()<8>(); break;
    }
}

void sparse_gqa_merge_launch(const SparseGqaPlan& plan, const SparseGqaArguments& args,
                             bool rotate_v, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(args.width * args.batch), sparse_gqa::kQHeads);
    if (rotate_v) {
        sparse_gqa::sgqa_merge_kernel<true><<<grid, sparse_gqa::kThreads, 0, stream>>>(args, plan.splits);
    } else {
        sparse_gqa::sgqa_merge_kernel<false><<<grid, sparse_gqa::kThreads, 0, stream>>>(args, plan.splits);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
