#include "ninfer/ops/block_scaled_experts.h"
#include "ops/block_scaled_experts/launch.h"
#include "ops/block_scaled_experts/expert_launch.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {
void view(const Tensor& x, DType dt, int k, int t, int e = 1) {
    if (!x.data || reinterpret_cast<uintptr_t>(x.data) % dtype_size(dt) || k <= 0 || t <= 0 ||
        x.dtype != dt || x.ne[0] != k || x.ne[1] != t || x.ne[2] != e || x.ne[3] != 1 ||
        !x.is_contiguous())
        throw std::invalid_argument("Invalid block-scaled tensor view");
}

void disjoint(std::initializer_list<const Tensor*> tensors) {
    for (auto i = tensors.begin(); i != tensors.end(); ++i)
        for (auto j = i + 1; j != tensors.end(); ++j) {
            if (!(*i)->data || !(*j)->data) continue;
            auto a = reinterpret_cast<uintptr_t>((*i)->data),
                 b = reinterpret_cast<uintptr_t>((*j)->data);
            if (a <= b ? b - a < (*i)->bytes() : a - b < (*j)->bytes())
                throw std::invalid_argument("Overlapping block-scaled tensors");
        }
}

bool format_nv(ExpertBlockFormat f) {
    if (f != ExpertBlockFormat::Nvfp4 && f != ExpertBlockFormat::Mxfp8)
        throw std::invalid_argument("Unknown expert block format");
    return f == ExpertBlockFormat::Nvfp4;
}

detail::Codes activation(const BlockScaledActivation& x, int t, bool nv) {
    view(x.codes, nv ? DType::U8 : DType::FP8_E4M3FN, nv ? 1152 : 2304, t);
    view(x.scales, nv ? DType::FP8_E4M3FN : DType::U8, nv ? 144 : 72, t);
    if (reinterpret_cast<uintptr_t>(x.codes.data) % (nv ? 2 : 4))
        throw std::invalid_argument("Unaligned expert activation codes");
    if (nv)
        view(x.amax, DType::FP32, t, 1);
    else if (x.amax.data)
        throw std::invalid_argument("MXFP8 has no outer planes");
    return {static_cast<uint8_t*>(x.codes.data), static_cast<uint8_t*>(x.scales.data),
            static_cast<float*>(x.amax.data)};
}
} // namespace

void nvfp4_activation_quant(const Tensor& x, Tensor& q, Tensor& s, Tensor& a, cudaStream_t stream) {
    int t = x.ne[1], k = x.ne[0];
    view(x, DType::BF16, k, t);
    if (k % 16) throw std::invalid_argument("NVFP4 requires whole K16 blocks");
    view(q, DType::U8, k / 2, t);
    view(s, DType::FP8_E4M3FN, k / 16, t);
    view(a, DType::FP32, t, 1);
    disjoint({&x, &q, &s, &a});
    detail::launch_block_quant(static_cast<const __nv_bfloat16*>(x.data),
                               static_cast<uint8_t*>(q.data), static_cast<uint8_t*>(s.data),
                               static_cast<float*>(a.data), t, k, stream);
}

void mxfp8_activation_quant(const Tensor& x, Tensor& q, Tensor& s, cudaStream_t stream) {
    int t = x.ne[1], k = x.ne[0];
    view(x, DType::BF16, k, t);
    if (k % 32) throw std::invalid_argument("MXFP8 requires whole K32 blocks");
    view(q, DType::FP8_E4M3FN, k, t);
    view(s, DType::U8, k / 32, t);
    disjoint({&x, &q, &s});
    detail::launch_block_quant(static_cast<const __nv_bfloat16*>(x.data),
                               static_cast<uint8_t*>(q.data), static_cast<uint8_t*>(s.data),
                               nullptr, t, k, stream);
}

BlockScaledActivation alloc_expert_activation(WorkspaceArena& arena, ExpertBlockFormat f, int t) {
    bool nv = format_nv(f);
    return {arena.alloc(nv ? DType::U8 : DType::FP8_E4M3FN, {nv ? 1152 : 2304, t}),
            arena.alloc(nv ? DType::FP8_E4M3FN : DType::U8, {nv ? 144 : 72, t}),
            nv ? arena.alloc(DType::FP32, {t}) : Tensor{}};
}

size_t sigmoid_top8_quant_workspace_capacity_bytes(int lo, int hi) {
    if (lo < 1 || hi < lo) throw std::invalid_argument("Invalid router token interval");
    return size_t(hi) * 128 * sizeof(float);
}

void sigmoid_top8_quant(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& ids,
                        Tensor& weights, ExpertBlockFormat f, BlockScaledActivation& act,
                        WorkspaceArena& workspace, cudaStream_t stream,
                        std::uint32_t* route_counts) {
    int t = x.ne[1];
    view(x, DType::BF16, 2304, t);
    view(w, DType::BF16, 2304, 128);
    view(b, DType::FP32, 128, 1);
    view(ids, DType::I32, 8, t);
    view(weights, DType::FP32, 8, t);
    auto a      = activation(act, t, format_nv(f));
    auto scope  = workspace.scope();
    auto scores = workspace.alloc(DType::FP32, {128, t});
    disjoint({&x, &w, &b, &ids, &weights, &act.codes, &act.scales, &act.amax, &scores});
    if (reinterpret_cast<std::uintptr_t>(x.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(w.data) % 16 != 0) {
        throw std::invalid_argument("sigmoid_top8_quant: x and w must be 16-byte aligned");
    }
    detail::launch_sigmoid_router(static_cast<const __nv_bfloat16*>(x.data),
                                  static_cast<const __nv_bfloat16*>(w.data),
                                  static_cast<const float*>(b.data), static_cast<int*>(ids.data),
                                  static_cast<float*>(weights.data), a.q, a.s, a.a,
                                  static_cast<float*>(scores.data), t, route_counts, stream);
}

namespace {
detail::Matrix matrix(const ExpertBank& bank, int k, bool nv) {
    view(bank.codes, nv ? DType::U8 : DType::FP8_E4M3FN, k / (nv ? 2 : 1), 2304, 128);
    view(bank.scales, nv ? DType::FP8_E4M3FN : DType::U8, k / (nv ? 16 : 32), 2304, 128);
    if (reinterpret_cast<uintptr_t>(bank.codes.data) % (nv ? 2 : 4))
        throw std::invalid_argument("Unaligned expert matrix codes");
    if (nv) {
        view(bank.amax, DType::FP32, 128, 1);
        view(bank.denominator, DType::FP32, 1, 1);
    } else if (bank.amax.data || bank.denominator.data)
        throw std::invalid_argument("MXFP8 has no outer planes");
    return {static_cast<uint8_t*>(bank.codes.data), static_cast<uint8_t*>(bank.scales.data),
            static_cast<float*>(bank.amax.data), static_cast<float*>(bank.denominator.data)};
}

// Identical allocation recipe for query and execution. Maximum depends only on
// the largest internal chunk, not on the number of chunks submitted.
size_t layout(int t, bool nv, int rank, std::byte* base, detail::ExpertScratch& p) {
    size_t bytes = 0;
    auto take    = [&](size_t n) {
        bytes      = (bytes + 255) & ~size_t(255);
        size_t off = bytes;
        bytes += n;
        return base ? base + off : nullptr;
    };
    auto codes = [&](int rows, int k) {
        return detail::Codes{reinterpret_cast<uint8_t*>(take(rows * k / (nv ? 2 : 1))),
                             reinterpret_cast<uint8_t*>(take(rows * k / (nv ? 16 : 32))),
                             nv ? reinterpret_cast<float*>(take(rows * 4)) : nullptr};
    };
    p.y = codes(8 * t, 1152);
    if (detail::group_experts(t)) {
        p.group.slots  = reinterpret_cast<int*>(take(t * 128 * 4));
        p.group.counts = reinterpret_cast<int*>(take(128 * 4));
        p.group.tiles  = reinterpret_cast<int2*>(take(detail::tile_capacity(t) * sizeof(int2)));
    }
    p.activated = reinterpret_cast<__nv_bfloat16*>(take(t * 8 * 1152 * 2));
    // A site without a down adapter uses the same slab for its BF16 expert rows.
    auto projected = take(t * 8 * 2304 * (rank ? sizeof(float) : sizeof(__nv_bfloat16)));
    p.projected    = reinterpret_cast<__nv_bfloat16*>(projected);
    if (rank) {
        p.acc = reinterpret_cast<float*>(projected);
        p.low = reinterpret_cast<float*>(take(t * 8 * rank * sizeof(float)));
    }
    return bytes;
}
} // namespace

size_t block_scaled_experts_workspace_capacity_bytes(ExpertBlockFormat f, int lo, int hi,
                                                     int rank) {
    if (lo < 1 || hi < lo) throw std::invalid_argument("Invalid expert token interval");
    if (rank && rank != 8 && rank != 16 && rank != 32 && rank != 64)
        throw std::invalid_argument("Invalid expert LoRA rank");
    detail::ExpertScratch p{};
    return layout(std::min(hi, detail::kExpertChunk), format_nv(f), rank, nullptr, p);
}

void block_scaled_experts(const BlockScaledActivation& x, const Tensor& ids, const Tensor& gammas,
                          ExpertBlockFormat f, const ExpertBank& up, const ExpertBank& down,
                          Tensor& dst, WorkspaceArena& workspace, cudaStream_t stream,
                          const ExpertLora* lora) {
    int t   = ids.ne[1];
    bool nv = format_nv(f);
    auto a  = activation(x, t, nv);
    view(ids, DType::I32, 8, t);
    view(gammas, DType::FP32, 8, t);
    bool fp = dst.dtype == DType::FP32;
    view(dst, fp ? DType::FP32 : DType::BF16, 2304, t);
    auto u = matrix(up, 2304, nv), d = matrix(down, 1152, nv);
    auto scope   = workspace.scope();
    int rank     = lora ? lora->rank : 0;
    auto bytes   = block_scaled_experts_workspace_capacity_bytes(f, t, t, rank);
    auto scratch = workspace.alloc_bytes(bytes);
    Tensor arena(scratch.data, DType::U8, {int(bytes)});
    disjoint({&x.codes, &x.scales, &x.amax, &ids, &gammas, &dst, &up.codes, &up.scales, &down.codes,
              &down.scales, &up.amax, &up.denominator, &down.amax, &down.denominator, &arena});
    detail::Adapter adapter{};
    if (lora) {
        view(lora->input, DType::BF16, 2304, t);
        view(lora->slots, DType::I32, t, 1);
        if (!rank || reinterpret_cast<uintptr_t>(lora->input.data) % 16)
            throw std::invalid_argument("Invalid expert LoRA input or rank");
        disjoint({&lora->input, &lora->slots, &dst, &arena});
        auto factors = [rank](const ExpertLoraSite& s, int k) -> detail::Factors {
            if (bool(s.a) != bool(s.b) ||
                (s.a && (((uintptr_t(s.a) | uintptr_t(s.b) | s.a_stride | s.b_stride) % 16) ||
                         s.a_stride < size_t(128 * k * rank * 2) ||
                         s.b_stride < size_t(128 * 2304 * rank * 2))))
                throw std::invalid_argument("Invalid expert LoRA factor planes");
            return {static_cast<const __nv_bfloat16*>(s.a), static_cast<const __nv_bfloat16*>(s.b),
                    s.a_stride / 2, s.b_stride / 2};
        };
        adapter = {static_cast<const int*>(lora->slots.data),
                   static_cast<const __nv_bfloat16*>(lora->input.data),
                   factors(lora->gate_up, 2304), factors(lora->down, 1152), rank};
    }
    for (int64_t i = 0; i < t; i += detail::kExpertChunk) {
        int n = std::min<int64_t>(detail::kExpertChunk, t - i);
        detail::ExpertScratch p{};
        layout(n, nv, rank, static_cast<std::byte*>(scratch.data), p);
        detail::Codes chunk{a.q + i * x.codes.ne[0], a.s + i * x.scales.ne[0],
                            nv ? a.a + i : nullptr};
        detail::launch_block_experts(nv, chunk, static_cast<const int*>(ids.data) + i * 8,
                                     static_cast<const float*>(gammas.data) + i * 8, u, d,
                                     static_cast<std::byte*>(dst.data) + i * 2304 * (fp ? 4 : 2),
                                     fp, p, adapter, n, stream);
        if (lora) {
            adapter.slots += n;
            adapter.input += size_t(n) * 2304;
        }
    }
}
} // namespace ninfer::ops
