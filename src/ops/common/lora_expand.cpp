#include "ops/common/lora_expand.h"

#include "ops/launcher/lora_delta.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool active(const LoraSite& site) { return site.a != nullptr && site.b != nullptr; }

std::int32_t slot_count(std::span<const LoraExpandSiteSpec> sites) {
    std::int32_t slots = 0;
    for (const LoraExpandSiteSpec& site : sites) { slots = std::max(slots, site.shrink_slot + 1); }
    return slots;
}

[[noreturn]] void reject(const char* op, const char* message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

} // namespace

bool lora_expand_registered_rank(std::int32_t rank) {
    return rank == 8 || rank == 16 || rank == 32 || rank == 64;
}

bool validate_lora_expand(const LoraGroup& group, const Tensor& adapter_index,
                          std::span<const LoraExpandSiteSpec> sites, std::int32_t input_rows,
                          std::int32_t tokens, const char* op) {
    if (sites.empty() || sites.size() > static_cast<std::size_t>(kLoraExpandMaxSites) ||
        group.site_count != static_cast<std::int32_t>(sites.size())) {
        reject(op, "the LoRA group does not carry the Op's registered sites");
    }
    if (!lora_expand_registered_rank(group.rank) ||
        !lora_expand_registered_rank(group.stored_rank) || group.rank > group.stored_rank) {
        reject(op, "LoRA ranks must be 8, 16, 32 or 64 with rank <= stored_rank");
    }
    if (group.adapter_count <= 0) { reject(op, "LoRA adapter_count must be positive"); }
    if (adapter_index.dtype != DType::I32 || !adapter_index.is_contiguous() ||
        adapter_index.data == nullptr || adapter_index.ne[1] != 1 || adapter_index.ne[2] != 1 ||
        adapter_index.ne[3] != 1 || adapter_index.ne[0] < 1 || adapter_index.ne[0] > tokens ||
        tokens % adapter_index.ne[0] != 0) {
        reject(op, "adapter_index must be contiguous rank-one I32 whose extent is 1 or an exact "
                   "divisor of T");
    }
    bool any = false;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const LoraSite& site = group.sites[i];
        if (!active(site)) { continue; }
        any = true;
        if (site.n != sites[i].rows || site.k != input_rows) {
            reject(op, "LoRA site geometry is unregistered");
        }
        if (!aligned_to(site.a, 16) || !aligned_to(site.b, 16) || site.a_adapter_stride % 16 != 0 ||
            site.b_adapter_stride % 16 != 0 ||
            (group.adapter_count > 1 &&
             (site.a_adapter_stride == 0 || site.b_adapter_stride == 0))) {
            reject(op, "LoRA planes and adapter strides must be 16-byte aligned");
        }
        for (std::size_t j = 0; j < i; ++j) {
            const LoraSite& other = group.sites[j];
            if (sites[j].shrink_slot == sites[i].shrink_slot && active(other) &&
                (other.a != site.a || other.a_adapter_stride != site.a_adapter_stride)) {
                reject(op, "LoRA sites sharing a shrink must read one A plane");
            }
        }
    }
    return any;
}

std::size_t lora_expand_shrink_bytes(std::int32_t rank, std::int32_t slots, std::int32_t tokens) {
    return sizeof(float) * static_cast<std::size_t>(slots) * static_cast<std::size_t>(rank) *
           static_cast<std::size_t>(tokens);
}

LoraExpand prepare_lora_expand(const Tensor& x, const LoraGroup& group, const Tensor& adapter_index,
                               std::span<const LoraExpandSiteSpec> sites, WorkspaceArena& ws,
                               cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    const std::int32_t slots  = slot_count(sites);

    // One shrink per slot, from the slot's first active site; the launcher writes
    // [T][slots][rank] for the slots it finds active.
    LoraGroup shrink_group;
    shrink_group.rank          = group.rank;
    shrink_group.stored_rank   = group.stored_rank;
    shrink_group.adapter_count = group.adapter_count;
    shrink_group.site_count    = slots;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        LoraSite& slot = shrink_group.sites[sites[i].shrink_slot];
        if (active(group.sites[i]) && !active(slot)) { slot = group.sites[i]; }
    }
    const DeviceSpan shrink = ws.alloc_bytes(lora_expand_shrink_bytes(group.rank, slots, tokens));
    lora_shrink_launch({&x, 1}, shrink_group, adapter_index, static_cast<float*>(shrink.data),
                       stream);

    LoraExpand params;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const LoraSite& site = group.sites[i];
        params.sites[i].b    = active(site) ? static_cast<const __nv_bfloat16*>(site.b) : nullptr;
        params.sites[i].b_stride    = static_cast<std::int64_t>(site.b_adapter_stride / 2);
        params.sites[i].shrink_slot = sites[i].shrink_slot;
    }
    params.shrink       = static_cast<const float*>(shrink.data);
    params.adapters     = static_cast<const std::int32_t*>(adapter_index.data);
    params.adapter_span = adapter_index.ne[0] == 1 ? 0 : tokens / adapter_index.ne[0];
    params.shrink_slots = slots;
    params.rank         = group.rank;
    params.b_pitch      = group.stored_rank;
    return params;
}

} // namespace ninfer::ops::detail
