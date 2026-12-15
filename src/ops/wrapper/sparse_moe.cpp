#include "ninfer/ops/sparse_moe.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "ops/common/lora_expand.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"
#include "ops/sparse_moe/sparse_moe_shared_lora.h"

#include <algorithm>
#include <initializer_list>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHidden         = 2048;
constexpr std::int32_t kExperts        = 256;
constexpr std::int32_t kRouterRows     = kExperts + 1;
constexpr std::int32_t kExpertRows     = 1024;
constexpr std::int32_t kIntermediate   = 512;
constexpr std::int32_t kRoutedGateRows = kExperts * kExpertRows;
constexpr std::int32_t kRoutedDownRows = kExperts * kHidden;
constexpr std::int32_t kSharedGateRows = 2 * kIntermediate;

struct AddressRange {
    std::uintptr_t begin = 0;
    std::uintptr_t end   = 0;
    std::string name;
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

AddressRange address_range(const void* pointer, std::size_t bytes, std::string name) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument("sparse_moe: " + name + " storage must be non-empty");
    }
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("sparse_moe: " + name + " address range overflows");
    }
    return {begin, begin + bytes, std::move(name)};
}

void require_disjoint(const std::vector<AddressRange>& ranges) {
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) {
                throw std::invalid_argument("sparse_moe: " + ranges[i].name + " overlaps " +
                                            ranges[j].name);
            }
        }
    }
}

std::int32_t require_tensor(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != kHidden || tensor.ne[1] < 1 ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid ") + name);
    }
    return tensor.ne[1];
}

void require_matrix_metadata(const Weight& weight, std::int32_t n, std::int32_t k,
                             const char* name) {
    if (weight.ndim != 2 || weight.n != n || weight.k != k || weight.shape[0] != n ||
        weight.shape[1] != k || weight.shape[2] != 1 || weight.shape[3] != 1 ||
        weight.padded_shape[0] != n || weight.padded_shape[1] != k || weight.padded_shape[2] != 1 ||
        weight.padded_shape[3] != 1) {
        throw std::invalid_argument(std::string("sparse_moe: invalid shape for ") + name);
    }
}

void require_router(const Weight& weight, std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, kRouterRows, kHidden, "router_shared_gate");
    const std::size_t bytes = static_cast<std::size_t>(kRouterRows) * kHidden * 2;
    if (weight.qtype != QType::BF16_CTRL || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.payload_bytes < bytes || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(
            "sparse_moe: router_shared_gate must be aligned contiguous BF16");
    }
    ranges.push_back(address_range(weight.qdata, bytes, "router_shared_gate"));
}

struct QuantGeometry {
    std::int32_t group_size;
    std::size_t code_bytes_per_group;
    std::size_t high_bytes_per_group;
};

QuantGeometry quant_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q4G64_F16S:
        return {64, 32, 0};
    case QType::Q5G64_F16S:
        return {64, 32, 8};
    case QType::Q6G64_F16S:
        return {64, 32, 16};
    case QType::W8G32_F16S:
        return {32, 32, 0};
    default:
        throw std::invalid_argument("sparse_moe: unsupported quantized weight format");
    }
}

void require_quantized(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                       std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const QuantGeometry geometry       = quant_geometry(weight.qtype);
    const std::size_t groups           = static_cast<std::size_t>(n) * k / geometry.group_size;
    const std::size_t code_bytes       = groups * geometry.code_bytes_per_group;
    const std::size_t high_bytes       = groups * geometry.high_bytes_per_group;
    const std::size_t scale_bytes      = groups * 2;
    const std::size_t required_payload = code_bytes + high_bytes + scale_bytes;
    if (weight.layout != QuantLayout::RowSplit || weight.scale_dtype != DType::FP16 ||
        weight.group_size != static_cast<std::uint32_t>(geometry.group_size) ||
        weight.group != geometry.group_size || weight.qdata == nullptr ||
        weight.scales == nullptr || weight.payload_bytes < required_payload ||
        weight.high_plane_bytes < high_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid row-split ") + name);
    }
    if ((high_bytes == 0 && weight.qhigh != nullptr) ||
        (high_bytes != 0 && (weight.qhigh == nullptr || !aligned_to(weight.qhigh, 16)))) {
        throw std::invalid_argument(std::string("sparse_moe: invalid high plane for ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, std::string(name) + " code"));
    if (high_bytes != 0) {
        ranges.push_back(address_range(weight.qhigh, high_bytes, std::string(name) + " high"));
    }
    ranges.push_back(address_range(weight.scales, scale_bytes, std::string(name) + " scales"));
}

void require_superblock(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                        std::vector<AddressRange>& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const std::size_t code_bytes   = static_cast<std::size_t>(n) * k / 2;
    const std::size_t record_bytes = static_cast<std::size_t>(n) * (k / 256) * 8;
    if (weight.layout != QuantLayout::SuperBlockK256 || weight.group != 256 ||
        weight.group_size != 256 || weight.qdata == nullptr || weight.scales == nullptr ||
        weight.qhigh != nullptr || weight.payload_bytes < code_bytes + record_bytes ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid super-block ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, std::string(name) + " code"));
    ranges.push_back(address_range(weight.scales, record_bytes, std::string(name) + " records"));
}

void require_routed(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                    std::vector<AddressRange>& ranges) {
    if (weight.qtype == QType::NL4B256_F16S) {
        require_superblock(weight, n, k, name, ranges);
    } else {
        require_quantized(weight, n, k, name, ranges);
    }
}

void validate_weights(const SparseMoeWeights& weights, std::vector<AddressRange>& ranges) {
    require_router(weights.router_shared_gate, ranges);
    if (weights.routed_gate_up.qtype != QType::Q4G64_F16S &&
        weights.routed_gate_up.qtype != QType::NL4B256_F16S &&
        weights.routed_gate_up.qtype != QType::W8G32_F16S) {
        throw std::invalid_argument("sparse_moe: routed_gate_up must be Q4, NL4, or W8");
    }
    if (weights.routed_down.qtype != QType::Q5G64_F16S &&
        weights.routed_down.qtype != QType::Q6G64_F16S &&
        weights.routed_down.qtype != QType::W8G32_F16S) {
        throw std::invalid_argument("sparse_moe: routed_down must be Q5, Q6, or W8");
    }
    if (weights.shared_gate_up.qtype != QType::W8G32_F16S ||
        weights.shared_down.qtype != QType::W8G32_F16S) {
        throw std::invalid_argument("sparse_moe: shared weights must be W8");
    }
    require_routed(weights.routed_gate_up, kRoutedGateRows, kHidden, "routed_gate_up", ranges);
    require_routed(weights.routed_down, kRoutedDownRows, kIntermediate, "routed_down", ranges);
    require_quantized(weights.shared_gate_up, kSharedGateRows, kHidden, "shared_gate_up", ranges);
    require_quantized(weights.shared_down, kHidden, kIntermediate, "shared_down", ranges);
}

std::size_t round_up(std::size_t bytes, std::size_t alignment) {
    return (bytes + alignment - 1) / alignment * alignment;
}

// The LoRA form's two shrink planes, each at the arena's 256-byte allocation alignment, ahead of
// the route workspace.
std::size_t shrink_prefix_bytes(std::int32_t rank, std::int32_t tokens, bool gate_up, bool down) {
    std::size_t bytes = 0;
    if (gate_up) {
        bytes += round_up(detail::lora_expand_shrink_bytes(
                              rank,
                              static_cast<std::int32_t>(
                                  detail::kSparseMoeSharedGateUpLoraSites.size()),
                              tokens),
                          256);
    }
    if (down) { bytes += round_up(detail::lora_expand_shrink_bytes(rank, 1, tokens), 256); }
    return bytes;
}

LoraGroup lora_sub_group(const LoraGroup& group, std::initializer_list<int> sites) {
    LoraGroup out;
    out.rank          = group.rank;
    out.stored_rank   = group.stored_rank;
    out.adapter_count = group.adapter_count;
    out.site_count    = static_cast<std::int32_t>(sites.size());
    int index         = 0;
    for (const int site : sites) { out.sites[index++] = group.sites[site]; }
    return out;
}

struct SharedLoraInputs {
    LoraGroup gate_up;
    LoraGroup down;
    const Tensor* adapter_index = nullptr;
    bool gate_up_active         = false;
    bool down_active            = false;
};

SharedLoraInputs validate_shared_lora(const SparseMoeSharedLora& lora, std::int32_t tokens) {
    constexpr const char* op = "sparse_moe";
    if (lora.group.site_count != 3) {
        throw std::invalid_argument("sparse_moe: the LoRA group must carry the gate, up and down "
                                    "sites of the shared expert");
    }
    SharedLoraInputs out;
    out.gate_up        = lora_sub_group(lora.group, {0, 1});
    out.down           = lora_sub_group(lora.group, {2});
    out.adapter_index  = &lora.adapter_index;
    out.gate_up_active = detail::validate_lora_expand(
        out.gate_up, lora.adapter_index, detail::kSparseMoeSharedGateUpLoraSites, kHidden, tokens, op);
    out.down_active = detail::validate_lora_expand(
        out.down, lora.adapter_index, detail::kSparseMoeSharedDownLoraSites, kIntermediate, tokens,
        op);
    return out;
}

// Stages the shrinks the call's active sites need: the gate/up shrink of x now, and the plane the
// route's down shrink writes once the shared activation exists.
detail::SparseMoeSharedCorrection prepare_shared_correction(const Tensor& x,
                                                            const SharedLoraInputs& lora,
                                                            WorkspaceArena& workspace,
                                                            cudaStream_t stream) {
    detail::SparseMoeSharedCorrection out;
    const std::int32_t tokens = x.ne[1];
    if (lora.gate_up_active) {
        out.gate_up = detail::prepare_lora_expand(x, lora.gate_up, *lora.adapter_index,
                                                  detail::kSparseMoeSharedGateUpLoraSites,
                                                  workspace, stream);
        out.gate_up_active = true;
    }
    if (lora.down_active) {
        const LoraSite& site       = lora.down.sites[0];
        const DeviceSpan shrink    = workspace.alloc_bytes(
            detail::lora_expand_shrink_bytes(lora.down.rank, 1, tokens));
        out.down.sites[0].b        = static_cast<const __nv_bfloat16*>(site.b);
        out.down.sites[0].b_stride = static_cast<std::int64_t>(site.b_adapter_stride / 2);
        out.down.shrink            = static_cast<const float*>(shrink.data);
        out.down.adapters          = static_cast<const std::int32_t*>(lora.adapter_index->data);
        out.down.adapter_span =
            lora.adapter_index->ne[0] == 1 ? 0 : tokens / lora.adapter_index->ne[0];
        out.down.shrink_slots = 1;
        out.down.rank         = lora.down.rank;
        out.down.b_pitch      = lora.down.stored_rank;
        out.down_a            = static_cast<const __nv_bfloat16*>(site.a);
        out.down_a_stride     = static_cast<std::int64_t>(site.a_adapter_stride / 2);
        out.down_active       = true;
    }
    return out;
}

void run_sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                    Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                    std::uint32_t* route_counts, std::int32_t* host_ids,
                    const SharedLoraInputs* lora) {
    if (epilogue != SparseMoeEpilogue::AddResidual && epilogue != SparseMoeEpilogue::Write) {
        throw std::invalid_argument("sparse_moe: unsupported epilogue");
    }
    const bool accumulate = epilogue == SparseMoeEpilogue::AddResidual;
    const std::int32_t tokens = require_tensor(x, "x");
    if (require_tensor(destination, "destination") != tokens) {
        throw std::invalid_argument("sparse_moe: x and destination token counts must match");
    }

    std::vector<AddressRange> ranges;
    ranges.reserve(16);
    ranges.push_back(address_range(x.data, x.bytes(), "x"));
    ranges.push_back(address_range(destination.data, destination.bytes(), "destination"));
    validate_weights(weights, ranges);

    const bool use_small_t = detail::sparse_moe_uses_small_t(tokens);
    const bool use_prefill = detail::sparse_moe_uses_prefill(tokens, weights.routed_gate_up.qtype,
                                                             weights.routed_down.qtype);
    nvtx::ScopedRange moe_range(use_prefill   ? nvtx::Name::SparseMoePrefill
                                : use_small_t ? nvtx::Name::SparseMoeSmallT
                                              : nvtx::Name::SparseMoeDecode,
                                nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
    std::size_t required = 0;
    if (use_prefill) {
        required = detail::resolve_sparse_moe_prefill_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype)
                       .workspace_bytes;
    } else if (use_small_t) {
        required = detail::resolve_sparse_moe_small_t_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype)
                       .workspace_bytes;
    } else {
        required = detail::resolve_sparse_moe_decode_plan(weights.routed_gate_up.qtype,
                                                          weights.routed_down.qtype)
                       .workspace_bytes;
    }
    if (lora != nullptr) {
        required += shrink_prefix_bytes(lora->gate_up.rank, tokens, lora->gate_up_active,
                                        lora->down_active);
    }
    if (workspace.base() == nullptr || workspace.capacity() < required ||
        workspace.used() > workspace.capacity() - required) {
        throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
    }
    ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
    require_disjoint(ranges);

    auto scope = workspace.scope();
    detail::SparseMoeSharedCorrection correction;
    const detail::SparseMoeSharedCorrection* shared = nullptr;
    if (lora != nullptr) {
        correction = prepare_shared_correction(x, *lora, workspace, stream);
        shared     = &correction;
    }
    if (use_prefill) {
        const detail::SparseMoePrefillPlan plan = detail::resolve_sparse_moe_prefill_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype);
        const detail::SparseMoePrefillWorkspace views =
            detail::allocate_sparse_moe_prefill_workspace(workspace, plan.slice_tokens);
        detail::sparse_moe_prefill_launch(x, weights, destination, plan, views, route_counts,
                                          accumulate, stream, shared, host_ids);
        return;
    }
    if (use_small_t) {
        const detail::SparseMoeSmallTPlan plan = detail::resolve_sparse_moe_small_t_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype);
        const detail::SparseMoeSmallTWorkspace views =
            detail::allocate_sparse_moe_small_t_workspace(workspace, tokens);
        detail::sparse_moe_small_t_launch(x, weights, destination, plan, views, route_counts,
                                          accumulate, stream, shared);
        if (host_ids) {
            CUDA_CHECK(cudaMemcpyAsync(host_ids, views.token_ids.data, views.token_ids.bytes(),
                                       cudaMemcpyDeviceToHost, stream));
        }
        return;
    }

    const detail::SparseMoeDecodeWorkspace views =
        detail::allocate_sparse_moe_decode_workspace(workspace);
    for (std::int32_t token = 0; token < tokens; ++token) {
        const Tensor x_column     = x.slice(1, token, 1);
        Tensor destination_column = destination.slice(1, token, 1);
        if (shared != nullptr) {
            const detail::SparseMoeSharedCorrection column = shared->at(token);
            detail::sparse_moe_decode_launch(x_column, weights, destination_column, views,
                                             route_counts, accumulate, stream, &column);
        } else {
            detail::sparse_moe_decode_launch(x_column, weights, destination_column, views,
                                             route_counts, accumulate, stream);
        }
        if (host_ids) {
            CUDA_CHECK(cudaMemcpyAsync(host_ids + token * 8, views.ids.data, views.ids.bytes(),
                                       cudaMemcpyDeviceToHost, stream));
        }
    }
}

} // namespace

std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("sparse_moe workspace: invalid token interval");
    }
    (void)detail::resolve_sparse_moe_decode_plan(routed_gate_up, routed_down);

    const std::int32_t prefill_first =
        detail::sparse_moe_prefill_min_tokens(routed_gate_up, routed_down);

    std::size_t required = 0;
    if (min_tokens == 1) { required = detail::sparse_moe_decode_workspace_bytes(); }

    const std::int32_t small_first = std::max(min_tokens, detail::kSparseMoeSmallTMin);
    const std::int32_t small_last =
        std::min({max_tokens, detail::kSparseMoeSmallTMax, prefill_first - 1});
    if (small_first <= small_last) {
        required = std::max(required, detail::sparse_moe_small_t_workspace_bytes(small_last));
    }

    const std::int32_t prefill_interval_first = std::max(min_tokens, prefill_first);
    if (prefill_interval_first <= max_tokens) {
        required = std::max(required, detail::sparse_moe_prefill_workspace_bytes(max_tokens));
    }
    return required;
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                std::uint32_t* route_counts, std::int32_t* host_ids) {
    run_sparse_moe(x, weights, epilogue, destination, workspace, stream, route_counts, host_ids,
                   nullptr);
}

std::size_t sparse_moe_lora_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                     std::int32_t lora_rank,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (!detail::lora_expand_registered_rank(lora_rank)) {
        throw std::invalid_argument("sparse_moe workspace: LoRA rank must be 8, 16, 32 or 64");
    }
    return sparse_moe_workspace_capacity_bytes(routed_gate_up, routed_down, min_tokens,
                                               max_tokens) +
           shrink_prefix_bytes(lora_rank, max_tokens, true, true);
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, const SparseMoeSharedLora& lora,
                SparseMoeEpilogue epilogue, Tensor& destination, WorkspaceArena& workspace,
                cudaStream_t stream, std::uint32_t* route_counts, std::int32_t* host_ids) {
    const SharedLoraInputs inputs = validate_shared_lora(lora, require_tensor(x, "x"));
    const bool active             = inputs.gate_up_active || inputs.down_active;
    run_sparse_moe(x, weights, epilogue, destination, workspace, stream, route_counts, host_ids,
                   active ? &inputs : nullptr);
}

} // namespace ninfer::ops
