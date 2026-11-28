#include "serve/adapter_models.h"

namespace ninfer::serve {

AdapterModels::AdapterModels(std::span<const LoraAdapterInfo> adapters, LoraAdapterKind kind) {
    for (const auto& adapter : adapters) {
        if (adapter.kind == kind) { adapters_.push_back(adapter); }
    }
}

const LoraAdapterInfo* AdapterModels::find(std::string_view name) const {
    for (const auto& adapter : adapters_) {
        if (adapter.name == name) { return &adapter; }
    }
    return nullptr;
}

} // namespace ninfer::serve
