#pragma once

#include "ninfer/types.h"

#include <span>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// The pool's adapters of one kind, each served as the model named by its pool name: decision
// adapters on /v1/decisions and /typesafe, embedding adapters on /v1/embeddings.
class AdapterModels {
public:
    AdapterModels(std::span<const LoraAdapterInfo> adapters, LoraAdapterKind kind);

    [[nodiscard]] const LoraAdapterInfo* find(std::string_view name) const;

    [[nodiscard]] std::span<const LoraAdapterInfo> adapters() const { return adapters_; }

private:
    std::vector<LoraAdapterInfo> adapters_;
};

} // namespace ninfer::serve
