#pragma once

// The Inkling 2 Mini registered LoRA site table and its binding onto the family model view. Pool
// discovery, the slab bank and slot staging are the shared runtime::lora mechanism
// (runtime/lora/bank.h); this package owns only which sites exist, their extents, and where each
// site's planes land in the family's per-layer view.

#include "runtime/lora/bank.h"
#include "targets/inkling2_mini/impl/load/bindings.h"

namespace ninfer::targets::inkling2_mini::detail {

// The registered sites, the identity adapters must carry, and the decision head geometry with
// the family's delimiters.
[[nodiscard]] runtime::lora::PoolSpec lora_pool_spec();

// The family view of a bank built from lora_pool_spec(): the shared view plus every stored
// layer's site planes.
[[nodiscard]] RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank);

} // namespace ninfer::targets::inkling2_mini::detail
