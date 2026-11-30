#pragma once

// The Qwen3.8-27B registered LoRA site table and its binding onto the family model view. Pool
// discovery, the slab bank and slot staging are the shared runtime::lora mechanism
// (runtime/lora/bank.h); this package owns only which sites exist, their extents, and where each
// site's planes land in the family's per-layer view.

#include "runtime/lora/bank.h"
#include "targets/qwen3_8_27b/impl/load/bindings.h"

namespace ninfer::targets::qwen3_8_27b::detail {

// The sites `weights_profile` serves, the identity adapters must carry, and the decision and
// embedding head geometry with the family's delimiters. The NVFP4 profile registers no GDN
// input-projection or MLP gate/up site and names those objects as unserved.
[[nodiscard]] runtime::lora::PoolSpec lora_pool_spec(WeightsProfile weights_profile);

// The family view of a bank built from lora_pool_spec(weights_profile): the shared view plus
// every layer's site planes.
[[nodiscard]] RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank,
                                                    WeightsProfile weights_profile);

} // namespace ninfer::targets::qwen3_8_27b::detail
