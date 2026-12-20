#pragma once

// The Muse Glimmer 1.5 30B registered LoRA site table and its binding onto the family model view.
// Pool discovery, the slab bank and slot staging are the shared runtime::lora mechanism
// (runtime/lora/bank.h); this package owns only which sites exist, their extents, and where each
// site's planes land in the family's per-layer view.

#include "runtime/lora/bank.h"
#include "targets/muse_glimmer_1_5_30b/impl/load/bindings.h"

namespace ninfer::targets::muse_glimmer_1_5_30b::detail {

// The sites the int4 profile serves, the identity adapters must carry, the pointer head a
// decision adapter carries and the embedding head an embedding adapter carries. Both heads read
// the final norm.
[[nodiscard]] runtime::lora::PoolSpec lora_pool_spec(WeightsProfile weights_profile);

// The family view of a bank built from lora_pool_spec(weights_profile): the shared view plus
// every Text layer's site planes.
[[nodiscard]] RuntimeModelView::Lora bind_lora_view(runtime::lora::Bank& bank,
                                                    WeightsProfile weights_profile);

} // namespace ninfer::targets::muse_glimmer_1_5_30b::detail
