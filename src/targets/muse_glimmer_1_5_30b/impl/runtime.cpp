// The Muse Glimmer family runtime instantiated over this package's Variant.

#include "targets/muse_glimmer_1_5_30b/impl/variant.h"

#include "targets/muse_glimmer/impl/runtime/api_impl.h"

namespace ninfer::targets::muse_glimmer {

using muse_glimmer_1_5_30b::detail::Variant;

template class SequencePlan<Variant>;
template class SequencePlanner<Variant>;
template class RequestBasePlan<Variant>;
template class RequestPlan<Variant>;
template class Program<Variant>;
template class ProgramHost<Variant>;

template SequencePlanner<Variant>
make_sequence_planner<Variant>(DeviceContext&, const EngineOptions&, runtime::lora::StartupSlots);
template std::unique_ptr<Program<Variant>>
create_program<Variant>(const Variant::ModelView&, SequencePlan<Variant>&&, DeviceContext&,
                        std::string_view, std::string_view, std::span<const std::uint8_t>,
                        ProgramHost<Variant>&, runtime::GraphCapture);

} // namespace ninfer::targets::muse_glimmer
