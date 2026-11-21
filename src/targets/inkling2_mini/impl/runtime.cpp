// The Inkling2 family runtime instantiated over this package's Variant.

#include "targets/inkling2_mini/impl/variant.h"

#include "targets/inkling2/impl/runtime/api_impl.h"

namespace ninfer::targets::inkling2 {

using inkling2_mini::detail::Variant;

template class SequencePlan<Variant>;
template class SequencePlanner<Variant>;
template class RequestBasePlan<Variant>;
template class RequestPlan<Variant>;
template class Program<Variant>;

template SequencePlanner<Variant> make_sequence_planner<Variant>(DeviceContext&,
                                                                 const EngineOptions&);
template std::unique_ptr<Program<Variant>>
create_program<Variant>(const Variant::ModelView&, SequencePlan<Variant>&&, DeviceContext&,
                        std::string_view, std::string_view, std::span<const std::uint8_t>);

} // namespace ninfer::targets::inkling2
