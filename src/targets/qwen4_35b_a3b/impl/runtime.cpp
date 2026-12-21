// The Qwen4 family runtime instantiated over this package's Variant.

#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "targets/qwen4/impl/runtime/api_impl.h"

namespace ninfer::targets::qwen4 {

using qwen4_35b_a3b::detail::Variant;

template class SequencePlan<Variant>;
template class SequencePlanner<Variant>;
template class RequestBasePlan<Variant>;
template class RequestPlan<Variant>;
template class Program<Variant>;
template class ProgramHost<Variant>;

template SequencePlanner<Variant> make_sequence_planner<Variant>(DeviceContext&,
                                                                 const EngineOptions&,
                                                                 runtime::lora::StartupSlots);
template std::unique_ptr<Program<Variant>>
create_program<Variant>(const Variant::ModelView&, SequencePlan<Variant>&&, DeviceContext&,
                        std::string_view, std::string_view, std::span<const std::uint8_t>,
                        ProgramHost<Variant>&, runtime::GraphCapture);

} // namespace ninfer::targets::qwen4
