#pragma once

#include "core/tensor.h"
#include "ops/op_check.h"
#include "ops/quantized_weight.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::test::linear_swiglu {

enum class ActivationCompute : std::uint8_t {
    A16,
    A8,
    A4,
};

struct Profile {
    QType qtype;
    std::int32_t gate_up_rows;
    std::int32_t input_rows;
    std::int32_t output_rows;
    std::uint32_t seed;
    ActivationCompute activation_compute;
};

int run_profile(std::string_view label, const Profile& profile,
                std::span<const std::int32_t> token_cases);

// The activation-compute profile's criterion against the FP64 oracle.
ReductionCriterion tolerance_for(ActivationCompute activation_compute);

// BF16 [tokens][input_rows] activation: one dense token, then sparse tokens. A prefix of a longer
// activation with the same profile is the activation of the shorter call.
std::vector<std::uint16_t> make_activation(const Profile& profile, std::int32_t tokens);

double silu_fp64(double value);

// FP64 pre-activation gate and up, each [tokens][output_rows], from the exact-decoded weight and
// the represented activation.
struct GateUpFp64 {
    std::vector<double> gate;
    std::vector<double> up;
};

GateUpFp64 gate_up_oracle_fp64(const Profile& profile, const quantized_weight::PackedWeight& weight,
                               const std::vector<std::uint16_t>& activation, std::int32_t tokens);

} // namespace ninfer::test::linear_swiglu
