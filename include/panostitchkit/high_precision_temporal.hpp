#pragma once
#include <array>
#include <vector>
#include "panostitchkit/status.hpp"
namespace panostitchkit {
using DjiHighPrecisionFeatures = std::array<std::vector<float>,4>; // s16_00,s16_01,s8_00,s8_01
using DjiHighPrecisionFlows = std::array<std::vector<float>,2>;
struct DjiHighPrecisionFlowInputs {
    std::array<std::array<std::vector<float>,3>,4> features; // oldest to newest
    DjiHighPrecisionFlows previous_flow;
    std::array<std::vector<float>,2> iteration_context; // s16,s8; cleared every frame
    float is_first_frame = 1.0f;
};
// Source translation of 1.2.11 ExecInfer's NNFlow input-state preparation.
// Both previous pointers null means first frame; otherwise both must refer to
// the last successful frame. Current image tensors remain separate inputs.
// Pure operation: callers commit the returned state only after model success.
Result<DjiHighPrecisionFlowInputs> prepareDjiHighPrecisionFlowInputs(
    const DjiHighPrecisionFeatures& current,
    const DjiHighPrecisionFlowInputs* previous = nullptr,
    const DjiHighPrecisionFlows* previous_result = nullptr);
}
