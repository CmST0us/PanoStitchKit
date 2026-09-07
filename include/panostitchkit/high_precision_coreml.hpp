#pragma once
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/high_precision_temporal.hpp"
namespace panostitchkit {
// 1.2.11 NNBackbone only, using system Core ML and fingerprinted model data.
// Thread-confined synchronous instance. No history update or NNFlow execution.
class DjiHighPrecisionBackboneModel {
public:
    DjiHighPrecisionBackboneModel();
    ~DjiHighPrecisionBackboneModel();
    DjiHighPrecisionBackboneModel(const DjiHighPrecisionBackboneModel&) = delete;
    DjiHighPrecisionBackboneModel& operator=(const DjiHighPrecisionBackboneModel&) = delete;
    // Absolute NNBackbone.mlmodelc directory with its five encrypted files.
    // Compute policy is explicit; numerical evidence applies to the tested policy.
    Status initialize(const std::string& directory, DjiCoreMlComputeUnits units);
    // Two normalized RGB [1,3,96,768] tensors. Accepts native byte-normalization
    // range, including the float-rounding overshoot above 1 for white.
    Result<DjiHighPrecisionFeatures> predict(const std::vector<float>& first,
                                           const std::vector<float>& second);
    void reset() noexcept;
    bool ready() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// NNFlow model-only executor. Input history is explicit and remains unchanged;
// callers commit output through their frame state after prediction succeeds.
class DjiHighPrecisionFlowModel {
public:
    DjiHighPrecisionFlowModel();
    ~DjiHighPrecisionFlowModel();
    DjiHighPrecisionFlowModel(const DjiHighPrecisionFlowModel&) = delete;
    DjiHighPrecisionFlowModel& operator=(const DjiHighPrecisionFlowModel&) = delete;
    Status initialize(const std::string& directory, DjiCoreMlComputeUnits units);
    Result<DjiHighPrecisionFlows> predict(const std::vector<float>& first,
        const std::vector<float>& second, const DjiHighPrecisionFlowInputs& history);
    void reset() noexcept;
    bool ready() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
using DjiHighPrecisionImageTensors = std::array<std::vector<float>,2>;
struct DjiHighPrecisionWarpOutput {
    DjiHighPrecisionImageTensors images;
    DjiHighPrecisionImageTensors masks;
};
// Matched 1.2.11 WithoutBlending/OnlyBlending model pair, synchronous and
// thread-confined. Warp->BGRA->compensation->tensor is an explicit caller step.
class DjiHighPrecisionPostModels {
public:
    DjiHighPrecisionPostModels();
    ~DjiHighPrecisionPostModels();
    DjiHighPrecisionPostModels(const DjiHighPrecisionPostModels&) = delete;
    DjiHighPrecisionPostModels& operator=(const DjiHighPrecisionPostModels&) = delete;
    // Absolute model root containing both packages. Supported seam W,H:
    // 3840,384; 6000,600; 7680,768. Compute policy must be explicit.
    Status initialize(const std::string& root, std::size_t width, std::size_t height,
                      DjiCoreMlComputeUnits units);
    Result<DjiHighPrecisionWarpOutput> warp(const DjiHighPrecisionImageTensors& images,
        const DjiHighPrecisionFlows& flows, const DjiHighPrecisionImageTensors& masks);
    Result<std::vector<float>> blend(const DjiHighPrecisionImageTensors& images,
                                    const DjiHighPrecisionImageTensors& masks);
    void reset() noexcept;
    bool ready() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
