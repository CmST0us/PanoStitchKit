#include "panostitchkit/high_precision_coreml.hpp"
namespace panostitchkit {
struct DjiHighPrecisionBackboneModel::Impl {};
DjiHighPrecisionBackboneModel::DjiHighPrecisionBackboneModel() = default;
DjiHighPrecisionBackboneModel::~DjiHighPrecisionBackboneModel() = default;
void DjiHighPrecisionBackboneModel::reset() noexcept { impl_.reset(); }
bool DjiHighPrecisionBackboneModel::ready() const noexcept { return false; }
Status DjiHighPrecisionBackboneModel::initialize(const std::string&, DjiCoreMlComputeUnits) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
Result<DjiHighPrecisionFeatures> DjiHighPrecisionBackboneModel::predict(const std::vector<float>&, const std::vector<float>&) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
struct DjiHighPrecisionFlowModel::Impl {};
DjiHighPrecisionFlowModel::DjiHighPrecisionFlowModel() = default;
DjiHighPrecisionFlowModel::~DjiHighPrecisionFlowModel() = default;
void DjiHighPrecisionFlowModel::reset() noexcept { impl_.reset(); }
bool DjiHighPrecisionFlowModel::ready() const noexcept { return false; }
Status DjiHighPrecisionFlowModel::initialize(const std::string&, DjiCoreMlComputeUnits) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
Result<DjiHighPrecisionFlows> DjiHighPrecisionFlowModel::predict(const std::vector<float>&, const std::vector<float>&, const DjiHighPrecisionFlowInputs&) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
struct DjiHighPrecisionPostModels::Impl {};
DjiHighPrecisionPostModels::DjiHighPrecisionPostModels() = default;
DjiHighPrecisionPostModels::~DjiHighPrecisionPostModels() = default;
void DjiHighPrecisionPostModels::reset() noexcept { impl_.reset(); }
bool DjiHighPrecisionPostModels::ready() const noexcept { return false; }
Status DjiHighPrecisionPostModels::initialize(const std::string&, std::size_t, std::size_t, DjiCoreMlComputeUnits) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
Result<DjiHighPrecisionWarpOutput> DjiHighPrecisionPostModels::warp(const DjiHighPrecisionImageTensors&, const DjiHighPrecisionFlows&, const DjiHighPrecisionImageTensors&) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
Result<std::vector<float>> DjiHighPrecisionPostModels::blend(const DjiHighPrecisionImageTensors&, const DjiHighPrecisionImageTensors&) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
}  // namespace panostitchkit
