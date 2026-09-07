#include "panostitchkit/pis_flow_ai_coreml.hpp"
namespace panostitchkit {
Result<std::vector<float>> packDjiAiCoreMlInput(ConstImageView) {
    return Status::error(ErrorCode::unsupported,"Model packing requires system Metal");
}

struct DjiPisFlowAiCoreMlModel::Impl {};
DjiPisFlowAiCoreMlModel::DjiPisFlowAiCoreMlModel() = default;
DjiPisFlowAiCoreMlModel::~DjiPisFlowAiCoreMlModel() = default;
void DjiPisFlowAiCoreMlModel::reset() noexcept { impl_.reset(); }
bool DjiPisFlowAiCoreMlModel::ready() const noexcept { return false; }
Status DjiPisFlowAiCoreMlModel::initialize(const std::string&, DjiCoreMlComputeUnits) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predict(const std::vector<float>&, const std::vector<float>&) {
    return Status::error(ErrorCode::unsupported, "System Core ML requires macOS");
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictValidated(const std::vector<float>& first,const std::vector<float>& second) {return predict(first,second);}
}  // namespace panostitchkit
