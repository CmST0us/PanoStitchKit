#include "panostitchkit/pis_flow_ai_coreml.hpp"
#if defined(__APPLE__)
namespace panostitchkit {
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictImages(ConstImageView first,ConstImageView second) {
    if(!ready())return Status::error(ErrorCode::invalid_argument,"Core ML model is not initialized");
    if(first.format!=second.format)return Status::error(ErrorCode::invalid_argument,"Model images must have matching formats");
    auto a=packDjiAiCoreMlInput(first);if(!a)return a.status();
    auto b=packDjiAiCoreMlInput(second);if(!b)return b.status();
    // Packing validated both images and maps bytes to finite [0,255] tensors
    // of the exact model shape. Avoid rescanning 552,960 trusted float values.
    return predictValidated(a.value(),b.value());
}
}
#endif
