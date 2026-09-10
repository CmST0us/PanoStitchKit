#pragma once
#include "panostitchkit/pis_flow_ai_pipeline.hpp"
namespace panostitchkit::internal {
// Internal DMA scheduler only. Prediction owns the model, finish owns temporal
// history. Each stage is serial and consumes the same ordered, immutable images.
// Join both stages before reset, destruction, state queries or combined calls.
struct AiEstimatorStages {
    static Result<DjiPisFlowAiCoreMlOutput> predict(DjiAiOverlapStitcher&,const DjiAiPreparedImages&);
    static Result<DjiAiFlowFrame> finish(DjiAiOverlapStitcher&,const DjiAiPreparedImages&,
        const DjiPisFlowAiCoreMlOutput&);
};
}
