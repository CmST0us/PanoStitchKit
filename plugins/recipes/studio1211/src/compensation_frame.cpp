#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/compensation_postprocess.hpp"

#include <utility>

namespace pano::recipes::studio1211 {

Result<CompensationSolvedFrame> solveCompensationFrame(
 const CompensationColorStatistics& color,const CompensationGrayStatistics& gray,
 const CompensationBlocks& blocks,const CompensationAreas& areas,
 const CompensationHistory& history,const CompensationHistogramSummary& summary,
 std::size_t renderWidth,bool includeDsp,float extent,bool firstFrame){
    ProfileScope profile{"cpu.solveCompensationFrame"};
 if(summary.gray[0].size()*4!=color.counts.size())return makeError(domain::contracts, ErrorCode::invalidArgument, "Compensation statistics widths differ");
 auto factors=adjustGainFactors(gray,areas);if(!factors)return std::move(factors).error();
 auto gains=calculateGains(color,gray,blocks,areas,factors.value(),history.gains);if(!gains)return std::move(gains).error();
 auto output=postprocessGains(gains.value(),gray,blocks,areas,history,summary.gray,renderWidth,includeDsp,extent,{firstFrame,0.7f,0.4f});if(!output)return std::move(output).error();
 CompensationSolvedFrame result;result.factors=std::move(factors.value());result.output=std::move(output.value());result.history=history;result.gray=gray;result.summary=summary;
 result.gray.means=result.output.means;
 auto status=refreshHistory(result.output.gains,result.gray,result.summary,result.history,firstFrame);if(!status)return std::move(status).error();
 return result;
}

}  // namespace pano::recipes::studio1211
