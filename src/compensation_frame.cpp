#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit {

Result<DjiCompensationSolvedFrame> solveDjiCompensationFrame(
 const DjiCompensationColorStatistics& color,const DjiCompensationGrayStatistics& gray,
 const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,
 const DjiCompensationHistory& history,const DjiCompensationHistogramSummary& summary,
 std::size_t render_width,bool include_dsp,float extent,bool first_frame){
 if(summary.gray[0].size()*4!=color.counts.size())return Status::error(ErrorCode::invalid_argument,"Compensation statistics widths differ");
 auto factors=adjustDjiCompensationGainFactors(gray,areas);if(!factors)return factors.status();
 auto gains=calculateDjiCompensationGains(color,gray,blocks,areas,factors.value(),history.gains);if(!gains)return gains.status();
 auto output=postprocessDjiCompensationGains(gains.value(),gray,blocks,areas,history,summary.gray,render_width,include_dsp,extent,{first_frame,0.7f,0.4f});if(!output)return output.status();
 DjiCompensationSolvedFrame result;result.factors=std::move(factors.value());result.output=std::move(output.value());result.history=history;result.gray=gray;result.summary=summary;
 result.gray.means=result.output.means;
 auto status=refreshDjiCompensationHistory(result.output.gains,result.gray,result.summary,result.history,first_frame);if(!status)return status;
 return result;
}

}
