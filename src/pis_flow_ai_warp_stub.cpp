#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/edge_compensation.hpp"
namespace panostitchkit {
Result<std::array<Image,2>> warpDjiAiImages(ConstImageView,ConstImageView,const FlowField&,const std::vector<float>&,std::size_t,std::size_t,float,float){return Status::error(ErrorCode::unsupported,"AI warp requires system Metal");}
Result<std::vector<float>> calculateDjiAiWarpThresholds(ConstImageView,ConstImageView){return Status::error(ErrorCode::unsupported,"AI thresholds require system Metal");}

Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,float sx,float sy){
 auto threshold=calculateDjiAiWarpThresholds(first,second);
 if(!threshold)return threshold.status();
 return warpDjiAiImages(first,second,flow,threshold.value(),first.width,first.height,sx,sy);
}

Result<Image> blendDjiAiSeamImages(ConstImageView,ConstImageView,const DjiWarpedMaskBoundaries&,const std::vector<std::int32_t>&){return Status::error(ErrorCode::unsupported,"AI blend requires system Metal");}

Result<Image> blendDjiAiCompensatedImages(ConstImageView,ConstImageView,const DjiWarpedMaskBoundaries&,const std::vector<std::int32_t>&,const DjiAiCompensation&,std::int32_t){return Status::error(ErrorCode::unsupported,"AI compensation requires system Metal");}

Result<DjiCompensationHistogram> collectDjiCompensationHistogram(ConstImageView,ConstImageView,float,float){return Status::error(ErrorCode::unsupported,"Compensation histogram requires system Metal");}

Result<DjiCompensationColorStatistics> collectDjiCompensationColorStatistics(ConstImageView,ConstImageView,const DjiCompensationHistogram&,const DjiCompensationGrayStatistics&,const DjiCompensationBlocks&){return Status::error(ErrorCode::unsupported,"Compensation color statistics requires system Metal");}

Result<DjiCompensationPreparedImages> prepareDjiCompensationImages(ConstImageView,ConstImageView,std::uint32_t,std::uint32_t,std::size_t,std::size_t){return Status::error(ErrorCode::unsupported,"Compensation preparation requires system Metal and MPS");}

Result<DjiEdgeCompensationMaskStatistics> collectDjiEdgeCompensationMaskStatistics(ConstImageView,ConstImageView,float){return Status::error(ErrorCode::unsupported,"Edge mask statistics require system Metal and MPS");}

Result<DjiEdgeCompensationLightStatistics> collectDjiEdgeCompensationLightStatistics(ConstImageView,ConstImageView,const std::vector<std::int32_t>&,const std::vector<std::int32_t>&,std::int32_t){return Status::error(ErrorCode::unsupported,"Edge light statistics require system Metal");}

Result<DjiEdgeCompensationFrame> analyzeDjiEdgeCompensationImages(ConstImageView,ConstImageView,const DjiEdgeCompensationFrameState&,DjiEdgeCompensationFrameOptions,float){return Status::error(ErrorCode::unsupported,"Edge image analysis requires system Metal and MPS");}

Result<std::array<Image,2>> correctDjiAiSeamImages(ConstImageView,ConstImageView,const DjiAiCompensation&,std::int32_t){return Status::error(ErrorCode::unsupported,"AI seam correction requires system Metal");}

}
