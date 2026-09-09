#include "internal/compensated_blend_portable.hpp"
#include "internal/seam_blend_portable.hpp"
#include "internal/compensation_correct_portable.hpp"
#include "internal/edge_light_portable.hpp"
#include "internal/edge_mask_portable.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/edge_compensation.hpp"
#include "internal/compensation_histogram_portable.hpp"
#include "internal/compensation_color_portable.hpp"
#include "internal/compensation_prepare_portable.hpp"
#include "gpu_compute_backend.hpp"
#include "internal/gpu_image_processing.hpp"
#include "internal/ai_prepare_gles.hpp"
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include <cstring>
namespace panostitchkit {
Result<internal::AiGpuOverlap> internal::renderAiOverlapGpu(ConstImageView a,ConstImageView b,
 const FlowField& flow,const std::vector<std::int32_t>& seam,float sx,float sy,
 DjiAiCompensationAnalyzer& analyzer,std::int32_t device,bool useLsc,
 const MetalBgra8UnormFrame* nativeA,const MetalBgra8UnormFrame* nativeB,MetalBgra8UnormFrame* nativeOutput){
 if(nativeA||nativeB||nativeOutput)return Status::error(ErrorCode::unsupported,"Metal inputs are unavailable in GLES overlap");
 thread_local std::unique_ptr<internal::GpuComputeBackendImpl> backend;
 if(!backend){auto made=internal::createGlesComputeBackend();if(!made)return made.status();backend=std::move(made.value());}
 auto result=backend->aiOverlap(a,b,flow,seam,sx,sy,analyzer,device,useLsc);
 if(!result)backend.reset();return result;
}

Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,const std::vector<float>& thresholds,std::size_t width,
 std::size_t height,float sx,float sy){
 // Native GLES interpolation enables the Linux pipeline. Rasterization may
 // differ from Metal; precision research must not gate the functional path.
 thread_local std::unique_ptr<internal::GpuComputeBackendImpl> backend;
 if(!backend){auto made=internal::createGlesComputeBackend();if(!made)return made.status();backend=std::move(made.value());}
 auto result=backend->aiWarp(first,second,flow,thresholds,width,height,sx,sy);
 if(!result)backend.reset();
 return result;
}

Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,float sx,float sy){
 auto threshold=calculateDjiAiWarpThresholds(first,second);
 if(!threshold)return threshold.status();
 return warpDjiAiImages(first,second,flow,threshold.value(),first.width,first.height,sx,sy);
}

Result<Image> blendDjiAiSeamImages(ConstImageView a,ConstImageView b,const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam){return internal::blendSeamPortable(a,b,bounds,seam);}

Result<Image> blendDjiAiCompensatedImages(ConstImageView a,ConstImageView b,const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,const DjiAiCompensation& cp,std::int32_t device){return internal::blendCompensatedPortable(a,b,bounds,seam,cp,device);}

Result<DjiCompensationHistogram> collectDjiCompensationHistogram(ConstImageView first,ConstImageView second,float masked,float valid){
 return internal::collectCompensationHistogramPortable(first,second,masked,valid);
}

Result<DjiCompensationColorStatistics> collectDjiCompensationColorStatistics(ConstImageView first,ConstImageView second,
 const DjiCompensationHistogram& histogram,const DjiCompensationGrayStatistics& gray,const DjiCompensationBlocks& blocks){
 return internal::collectCompensationColorPortable(first,second,histogram,gray,blocks);
}

Result<DjiCompensationPreparedImages> prepareDjiCompensationImages(ConstImageView first,ConstImageView second,
 std::uint32_t top,std::uint32_t roi,std::size_t width,std::size_t height){
 if(internal::useFastGpuImageProcessing){
  if(!first.validate() || !second.validate() || first.width!=second.width || first.height!=second.height ||
     first.format!=second.format || (first.format!=PixelFormat::bgra8 && first.format!=PixelFormat::rgba8) ||
     !roi || top>=first.height || roi>first.height-top)
   return Status::error(ErrorCode::invalid_argument,"Invalid GPU compensation crop");
  // Cropped views preserve row stride; GL upload already handles padded rows.
  first.data+=std::size_t(top)*first.row_stride;second.data+=std::size_t(top)*second.row_stride;
  first.height=roi;second.height=roi;
  return internal::prepareCompensationImagesGles(first,second,width,height);
 }
 return internal::prepareCompensationPortable(first,second,top,roi,width,height);
}

Result<DjiEdgeCompensationMaskStatistics> collectDjiEdgeCompensationMaskStatistics(ConstImageView a,ConstImageView b,float threshold){return internal::collectEdgeMaskPortable(a,b,threshold);}

Result<DjiEdgeCompensationLightStatistics> collectDjiEdgeCompensationLightStatistics(ConstImageView a,ConstImageView mask,const std::vector<std::int32_t>& l,const std::vector<std::int32_t>& r,std::int32_t eye){return internal::collectEdgeLightPortable(a,mask,l,r,eye);}

Result<DjiEdgeCompensationFrame> analyzeDjiEdgeCompensationImages(ConstImageView a,ConstImageView b,const DjiEdgeCompensationFrameState& state,DjiEdgeCompensationFrameOptions options,float threshold){return internal::analyzeEdgeImagesPortable(a,b,state,options,threshold);}

Result<std::array<Image,2>> correctDjiAiSeamImages(ConstImageView a,ConstImageView b,const DjiAiCompensation& c,std::int32_t device){return internal::correctCompensationPortable(a,b,c,device);}

}
