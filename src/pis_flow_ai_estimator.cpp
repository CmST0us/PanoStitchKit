#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <cstring>
#include <cstdlib>
#include "internal/gpu_image_processing.hpp"
#include "internal/stage_profile.hpp"
#include "internal/serial_worker.hpp"
#include "internal/ai_gpu_overlap.hpp"
#include "internal/ai_prepare_gpu.hpp"
#include "internal/high_capacity_cpu_scope.hpp"
#include "internal/ai_estimator_stages.hpp"
#if defined(PANOSTITCHKIT_DIAGNOSTIC_ESTIMATOR_TRACE)
#include <iostream>
namespace {
template<class T> void traceEstimator(const char* stage,const std::vector<T>& values){
    std::uint64_t hash=14695981039346656037ull;
    const auto* bytes=reinterpret_cast<const unsigned char*>(values.data());
    for(std::size_t i=0;i<values.size()*sizeof(T);++i){hash^=bytes[i];hash*=1099511628211ull;}
    std::cerr<<"stage="<<stage<<" bytes="<<values.size()*sizeof(T)<<" hash="<<std::hex<<hash<<std::dec<<std::endl;
}
}
#endif
namespace panostitchkit {
Status DjiAiFlowEstimator::initialize(const std::string& directory,
    DjiCoreMlComputeUnits units, std::size_t fw, std::size_t fh,
    std::size_t rw, std::size_t rh) {
    return initialize(directory,units,fw,fh,rw,rh,DjiAiInferenceBackend::platform_default);
}
Status DjiAiFlowEstimator::initialize(const std::string& directory,
    DjiCoreMlComputeUnits units, std::size_t fw, std::size_t fh,
    std::size_t rw, std::size_t rh,DjiAiInferenceBackend backend) {
    reset();
    if(backend!=DjiAiInferenceBackend::platform_default && backend!=DjiAiInferenceBackend::opengl_es &&
       backend!=DjiAiInferenceBackend::opengl_es_native_float && backend!=DjiAiInferenceBackend::mnn_cpu && backend!=DjiAiInferenceBackend::mnn_vulkan && backend!=DjiAiInferenceBackend::rknn_fp16 && backend!=DjiAiInferenceBackend::rknn_int8)
        return Status::error(ErrorCode::invalid_argument,"Invalid AI inference backend");
    if(backend!=DjiAiInferenceBackend::platform_default && units!=DjiCoreMlComputeUnits::all)
        return Status::error(ErrorCode::unsupported,"Explicit ordinary inference requires the all compute policy");
    if (fw < 10 || fh < 42 || fw > 16384 || fh > 16384 ||
        !rw || !rh || rw > 16384 || rh > 16384 || (fh == 48 && fw != 480))
        return Status::error(ErrorCode::invalid_argument, "Invalid AI flow estimator geometry");
    auto status = backend==DjiAiInferenceBackend::rknn_int8?model_.initializeRknnInt8(directory):backend==DjiAiInferenceBackend::rknn_fp16?model_.initializeRknn(directory):(backend==DjiAiInferenceBackend::mnn_cpu || backend==DjiAiInferenceBackend::mnn_vulkan)?
        model_.initializeMnn(directory,backend==DjiAiInferenceBackend::mnn_vulkan):backend!=DjiAiInferenceBackend::platform_default?
        model_.initializeOpenGlEs(directory,backend==DjiAiInferenceBackend::opengl_es_native_float):model_.initialize(directory, units);
    if (!status) return status;
    flow_width_ = fw; flow_height_ = fh; render_width_ = rw; render_height_ = rh;
    return Status::success();
}
Result<DjiAiFlowFrame> DjiAiFlowEstimator::process(ConstImageView first, ConstImageView second) {
    if (!ready())
        return Status::error(ErrorCode::invalid_argument, "AI flow estimator is not initialized");
    if (!first.validate() || !second.validate() || !hasAlpha(first.format) ||
        first.width != second.width || first.height != second.height || first.format != second.format ||
        (input_width_ && (first.width != input_width_ || first.height != input_height_ || first.format != input_format_)))
        return Status::error(ErrorCode::invalid_argument, "Invalid or changed AI overlap images; reset the clip before changing geometry");
    internal::StageProfile profile;
    auto prepared = prepareDjiAiImages(first, second, flow_width_, flow_height_);
    if (!prepared) return prepared.status();
    profile.mark("ai_prepare");
    return processPrepared(prepared.value(),first.width,first.height,first.format);
}
Result<DjiAiFlowFrame> DjiAiFlowEstimator::processPrepared(const DjiAiPreparedImages& prepared,std::size_t width,std::size_t height,PixelFormat format) {
    auto predicted=predictPrepared(prepared);if(!predicted)return predicted.status();
    return finishPrepared(prepared,predicted.value(),width,height,format);
}
Result<DjiPisFlowAiCoreMlOutput> DjiAiFlowEstimator::predictPrepared(const DjiAiPreparedImages& prepared) {
    internal::StageProfile profile;
#if defined(PANOSTITCHKIT_DIAGNOSTIC_ESTIMATOR_TRACE)
    std::cerr<<"estimator="<<this<<std::endl;
    for(unsigned eye=0;eye<2;++eye){
        traceEstimator("prepared_model",prepared.model[eye].pixels);
        traceEstimator("prepared_motion",prepared.motion[eye].pixels);
        traceEstimator("prepared_seam",prepared.seam[eye].pixels);
    }
#endif
    auto predicted = prepared.native_model.valid()?model_.predictDmaInput(prepared.native_model):
        model_.predictImages(prepared.model[0].view(), prepared.model[1].view());
    if (!predicted) return predicted.status();
#if defined(PANOSTITCHKIT_DIAGNOSTIC_ESTIMATOR_TRACE)
    for(const auto& values:predicted.value().half_bits)traceEstimator("nn_half",values);
#endif
    profile.mark("ai_model");
    return predicted;
}
Result<DjiAiFlowFrame> DjiAiFlowEstimator::finishPrepared(const DjiAiPreparedImages& prepared,
    const DjiPisFlowAiCoreMlOutput& predicted,std::size_t width,std::size_t height,PixelFormat format) {
    internal::StageProfile profile;
    auto decoded = decodeDjiPisFlowAiCoreMlOutput(predicted);
    if (!decoded) return decoded.status();
#if defined(PANOSTITCHKIT_DIAGNOSTIC_ESTIMATOR_TRACE)
    traceEstimator("decoded_first",decoded.value().first_to_second.values);
    traceEstimator("decoded_second",decoded.value().second_to_first.values);
#endif
    auto result = postprocessor_.process(prepared, decoded.value(), render_width_, render_height_);
    profile.mark("ai_postprocess");
    if (!result) {
        if (!postprocessor_.frameCount()) { input_width_ = input_height_ = 0; }
        return result.status();
    }
#if defined(PANOSTITCHKIT_DIAGNOSTIC_ESTIMATOR_TRACE)
    traceEstimator("finished_flow",result.value().flow.values);
    traceEstimator("seam_cost",result.value().seam.cost);
#endif
    input_width_ = width; input_height_ = height; input_format_ = format;
    return result;
}
Result<DjiAiAlignedFrame> DjiAiFlowEstimator::processAndWarp(ConstImageView first, ConstImageView second) {
    if (first.width != render_width_ || first.height != render_height_ ||
        second.width != render_width_ || second.height != render_height_)
        return Status::error(ErrorCode::invalid_argument, "AI warp images must match the initialized render geometry");
    internal::StageProfile warp_profile;
    auto estimate = process(first, second);
    warp_profile.mark("ai_estimate");
    if (!estimate) return estimate.status();
    // Host context +0x78/+0x7c, initialized at 1.2.11 0x46938..0x4695c.
    auto warped = warpDjiAiImages(first, second, estimate.value().flow,
        static_cast<float>(render_width_) / static_cast<float>(flow_width_),
        static_cast<float>(render_height_) / static_cast<float>(flow_height_));
    warp_profile.mark("ai_warp");
    if (!warped) { resetTemporalState(); return warped.status(); }
    return DjiAiAlignedFrame{std::move(estimate).value(), std::move(warped).value()};
}
void DjiAiFlowEstimator::resetTemporalState() noexcept {
    postprocessor_.reset(); input_width_ = input_height_ = 0;
}
void DjiAiFlowEstimator::reset() noexcept {
    resetTemporalState(); model_.reset();
    flow_width_ = flow_height_ = render_width_ = render_height_ = 0;
}

Status DjiAiOverlapStitcher::initialize(const std::string& directory,DjiCoreMlComputeUnits units,
    std::size_t fw,std::size_t fh,std::size_t rw,std::size_t rh,std::int32_t device,std::int32_t predecessor){
    return initialize(directory,units,fw,fh,rw,rh,device,predecessor,DjiAiInferenceBackend::platform_default);
}
Status DjiAiOverlapStitcher::initialize(const std::string& directory,DjiCoreMlComputeUnits units,
    std::size_t fw,std::size_t fh,std::size_t rw,std::size_t rh,std::int32_t device,std::int32_t predecessor,DjiAiInferenceBackend backend){
    reset();
    if(device!=1&&device!=2)return Status::error(ErrorCode::invalid_argument,"Invalid AI overlap device type");
    auto status=compensation_.initialize(rw,rh,predecessor);if(!status)return status;
    status=estimator_.initialize(directory,units,fw,fh,rw,rh,backend);
    if(!status){reset();return status;}device_type_=device;flow_width_=fw;flow_height_=fh;render_width_=rw;render_height_=rh;return Status::success();
}
Result<DjiAiStitchedOverlap> DjiAiOverlapStitcher::process(ConstImageView first,ConstImageView second,bool use_lsc){
    if(!ready())return Status::error(ErrorCode::invalid_argument,"AI overlap stitcher is not initialized");
    internal::StageProfile profile;
    auto aligned=estimator_.processAndWarp(first,second);
    profile.mark("ai_estimate_warp");
    if(!aligned){if(estimator_.frameCount()!=compensation_.frameCount())resetTemporalState();return aligned.status();}
    const auto a=aligned.value().images[0].view(),b=aligned.value().images[1].view();
    // 1.2.11 ordinary compensated AiStitch: 0x59ce8..0x59cf8, on the
    // uncorrected warped images. Compensation analysis does not modify them.
    auto bounds=updateDjiWarpedMaskBoundaries(a,b,.99f);
    if(!bounds){resetTemporalState();return bounds.status();}
    profile.mark("ai_boundaries");
    auto blended=compensation_.processAndBlend(a,b,bounds.value(),aligned.value().estimate.render_seam,device_type_,use_lsc);
    profile.mark("ai_compensation_blend");
    if(!blended){resetTemporalState();return blended.status();}
    return DjiAiStitchedOverlap{std::move(aligned.value().estimate),std::move(bounds.value()),std::move(blended.value())};
}
Result<DjiAiStitchedOverlap> DjiAiOverlapStitcher::processForRenderer(ConstImageView first,ConstImageView second,bool use_lsc){
#if !defined(__APPLE__)
 const char* resident=std::getenv("PSK_GLES_RESIDENT_OVERLAP");
 if(!internal::useFastGpuImageProcessing || first.format!=PixelFormat::bgra8 || (resident && std::strcmp(resident,"0")==0))
  return process(first,second,use_lsc);
#endif
 if(!ready()||first.width!=render_width_||first.height!=render_height_||
    second.width!=render_width_||second.height!=render_height_)
  return Status::error(ErrorCode::invalid_argument,"Invalid GPU overlap geometry");
 auto estimate=estimator_.process(first,second);if(!estimate){if(estimator_.frameCount()!=compensation_.frameCount())resetTemporalState();return estimate.status();}
 auto rendered=renderEstimate(first,second,std::move(estimate).value(),use_lsc);
 if(!rendered){resetTemporalState();return rendered.status();}
 return rendered;
}
Result<DjiAiModelDmaInput> DjiAiOverlapStitcher::acquireModelDmaInput(){
 return estimator_.model_.acquireDmaInput();
}
Result<DjiAiFlowFrame> DjiAiOverlapStitcher::estimatePrepared(const DjiAiPreparedImages& images){
 auto status=validatePrepared(images,true);if(!status)return status;
 if(!estimator_.ready())return Status::error(ErrorCode::invalid_argument,"AI estimator is not initialized");
 return estimator_.processPrepared(images,render_width_,render_height_,PixelFormat::bgra8);
}
Status DjiAiOverlapStitcher::validatePrepared(const DjiAiPreparedImages& images,bool check_history) const {
 // Do not read compensation state: renderEstimate for the previous frame may
 // be running concurrently. Geometry remains immutable until both stages join.
 if(!render_width_ || !render_height_ ||
    (check_history && estimator_.input_width_ && (estimator_.input_width_!=render_width_ ||
     estimator_.input_height_!=render_height_ || estimator_.input_format_!=PixelFormat::bgra8)))
  return Status::error(ErrorCode::invalid_argument,"Invalid prepared AI estimator state or clip geometry");
 const auto valid=[](const Image& image,std::size_t width,std::size_t height){
  return image.view().validate() && image.format==PixelFormat::bgra8 && image.width==width && image.height==height;
 };
 for(unsigned eye=0;eye<2;++eye){
  const auto& model=images.model[eye];
  const bool model_valid=images.native_model.valid()?
   (!model.width && !model.height && model.pixels.empty()):valid(model,960,96);
  if(!model_valid || !valid(images.seam[eye],480,48) ||
     !valid(images.motion[eye],flow_width_,flow_height_))
   return Status::error(ErrorCode::invalid_argument,"Prepared AI images differ from the initialized BGRA8 geometry");
 }
 return Status::success();
}
Result<DjiPisFlowAiCoreMlOutput> internal::AiEstimatorStages::predict(
 DjiAiOverlapStitcher& s,const DjiAiPreparedImages& images){
 auto status=s.validatePrepared(images,false);if(!status)return status;
 if(!s.estimator_.ready())return Status::error(ErrorCode::invalid_argument,"AI estimator is not initialized");
 return s.estimator_.predictPrepared(images);
}
Result<DjiAiFlowFrame> internal::AiEstimatorStages::finish(
 DjiAiOverlapStitcher& s,const DjiAiPreparedImages& images,const DjiPisFlowAiCoreMlOutput& prediction){
 auto status=s.validatePrepared(images,true);if(!status)return status;
 return s.estimator_.finishPrepared(images,prediction,s.render_width_,s.render_height_,PixelFormat::bgra8);
}
Result<DjiAiStitchedOverlap> DjiAiOverlapStitcher::renderEstimate(
 ConstImageView first,ConstImageView second,DjiAiFlowFrame estimate,bool use_lsc){
 // This stage owns compensation only. In particular, it must not inspect or
 // reset the estimator while estimatePrepared advances the next frame.
 if(!compensation_.ready() || !first.validate() || !second.validate() ||
    (first.format!=PixelFormat::bgra8 && first.format!=PixelFormat::rgba8) || second.format!=first.format ||
    first.width!=render_width_ || first.height!=render_height_ ||
    second.width!=render_width_ || second.height!=render_height_ ||
    !estimate.flow.validate() || estimate.flow.width!=flow_width_ || estimate.flow.height!=flow_height_ ||
    estimate.render_seam.size()!=render_width_)
  return Status::error(ErrorCode::invalid_argument,"Invalid estimated overlap geometry");
 for(auto row:estimate.render_seam)
  if(row<0 || std::size_t(row)>=render_height_)
   return Status::error(ErrorCode::out_of_bounds,"Estimated seam is outside the overlap");
 const auto& flow=estimate.flow;
 const float sx=float(render_width_)/float(flow.width),sy=float(render_height_)/float(flow.height);
#if !defined(__APPLE__)
 const char* resident=std::getenv("PSK_GLES_RESIDENT_OVERLAP");
 if(!internal::useFastGpuImageProcessing || first.format!=PixelFormat::bgra8 ||
    (resident && std::strcmp(resident,"0")==0)){
  internal::StageProfile profile;
  auto warped=warpDjiAiImages(first,second,flow,sx,sy);if(!warped)return warped.status();
  profile.mark("ai_warp");
  const auto a=warped.value()[0].view(),b=warped.value()[1].view();
  auto bounds=updateDjiWarpedMaskBoundaries(a,b,.99f);if(!bounds)return bounds.status();
  profile.mark("ai_boundaries");
  auto blended=compensation_.processAndBlend(a,b,bounds.value(),estimate.render_seam,device_type_,use_lsc);
  if(!blended)return blended.status();
  profile.mark("ai_compensation_blend");
  return DjiAiStitchedOverlap{std::move(estimate),std::move(bounds.value()),std::move(blended.value())};
 }
#endif
 auto rendered=internal::renderAiOverlapGpu(first,second,flow,estimate.render_seam,sx,sy,
  compensation_,device_type_,use_lsc);
 if(!rendered)return rendered.status();
 return DjiAiStitchedOverlap{std::move(estimate),std::move(rendered.value().boundaries),std::move(rendered.value().blended)};
}
Result<DjiAiStitchedOverlap> DjiAiOverlapStitcher::processForRenderer(
 const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,bool use_lsc){return processMetal(first,second,use_lsc,nullptr);}
Result<DjiAiStitchedComputeOverlap> DjiAiOverlapStitcher::renderEstimate(
 GpuComputeSession& session,const DjiPanoRectGpuBgra8Pair& images,DjiAiFlowFrame estimate,bool use_lsc){
 // The next frame's estimator may be running. Read only this stage's
 // compensation and immutable geometry, never estimator state or counters.
 if(!compensation_.ready() || !images.upper.valid() || !images.lower.valid() ||
    images.upper.width()!=render_width_ || images.upper.height()!=render_height_ ||
    images.lower.width()!=render_width_ || images.lower.height()!=render_height_ ||
    !estimate.flow.validate() || estimate.flow.width!=flow_width_ || estimate.flow.height!=flow_height_ ||
    estimate.render_seam.size()!=render_width_)
  return Status::error(ErrorCode::invalid_argument,"Invalid compute-session overlap geometry");
 for(auto row:estimate.render_seam)
  if(row<0 || std::size_t(row)>=render_height_)
   return Status::error(ErrorCode::out_of_bounds,"Estimated seam is outside the compute-session overlap");
 const auto& flow=estimate.flow;
 auto rendered=session.renderAiOverlap(images,flow,estimate.render_seam,
  float(render_width_)/float(flow.width),float(render_height_)/float(flow.height),
  compensation_,device_type_,use_lsc);
 if(!rendered)return rendered.status();
 return DjiAiStitchedComputeOverlap{std::move(estimate),std::move(rendered.value().boundaries),
  std::move(rendered.value().compensation),std::move(rendered.value().image)};
}
Result<DjiAiStitchedComputeOverlap> DjiAiOverlapStitcher::renderEstimateWhilePreparing(
 GpuComputeSession& session,const DjiPanoRectGpuBgra8Pair& images,DjiAiFlowFrame estimate,
 std::function<Status()> prepare_next,bool use_lsc){
 // The estimator may already be processing N+1. Only compensation and the
 // immutable render geometry belong to this stage; never query ready() here.
 if(!prepare_next || !compensation_.ready() || !images.upper.valid() || !images.lower.valid() ||
    images.upper.width()!=render_width_ || images.upper.height()!=render_height_ ||
    images.lower.width()!=render_width_ || images.lower.height()!=render_height_ ||
    !estimate.flow.validate() || estimate.flow.width!=flow_width_ || estimate.flow.height!=flow_height_ ||
    estimate.render_seam.size()!=render_width_)
  return Status::error(ErrorCode::invalid_argument,"Invalid pipelined compute-session overlap geometry");
 for(auto row:estimate.render_seam)
  if(row<0 || std::size_t(row)>=render_height_)
   return Status::error(ErrorCode::out_of_bounds,"Estimated seam is outside the compute-session overlap");
 const auto& flow=estimate.flow;
 auto prepared=session.prepareAiOverlap(images,flow,float(render_width_)/float(flow.width),
  float(render_height_)/float(flow.height),GpuAiStatisticsRequest::forAnalyzer(compensation_));
 if(!prepared)return prepared.status();
 struct AnalyzedCompensation {
  DjiAiCompensationAnalyzer candidate;
  DjiAiCompensationRenderFrame frame;
 };
 // All futures are consumed or joined within this call. The persistent worker
 // never retains this/session or GPU leases, so reset/destruction has no hidden
 // outstanding task after the render stage returns (including exceptions).
 static thread_local internal::SerialWorker compensation_worker;
 auto pending=compensation_worker.submit([
  candidate=compensation_,statistics=std::move(prepared.value().statistics),
  edge_statistics=std::move(prepared.value().edge_statistics),
  ordinary_statistics=std::move(prepared.value().ordinary_statistics),use_lsc]() mutable
  -> Result<AnalyzedCompensation> {
   const char* prefer_big=std::getenv("PSK_CPST_BIG_CPU");
   internal::HighCapacityCpuScope affinity(prefer_big && std::strcmp(prefer_big,"1")==0);
   internal::ScopedGpuImageProcessing fast;
   internal::StageProfile profile;
   auto frame=candidate.processStatisticsForRender(statistics[0].view(),statistics[1].view(),use_lsc,
    edge_statistics?&*edge_statistics:nullptr,ordinary_statistics?&*ordinary_statistics:nullptr);
   profile.mark("resident_analysis");
   if(!frame)return frame.status();
   return AnalyzedCompensation{std::move(candidate),std::move(frame).value()};
  });
 // prepareAiOverlap has released its session mutex. The caller may now use the
 // same GLES context for N+1 preparation while the CPU-only analysis runs.
 // On either a failed status or a thrown callback, Pending joins before the
 // prepared texture leases unwind; the candidate history is simply discarded.
 auto next_status=prepare_next();if(!next_status)return next_status;
 internal::StageProfile wait_profile;
 auto analyzed=pending.get();wait_profile.mark("compensation_wait");
 if(!analyzed)return analyzed.status();
 auto image=session.blendAiOverlap(prepared.value(),estimate.render_seam,analyzed.value().frame,device_type_);
 if(!image)return image.status();
 DjiAiStitchedComputeOverlap result{std::move(estimate),std::move(prepared.value().boundaries),
  std::move(analyzed.value().frame),std::move(image).value()};
 compensation_=std::move(analyzed.value().candidate);
 return result;
}
Result<DjiAiStitchedGpuOverlap> DjiAiOverlapStitcher::processGpu(
 const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,bool use_lsc){
 MetalBgra8UnormFrame image;auto frame=processMetal(first,second,use_lsc,&image);if(!frame)return frame.status();
 return DjiAiStitchedGpuOverlap{std::move(frame.value().estimate),std::move(frame.value().boundaries),std::move(frame.value().blended.compensation),std::move(image)};
}
Result<DjiAiFlowFrame> DjiAiOverlapStitcher::estimateGpu(const MetalBgra8UnormFrame &first,
                                                         const MetalBgra8UnormFrame &second) {
#if defined(__APPLE__)
    if (!estimator_.ready() || !first.valid() || !second.valid() ||
        first.width() != render_width_ || second.width() != render_width_ ||
        first.height() != render_height_ || second.height() != render_height_ ||
        first.deviceIdentity() != second.deviceIdentity() ||
        !hasMetalBgra8UnormTextureUsage(first.usage(), MetalBgra8UnormTextureUsage::shader_read) ||
        !hasMetalBgra8UnormTextureUsage(second.usage(), MetalBgra8UnormTextureUsage::shader_read) ||
        (estimator_.input_width_ &&
         (estimator_.input_width_ != render_width_ || estimator_.input_height_ != render_height_ ||
          estimator_.input_format_ != PixelFormat::bgra8)))
        return Status::error(ErrorCode::invalid_argument, "Invalid native GPU overlap inputs");
    // Metadata-only views: native texture inputs bypass all CPU image access.
    ConstImageView shape;
    shape.width = render_width_;
    shape.height = render_height_;
    shape.row_stride = render_width_ * 4;
    shape.format = PixelFormat::bgra8;
    internal::StageProfile profile;
    auto prepared = internal::prepareAiImagesGpu(shape, shape, estimator_.flow_width_,
                                                 estimator_.flow_height_, &first, &second);
    if (!prepared)
        return prepared.status();
    profile.mark("ai_prepare");
    auto estimate = estimator_.processPrepared(prepared.value(), render_width_, render_height_,
                                               PixelFormat::bgra8);
    if (!estimate)
        return estimate.status();
    return estimate;
#else
    return Status::error(ErrorCode::unsupported, "Native overlap requires Apple Metal");
#endif
}
Result<DjiAiStitchedGpuOverlap>
DjiAiOverlapStitcher::renderGpuEstimate(const MetalBgra8UnormFrame &first,
                                        const MetalBgra8UnormFrame &second, DjiAiFlowFrame estimate,
                                        bool use_lsc) {
#if defined(__APPLE__)
    if (!compensation_.ready() || !first.valid() || !second.valid() ||
        first.width() != render_width_ || second.width() != render_width_ ||
        first.height() != render_height_ || second.height() != render_height_ ||
        first.deviceIdentity() != second.deviceIdentity() ||
        !hasMetalBgra8UnormTextureUsage(first.usage(), MetalBgra8UnormTextureUsage::shader_read) ||
        !hasMetalBgra8UnormTextureUsage(second.usage(), MetalBgra8UnormTextureUsage::shader_read) ||
        !estimate.flow.validate())
        return Status::error(ErrorCode::invalid_argument, "Invalid estimated GPU overlap");
    ConstImageView shape;
    shape.width = render_width_;
    shape.height = render_height_;
    shape.row_stride = render_width_ * 4;
    shape.format = PixelFormat::bgra8;
    MetalBgra8UnormFrame image;
    const auto &flow = estimate.flow;
    auto rendered = internal::renderAiOverlapGpu(
        shape, shape, flow, estimate.render_seam, float(render_width_) / float(flow.width),
        float(render_height_) / float(flow.height), compensation_, device_type_, use_lsc, &first,
        &second, &image);
    if (!rendered)
        return rendered.status();
    return DjiAiStitchedGpuOverlap{std::move(estimate), std::move(rendered.value().boundaries),
                                   std::move(rendered.value().blended.compensation),
                                   std::move(image)};
#else
    return Status::error(ErrorCode::unsupported, "Native overlap requires Apple Metal");
#endif
}
Result<DjiAiStitchedOverlap> DjiAiOverlapStitcher::processMetal(
 const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,bool use_lsc,MetalBgra8UnormFrame* output){
#if defined(__APPLE__)
 if(!ready()||!first.valid()||!second.valid()||first.width()!=render_width_||second.width()!=render_width_||first.height()!=render_height_||second.height()!=render_height_||
    first.deviceIdentity()!=second.deviceIdentity()||!hasMetalBgra8UnormTextureUsage(first.usage(),MetalBgra8UnormTextureUsage::shader_read)||!hasMetalBgra8UnormTextureUsage(second.usage(),MetalBgra8UnormTextureUsage::shader_read)||
    (estimator_.input_width_&&(estimator_.input_width_!=render_width_||estimator_.input_height_!=render_height_||estimator_.input_format_!=PixelFormat::bgra8)))
  return Status::error(ErrorCode::invalid_argument,"Invalid native GPU overlap inputs");
 // Metadata-only views: native texture inputs bypass all CPU image access.
 ConstImageView shape;shape.width=render_width_;shape.height=render_height_;shape.row_stride=render_width_*4;shape.format=PixelFormat::bgra8;
 internal::StageProfile profile;
 auto prepared=internal::prepareAiImagesGpu(shape,shape,estimator_.flow_width_,estimator_.flow_height_,&first,&second);if(!prepared)return prepared.status();
 profile.mark("ai_prepare");
 auto estimate=estimator_.processPrepared(prepared.value(),render_width_,render_height_,PixelFormat::bgra8);
 if(!estimate){if(estimator_.frameCount()!=compensation_.frameCount())resetTemporalState();return estimate.status();}
 const auto& flow=estimate.value().flow;
 auto rendered=internal::renderAiOverlapGpu(shape,shape,flow,estimate.value().render_seam,float(render_width_)/float(flow.width),float(render_height_)/float(flow.height),compensation_,device_type_,use_lsc,&first,&second,output);
 if(!rendered){resetTemporalState();return rendered.status();}
 return DjiAiStitchedOverlap{std::move(estimate).value(),std::move(rendered.value().boundaries),std::move(rendered.value().blended)};
#else
 return Status::error(ErrorCode::unsupported,"Native overlap requires Apple Metal");
#endif
}
void DjiAiOverlapStitcher::resetTemporalState(){compensation_.resetTemporalState();estimator_.resetTemporalState();projected_height_=0;}
void DjiAiOverlapStitcher::reset() noexcept {estimator_.reset();compensation_.reset();device_type_=0;flow_width_=flow_height_=render_width_=render_height_=projected_height_=0;}

Result<Image> assembleDjiAiProjectedPanorama(ConstImageView upper,ConstImageView lower,ConstImageView blend){
    if(!upper.validate()||!lower.validate()||!blend.validate()||!hasAlpha(upper.format)||
       upper.width!=lower.width||upper.height!=lower.height||upper.format!=lower.format||
       blend.width!=upper.width||blend.format!=upper.format||blend.height>upper.height||
       upper.width>16384||upper.height>16384||upper.height*2-blend.height>16384)
        return Status::error(ErrorCode::invalid_argument,"Invalid projected AI panorama geometry");
    const auto cap=upper.height-blend.height;
    auto result=Image::allocate(upper.width,upper.height+cap,upper.format);if(!result)return result.status();
    auto& out=result.value();
    auto copy=[&](ConstImageView src,std::size_t start,std::size_t dst,std::size_t count){
        for(std::size_t y=0;y<count;++y)std::memcpy(out.pixels.data()+(dst+y)*out.row_stride,src.data+(start+y)*src.row_stride,out.row_stride);
    };
    // Original three CropCopyTo calls at 0x5a07c..0x5a0e4.
    copy(upper,0,0,cap);copy(blend,0,cap,blend.height);copy(lower,blend.height,upper.height,cap);
    return result;
}
Result<DjiAiProjectedPanorama> DjiAiOverlapStitcher::processProjected(ConstImageView upper,ConstImageView lower,bool use_lsc){
    if(!ready()||!upper.validate()||!lower.validate()||!hasAlpha(upper.format)||
       upper.width!=render_width_||lower.width!=render_width_||upper.height!=lower.height||upper.format!=lower.format||
       upper.height<render_height_||upper.height>16384||upper.height*2-render_height_>16384||
       (projected_height_&&projected_height_!=upper.height))
        return Status::error(ErrorCode::invalid_argument,"Invalid or changed projected AI image geometry; reset the clip before changing height");
    auto first=upper,second=lower;first.data+=(upper.height-render_height_)*upper.row_stride;
    first.height=second.height=render_height_;
    auto overlap=process(first,second,use_lsc);if(!overlap)return overlap.status();
    auto image=assembleDjiAiProjectedPanorama(upper,lower,overlap.value().blended.image.view());
    if(!image){resetTemporalState();return image.status();}
    projected_height_=upper.height;
    return DjiAiProjectedPanorama{std::move(overlap.value()),std::move(image.value())};
}
}
